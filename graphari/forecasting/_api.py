"""Training, forecasting, checkpoints, and CSV exports for all seven models."""

import inspect
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from .config import ForecastConfig, LEVELS
from ._dataset import (ForecastData, WindowDataset, load_forecasting_data, pooling_matrix,
                       prepare_data, region_window_starts)
from ._results import ForecastResult, _validate_decimals
from . import _models


_CLASSES = {
    "graph_wavenet": _models.MultimodalGraphWaveNetForecaster,
    "astgcn": _models.MultimodalASTGCNForecaster,
    "graph_sage": _models.MultimodalGraphSAGEForecaster,
    "gcn_conv": _models.MultimodalGCNConvForecaster,
    "tcn": _models.MultimodalTCNForecaster,
    "lstm": _models.MultimodalLSTMForecaster,
    "dense": _models.MultimodalDenseForecaster,
}


def _spatial_data(data):
    """Retain actual spatial inputs for checkpoint compatibility checks."""
    ids = {node: i for i, node in enumerate(data.node_order)}
    edges = sorted((min(ids[u], ids[v]), max(ids[u], ids[v]), float(attrs["weight"]))
                   for u, v, attrs in data.graph.edges(data=True))
    return {"node_order": data.node_order, "states": data.node_frame["state"].tolist(),
            "static": torch.tensor(data.node_frame[["latitude", "longitude", "population"]].to_numpy()),
            "edges": torch.tensor(edges, dtype=torch.float64).reshape(-1, 3)}


def _check_spatial(data, expected):
    current = _spatial_data(data)
    if (current["node_order"] != expected["node_order"] or current["states"] != expected["states"]
            or not torch.equal(current["static"], expected["static"])
            or not torch.equal(current["edges"], expected["edges"])):
        raise ValueError("Data must preserve the trained municipality order, static attributes, and topology.")


def _seed(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    # PyG GPU scatter reductions can lack deterministic kernels. Use a
    # warning-only policy to allow those operations.
    torch.use_deterministic_algorithms(config.deterministic, warn_only=True)
    torch.set_float32_matmul_precision("high")


def _device(requested):
    selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but PyTorch cannot access a GPU.")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _build_model(config, prepared):
    cls = _CLASSES[config.model]
    arguments = dict(dynamic_dim=prepared.dynamic.shape[-1], static_dim=3,
                     num_nodes=len(prepared.raw.node_order), horizon=config.horizon)
    parameters = inspect.signature(cls).parameters
    if "agg_matrix" in parameters:
        arguments["agg_matrix"] = pooling_matrix(prepared.raw, "state")[0]
    if config.model == "graph_wavenet":
        arguments["num_dilation_layers"] = 4 if config.level == "national" else 5
    if config.model == "tcn":
        arguments["num_layers"] = 4
    for key, value in config.model_options.items():
        if key not in parameters or key in {"dynamic_dim", "static_dim", "num_nodes", "horizon", "agg_matrix"}:
            raise ValueError(f"Unsupported model option for {config.model}: {key!r}")
        arguments[key] = value
    model = cls(**arguments)
    resolved = {k: (arguments[k] if k in arguments else p.default)
                for k, p in parameters.items() if k != "agg_matrix"}
    return model, resolved


class Forecaster:
    """Train a model on bundled data, then predict, evaluate, or forecast.

    ``Forecaster(model="dense", max_epochs=10).fit()`` is a complete training
    workflow. CUDA is selected automatically when available. Saving is optional:
    use ``save(path)`` or pass an output directory to ``fit``.
    """

    def __init__(self, config=None, **config_values):
        if config is not None and config_values:
            raise ValueError("Provide a ForecastConfig or configuration keywords, not both.")
        self.config = config or ForecastConfig(**config_values)
        if not isinstance(self.config, ForecastConfig):
            raise TypeError("config must be a ForecastConfig.")
        self.model = None
        self.run_dir = None

    def check_model(self, data=None):
        """Check a full-size forward pass without training or creating artifacts."""
        data = data or load_forecasting_data(backend=self.config.graph_backend)
        prepared = prepare_data(data, self.config)
        if len(data.weeks) < self.config.lookback:
            raise ValueError("Insufficient history for a forward check.")
        _seed(self.config)
        device = _device(self.config.device)
        model, architecture = _build_model(self.config, prepared)
        model.to(device).eval()
        sample = Data(x=prepared.dynamic[-self.config.lookback:].permute(1, 0, 2).contiguous(),
                      static=prepared.static, edge_index=prepared.edge_index, edge_weight=prepared.edge_weight)
        with torch.no_grad():
            values = model(Batch.from_data_list([sample]).to(device))
        if not torch.isfinite(values).all():
            raise FloatingPointError("The model forward check produced non-finite counts.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {"model": self.config.model, "device": str(device), "trained": False,
                "node_output_shape": list(values.shape), "finite": True,
                "parameters": sum(p.numel() for p in model.parameters()), "architecture": architecture}

    def _pool(self, values):
        return values if self.pool is None else torch.einsum("sn,bnh->bsh", self.pool, values)

    def _loader(self, prepared, region, *, weighted=False, shuffle=False):
        if region == "full":
            begin, end = 0, len(prepared.raw.weeks)
        else:
            if region not in prepared.regions:
                raise ValueError(f"Region {region!r} is unavailable; choose full or a configured split.")
            begin, end = prepared.regions[region]
        c = self.config
        starts = region_window_starts(begin, end, c.lookback, c.horizon, c.stride)
        if not starts:
            raise ValueError(f"No complete history/target windows in {region!r}; reduce lookback/horizon or adjust endpoints.")
        return DataLoader(WindowDataset(prepared, c, starts, weighted=weighted),
                          batch_size=c.batch_size, shuffle=shuffle, num_workers=0)

    def _epoch(self, loader, training, optimizer=None):
        self.model.train(training)
        criterion = nn.PoissonNLLLoss(log_input=False, full=True, reduction="none")
        loss_total = error_total = actual_total = 0.0
        count = 0
        limit = self.config.max_train_batches if training else self.config.max_validation_batches
        for index, batch in enumerate(loader):
            if limit is not None and index >= limit:
                break
            batch = batch.to(self.device)
            with torch.set_grad_enabled(training):
                node_counts = self.model(batch).reshape(batch.num_graphs, len(self.data.node_order), self.config.horizon)
                pred = self._pool(node_counts)
                target = self._pool(batch.y.reshape_as(node_counts))
                loss = (criterion(pred, target) * batch.temporal_weights.reshape(-1, 1, 1)).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {self.config.model} loss in batch {index}.")
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True)
                    optimizer.step()
            size = target.numel()
            loss_total += loss.detach().item() * size
            error_total += (pred.detach() - target).abs().sum().item()
            actual_total += target.sum().item()
            count += size
        return {"loss": loss_total / count, "mae": error_total / count,
                "wmape": 100 * error_total / actual_total if actual_total else None}

    def fit(self, data=None, *, output_dir=None, overwrite=False, verbose=False):
        """Fit bundled or supplied data and restore the best validation weights.

        If supplied, ``output_dir`` receives ``best_model.pt`` and ``history.csv``.
        Otherwise training stays in memory until explicitly saved or exported.
        """
        c = self.config
        directory = Path(output_dir).resolve() if output_dir is not None else None
        if directory is not None and directory.exists() and any(directory.iterdir()) and not overwrite:
            raise FileExistsError(f"Output directory is not empty: {directory}. Choose another directory or overwrite=True.")
        self.data = data or load_forecasting_data(backend=c.graph_backend)
        self.prepared = prepare_data(self.data, c, training=True)
        train = self._loader(self.prepared, "train", weighted=True, shuffle=True)
        validation = self._loader(self.prepared, "validation", weighted=True)
        _seed(c)
        self.device = _device(c.device)
        self.model, _ = _build_model(c, self.prepared)
        self.model.to(self.device)
        self._spatial = _spatial_data(self.data)
        pool, self.units = pooling_matrix(self.data, c.level)
        self.pool = pool.to(self.device) if pool is not None else None
        self.run_dir = directory
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=c.lr_patience, min_lr=c.min_learning_rate)
        self.history = []
        self.best_epoch, self.best_val_loss = 0, float("inf")
        stale = 0
        best_state = None
        began = time.perf_counter()
        for epoch in range(1, c.max_epochs + 1):
            tr = self._epoch(train, True, optimizer)
            va = self._epoch(validation, False)
            scheduler.step(va["loss"])
            self.history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                                 **{f"validation_{k}": v for k, v in va.items()},
                                 "lr": optimizer.param_groups[0]["lr"]})
            if va["loss"] < self.best_val_loss:
                self.best_epoch, self.best_val_loss, stale = epoch, va["loss"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stale += 1
            if directory is not None:
                pd.DataFrame(self.history).to_csv(directory / "history.csv", index=False)
            if verbose:
                print(f"{c.model} epoch {epoch}: train={tr['loss']:.5f}, val={va['loss']:.5f}", flush=True)
            if stale >= c.patience:
                break
        self.model.load_state_dict(best_state)
        self.model.eval()
        self.training_seconds = time.perf_counter() - began
        if directory is not None:
            self.save(directory / "best_model.pt")
        return self

    def save(self, path):
        """Save weights, fitted preprocessing, and settings in one checkpoint."""
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "format_version": 2, "config": self.config.to_dict(),
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "statistics": {k: v.cpu().clone() for k, v in self.prepared.statistics.items()},
            "spatial": self._spatial, "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss, "history": self.history,
            "training_seconds": self.training_seconds,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path, *, data=None, device="auto"):
        """Reload a checkpoint, using bundled data unless updated inputs are given."""
        path = Path(path).resolve()
        if path.is_dir():
            path = path / "best_model.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 2:
            raise ValueError("Unsupported Graph-ARI forecasting checkpoint format.")
        instance = cls(ForecastConfig(**checkpoint["config"]).with_updates(device=device))
        instance.data = data or load_forecasting_data(backend=instance.config.graph_backend)
        _check_spatial(instance.data, checkpoint["spatial"])
        instance._spatial = checkpoint["spatial"]
        instance.prepared = prepare_data(instance.data, instance.config, statistics=checkpoint["statistics"])
        instance.device = _device(device)
        instance.model, _ = _build_model(instance.config, instance.prepared)
        instance.model.load_state_dict(checkpoint["model_state_dict"])
        instance.model.to(instance.device).eval()
        pool, instance.units = pooling_matrix(instance.data, instance.config.level)
        instance.pool = pool.to(instance.device) if pool is not None else None
        instance.best_epoch, instance.best_val_loss = checkpoint["best_epoch"], checkpoint["best_val_loss"]
        instance.history = checkpoint["history"]
        instance.training_seconds = checkpoint["training_seconds"]
        instance.run_dir = path.parent
        return instance

    def _require_fitted(self):
        if self.model is None:
            raise RuntimeError("Fit or load a model before forecasting.")

    def _inference_data(self, data):
        self._require_fitted()
        if data is None or data is self.data:
            return self.prepared
        _check_spatial(data, self._spatial)
        return prepare_data(data, self.config, statistics=self.prepared.statistics)

    def forecast(self, data=None, *, origin_week=None):
        """Forecast H future leads from one origin, without future outcomes/weather."""
        p = self._inference_data(data)
        c = self.config
        end = len(p.raw.weeks) if origin_week is None else p.raw.weeks.index(origin_week) + 1
        if end < c.lookback:
            raise ValueError("The forecast origin has insufficient history.")
        sample = Data(x=p.dynamic[end-c.lookback:end].permute(1, 0, 2).contiguous(), static=p.static,
                      edge_index=p.edge_index, edge_weight=p.edge_weight)
        batch = Batch.from_data_list([sample]).to(self.device)
        self.model.eval()
        with torch.no_grad():
            counts = self._pool(self.model(batch).reshape(1, len(p.raw.node_order), c.horizon))
        values = counts[0].T.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Forecast produced non-finite counts.")
        frame = pd.DataFrame(values, columns=self.units, index=pd.RangeIndex(1, c.horizon+1, name="lead_weeks"))
        frame.attrs.update(origin_week=p.raw.weeks[end-1], level=c.level, model=c.model)
        return frame

    def predict(self, data=None, *, region="full") -> ForecastResult:
        """Historical consensus. No target-dependent temporal loss weights are read."""
        p = self._inference_data(data)
        c = self.config
        loader = self._loader(p, region)
        sums = np.zeros((len(p.raw.weeks), len(self.units)), dtype=np.float64)
        support = np.zeros(len(p.raw.weeks), dtype=np.int64)
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                starts = batch.target_start.numpy().copy()
                batch = batch.to(self.device)
                pred = self._pool(self.model(batch).reshape(batch.num_graphs, len(p.raw.node_order), c.horizon))
                values = pred.cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError("Consensus prediction produced non-finite counts.")
                for i, start in enumerate(starts):
                    sums[start:start+c.horizon] += values[i].T
                    support[start:start+c.horizon] += 1
        consensus = np.full_like(sums, np.nan)
        np.divide(sums, support[:, None], out=consensus, where=support[:, None] > 0)
        target = p.target.numpy()
        if self.pool is not None:
            target = target @ self.pool.cpu().numpy().T
        index = pd.Index(p.raw.weeks, name="Date")
        return ForecastResult(pd.DataFrame(consensus, index=index, columns=self.units),
                              pd.DataFrame(target, index=index, columns=self.units),
                              pd.Series(support, index=index, name="overlap_count"), c.level,
                              p.raw.node_frame["state"].to_dict(),
                              {"model": c.model, "region": region, "horizon": c.horizon})

    def evaluate(self, data=None, *, region="test", decimals=2):
        """Return test metrics rounded to two decimals; None retains full precision."""
        _validate_decimals(decimals)
        return self.predict(data, region=region).metrics(decimals=decimals)

    def export(self, output_dir=None, *, result=None, decimals=2):
        """Save a checkpoint, history, forecasts, and tidy metrics as PT/CSV files.

        Predictions are exported at the trained and coarser spatial levels.
        Pass a test/validation result explicitly to restrict the exported dates.
        Evaluation metrics default to two decimals; ``decimals=None`` retains
        full precision. Prediction and observation values are not rounded.
        """
        _validate_decimals(decimals)
        self._require_fitted()
        directory = Path(output_dir).resolve() if output_dir is not None else self.run_dir
        if directory is None:
            raise ValueError("Provide output_dir to export an in-memory model.")
        result = result or self.predict()
        if result.level != self.config.level or list(result.predictions.columns) != self.units:
            raise ValueError("Exported results must match the model's spatial level and unit order.")
        directory.mkdir(parents=True, exist_ok=True)
        self.save(directory / "best_model.pt")
        pd.DataFrame(self.history).to_csv(directory / "history.csv", index=False)
        rows = []
        for level in LEVELS[LEVELS.index(self.config.level):]:
            current = result.aggregate(level)
            current.predictions.to_csv(directory / f"predictions_{level}.csv")
            current.observations.to_csv(directory / f"observations_{level}.csv")
            rows.append({"model": self.config.model, "level": self.config.level,
                         "include_weather": self.config.include_weather,
                         "horizon": self.config.horizon, "seed": self.config.seed,
                         "region": result.metadata.get("region", "full"),
                         "limited_batches": self.config.max_train_batches is not None or self.config.max_validation_batches is not None,
                         **current.metrics(decimals=decimals)})
        result.support.to_csv(directory / "overlap_support.csv")
        self.forecast().to_csv(directory / "latest_forecast.csv")
        metrics = pd.DataFrame(rows)
        metrics.to_csv(directory / "metrics.csv", index=False,
                       float_format=f"%.{decimals}f" if decimals is not None else None)
        self.run_dir = directory
        return metrics


def collect_results(output_dir="graphari_runs"):
    """Combine exported metrics CSVs under a directory into one tidy table."""
    frames = []
    for path in sorted(Path(output_dir).rglob("metrics.csv")):
        frame = pd.read_csv(path)
        frame["run_dir"] = str(path.parent.resolve())
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_experiments(configs, *, output_dir="graphari_runs", data=None, verbose=True):
    """Train an explicit list of configurations and export each model's results.

    Inputs are loaded once. Each numbered subdirectory contains an independent
    checkpoint and CSV outputs; existing directories are never reused silently.
    """
    configs = list(configs)
    if not configs or not all(isinstance(c, ForecastConfig) for c in configs):
        raise ValueError("Provide at least one ForecastConfig.")
    data = data or load_forecasting_data(backend=configs[0].graph_backend)
    output = Path(output_dir).resolve()
    directories = [output / f"{index:02d}-{c.model}-{c.level}-h{c.horizon}"
                   for index, c in enumerate(configs, 1)]
    for directory in directories:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {directory}.")
    frames = []
    for config, directory in zip(configs, directories):
        forecaster = Forecaster(config).fit(data, output_dir=directory, verbose=verbose)
        frame = forecaster.export()
        frame["run_dir"] = str(directory)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
