"""Bundled inputs, train-only preprocessing, and isolated time windows."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from graphari._backend import Graph, resolve_backend
from graphari._data import DATA_DIR, _align_columns, _normalize_index, _read_municipality_csv
from graphari._graph import _load_nodes, _load_weighted_edges


WEATHER_FEATURES = ("2m_mean_temperature", "total_precipitation", "2m_relative_humidity", "10m_wind_speed")


@dataclass
class ForecastData:
    """Validated input data reusable across all seven models.

    A fixed node order and full topology are retained across time for batching.
    This differs from the historical-existence filtering
    of ``build_graph(week=...)``. Weather has shape [weeks, nodes, 4].
    """

    weeks: list[str]
    node_frame: pd.DataFrame
    mortality: np.ndarray
    weather: np.ndarray
    graph: Graph
    calendar_year_lengths: dict = field(default_factory=dict)

    @property
    def node_order(self):
        return list(self.node_frame.index)


def load_forecasting_data(data_dir=None, *, backend="auto", calendar_year_lengths=None) -> ForecastData:
    """Load bundled or schema-compatible CSVs for training and inference.

    Models use temperature, precipitation, humidity, and wind covariates.
    Graph weights are raw distances here; Gaussian conversion occurs in prepare.
    """
    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    nodes, order = _load_nodes(directory / "edges.csv")
    frame = pd.DataFrame([attrs for _, attrs in nodes], index=pd.Index(order, name="CVEGEO"))
    tables = {}
    for name in ["mortality_cases", *WEATHER_FEATURES]:
        path = directory / f"{name}.csv"
        table = _align_columns(_normalize_index(_read_municipality_csv(path)), order, str(path))
        table = table.apply(pd.to_numeric, errors="coerce")
        if tables and not table.index.equals(tables["mortality_cases"].index):
            raise ValueError(f"Epidemiological weeks do not align in {path}.")
        tables[name] = table
    weeks = list(tables["mortality_cases"].index)
    if weeks != sorted(weeks) or not weeks:
        raise ValueError("Forecasting data weeks must be nonempty and strictly chronological.")
    mortality = np.nan_to_num(tables["mortality_cases"].to_numpy(dtype=np.float32),
                             nan=0.0, posinf=0.0, neginf=0.0)
    if np.any(mortality < 0):
        raise ValueError("Mortality counts cannot be negative.")
    weather = np.stack([tables[n].to_numpy(dtype=np.float32) for n in WEATHER_FEATURES], axis=-1)
    static = frame[["latitude", "longitude", "population"]].to_numpy(dtype=np.float32)
    if not np.isfinite(static).all():
        raise ValueError("Static latitude, longitude, and population must be finite.")
    edges = _load_weighted_edges(directory / "adjacency_matrix.csv", order)
    if not all(np.isfinite(w) for _, _, w in edges):
        raise ValueError("Adjacency distances must be finite.")
    graph = Graph(nodes, edges, {"fixed_node_training_topology": True}, backend=resolve_backend(backend))
    calendar = {int(year): int(length) for year, length in (calendar_year_lengths or {}).items()}
    if any(length not in (52, 53) for length in calendar.values()):
        raise ValueError("Explicit calendar year lengths must be 52 or 53 weeks.")
    return ForecastData(weeks, frame, mortality, weather, graph, calendar)


def region_window_starts(start, end, lookback, horizon, stride=1):
    """History and every target stay within [start, end); no split overlap."""
    return list(range(start, max(start, end - lookback - horizon + 1), stride))


def regime(week):
    if "2020/09" <= week <= "2022/19":
        return 1.0
    if "2022/20" <= week <= "2023/19":
        return 0.5
    return 0.0


def pooling_matrix(data, level):
    n = len(data.node_order)
    if level == "municipality":
        # Avoid a 2478-square identity allocation; None denotes identity pooling.
        return None, data.node_order
    if level == "national":
        return torch.ones(1, n), ["National_Total"]
    states = list(dict.fromkeys(data.node_frame["state"].tolist()))
    ids = {s: i for i, s in enumerate(states)}
    matrix = torch.zeros(len(states), n)
    matrix[[ids[s] for s in data.node_frame["state"]], torch.arange(n)] = 1
    return matrix, states


@dataclass
class PreparedData:
    raw: ForecastData
    dynamic: torch.Tensor
    static: torch.Tensor
    target: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    statistics: dict
    regions: dict
    temporal_weights: torch.Tensor | None


def prepare_data(raw, config, *, statistics=None, training=False):
    target = torch.from_numpy(raw.mortality.copy())
    static = torch.tensor(raw.node_frame[["latitude", "longitude", "population"]].to_numpy(), dtype=torch.float32)
    static[:, 2] = torch.log1p(static[:, 2])
    weather = torch.from_numpy(raw.weather.copy())
    weather[:, :, 1] = torch.log1p(weather[:, :, 1])
    if config.weather_lag:
        indices = torch.arange(len(raw.weeks)).sub(config.weather_lag).clamp_min(0)
        weather = weather[indices]
    regions = {}
    if config.train_end in raw.weeks and config.validation_end in raw.weeks:
        train_end = raw.weeks.index(config.train_end) + 1
        val_end = raw.weeks.index(config.validation_end) + 1
        regions = {"train": (0, train_end), "validation": (train_end, val_end),
                   "test": (val_end, len(raw.weeks)), "full": (0, len(raw.weeks))}
    if training and not regions:
        raise ValueError("Training and validation endpoints must exist in the data.")
    observed_year_lengths = {}
    for label in raw.weeks:
        year, week = map(int, label.split("/"))
        observed_year_lengths[year] = max(week, observed_year_lengths.get(year, 0))
    year_length = dict(observed_year_lengths)
    if statistics is not None and "calendar_year_lengths" in statistics:
        saved_lengths = {int(year): int(length) for year, length in statistics["calendar_year_lengths"].tolist()}
        year_length.update(saved_lengths)
        if any(year in saved_lengths and saved_lengths[year] != length
               for year, length in raw.calendar_year_lengths.items()):
            raise ValueError("Inference cannot change the trained calendar encoding for known years.")
        for year, observed in observed_year_lengths.items():
            if year not in saved_lengths and year not in raw.calendar_year_lengths and observed < 52:
                raise ValueError(f"New partial year {year} needs an explicit calendar_year_lengths={{year: 52 or 53}} when loading inference data.")
    year_length.update(raw.calendar_year_lengths)
    if any(observed > year_length[year] for year, observed in observed_year_lengths.items()):
        raise ValueError("Observed weeks exceed the saved/declared epidemiological calendar year length.")
    if statistics is None:
        if not regions:
            raise ValueError("Training endpoints are required when fitting preprocessing statistics.")
        train_weather = weather[:train_end]
        mean = torch.nanmean(train_weather, dim=0, keepdim=True)
        std = torch.sqrt(torch.nanmean((train_weather - mean).square(), dim=0, keepdim=True)).clamp_min(1e-6)
        national = target[:val_end].sum(dim=1)
        statistics = {
            "weather_mean": torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0),
            "weather_std": torch.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0),
            "static_mean": static.mean(dim=0, keepdim=True),
            "static_std": static.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6),
            "loss_reference_median": national.median(),
            "calendar_year_lengths": torch.tensor(sorted(year_length.items()), dtype=torch.int64),
        }
    static = (static - statistics["static_mean"]) / statistics["static_std"]
    scaled_weather = torch.nan_to_num((weather - statistics["weather_mean"]) / statistics["weather_std"],
                                     nan=0.0, posinf=0.0, neginf=0.0)
    angle = torch.tensor([2 * np.pi * int(w.split("/")[1]) / year_length[int(w.split("/")[0])]
                          for w in raw.weeks], dtype=torch.float64)
    clock = torch.stack([angle.sin(), angle.cos()], dim=-1).float()[:, None, :].expand(-1, len(raw.node_order), -1)
    flag = torch.tensor([regime(w) for w in raw.weeks])[:, None, None].expand(-1, len(raw.node_order), -1)
    pieces = [torch.log1p(target).unsqueeze(-1)]
    if config.include_weather:
        pieces.append(scaled_weather)
    dynamic = torch.cat([*pieces, flag, clock], dim=-1)
    ids = {n: i for i, n in enumerate(raw.node_order)}
    edges = list(raw.graph.edges())
    src = np.array([ids[u] for u, _ in edges], dtype=np.int64)
    dst = np.array([ids[v] for _, v in edges], dtype=np.int64)
    distances = np.array([raw.graph.edges[e]["weight"] for e in edges], dtype=np.float64)
    sigma = float(np.median(distances)) if len(distances) else 1.0
    weights = np.exp(-(distances ** 2) / (sigma ** 2 + 1e-12))
    edge_index = torch.tensor(np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])]), dtype=torch.long)
    edge_weight = torch.tensor(np.concatenate([weights, weights]), dtype=torch.float32)
    temporal = None
    if training:
        national = target[:val_end].sum(dim=1)
        temporal = (statistics["loss_reference_median"] / (national + 1e-5)).clamp(0.1, 1.0)
    return PreparedData(raw, dynamic, static, target, edge_index, edge_weight, statistics, regions, temporal)


class WindowDataset(Dataset):
    def __init__(self, prepared, config, starts, *, weighted=False):
        self.prepared, self.config, self.starts, self.weighted = prepared, config, list(starts), weighted

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        p, c = self.prepared, self.config
        start = self.starts[idx]
        target_start = start + c.lookback
        sample = Data(x=p.dynamic[start:target_start].permute(1, 0, 2).contiguous(),
                      static=p.static, y=p.target[target_start:target_start+c.horizon].T.contiguous(),
                      edge_index=p.edge_index, edge_weight=p.edge_weight,
                      target_start=torch.tensor([target_start]), window_start=torch.tensor([start]))
        if self.weighted:
            weights = p.temporal_weights[target_start:target_start+c.horizon]
            if weights.numel() != c.horizon:
                raise ValueError("Loss weights must not extend past the validation boundary.")
            sample.temporal_weights = weights.mean().unsqueeze(0)
        return sample
