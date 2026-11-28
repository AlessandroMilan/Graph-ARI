"""Optional training settings; importing this module does not load Torch."""

from dataclasses import asdict, dataclass, field, replace
import math

from graphari._data import normalize_epiweek


MODELS = ("graph_wavenet", "astgcn", "graph_sage", "gcn_conv", "tcn", "lstm", "dense")
LEVELS = ("municipality", "state", "national")


@dataclass(frozen=True)
class ForecastConfig:
    """Training options shared by all models.

    Usually pass options directly to ``Forecaster(model='dense', max_epochs=10)``.
    Use this class when reusing settings across several models. Batch limits
    allow short checks without changing data splits or fitted preprocessing.
    """

    model: str = "dense"
    level: str = "municipality"
    include_weather: bool = True
    horizon: int = 1
    lookback: int = 26
    stride: int = 1
    weather_lag: int = 2
    train_end: str = "2022/52"
    validation_end: str = "2023/52"
    batch_size: int = 4
    max_epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.0001
    patience: int = 50
    lr_patience: int = 6
    min_learning_rate: float = 1e-5
    grad_clip: float = 1.0
    seed: int = 7
    device: str = "auto"
    graph_backend: str = "auto"
    deterministic: bool = True
    model_options: dict = field(default_factory=dict)
    max_train_batches: int | None = None
    max_validation_batches: int | None = None

    def __post_init__(self):
        for value, allowed, name in [(self.model, MODELS, "model"),
                                     (self.level, LEVELS, "level"),
                                     (self.graph_backend, ("auto", "cugraph", "networkx"), "graph_backend")]:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}.")
        for name in ["horizon", "lookback", "stride", "batch_size", "max_epochs", "patience", "lr_patience"]:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ["max_train_batches", "max_validation_batches"]:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None.")
        if not isinstance(self.weather_lag, int) or self.weather_lag < 0:
            raise ValueError("weather_lag must be a non-negative integer.")
        if not all(math.isfinite(v) for v in [self.learning_rate, self.min_learning_rate, self.grad_clip, self.weight_decay]):
            raise ValueError("Learning rates, grad_clip, and weight_decay must be finite.")
        if self.learning_rate <= 0 or self.min_learning_rate <= 0 or self.grad_clip <= 0 or self.weight_decay < 0:
            raise ValueError("Learning rates and grad_clip must be positive; weight_decay cannot be negative.")
        object.__setattr__(self, "train_end", normalize_epiweek(self.train_end))
        object.__setattr__(self, "validation_end", normalize_epiweek(self.validation_end))
        if self.train_end >= self.validation_end:
            raise ValueError("train_end must precede validation_end.")
        if not isinstance(self.model_options, dict):
            raise ValueError("model_options must be a dictionary.")
        if not isinstance(self.include_weather, bool):
            raise ValueError("include_weather must be True or False.")

    def to_dict(self):
        return asdict(self)

    def with_updates(self, **changes):
        return replace(self, **changes)


def available_models():
    """Return the seven model names accepted by Forecaster."""
    return list(MODELS)


def LoadDefaults(model, level, context, horizon):
    """Return a fresh dictionary of standard Forecaster settings.

    Accept model names from :func:`available_models` or display names such as
    ``"GCN Conv"`` and ``"Graph WaveNet"``. Levels are municipality, state,
    and national; context is H (with weather) or MOH (without weather); forecast
    horizons are 1, 2, 4, 8, and 12 weeks. Names are case-insensitive.

    The preset uses up to 250 epochs, all batches, and explicit architecture
    settings. Pass the result as ``Forecaster(**LoadDefaults(...))``. Edit the
    returned dictionary to override individual settings without changing any
    other call's defaults. Loading settings does not import Torch or GPU code.
    """
    aliases = {name.replace("_", ""): name for name in MODELS}
    aliases.update({"graphari": "graph_wavenet", "graphconv": "gcn_conv", "densemlp": "dense"})
    token = "".join(c for c in model.casefold() if c.isalnum()) if isinstance(model, str) else ""
    if token not in aliases:
        raise ValueError(f"model must be one of {MODELS} or its display name, got {model!r}.")
    model = aliases[token]
    level = level.strip().lower() if isinstance(level, str) else level
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}.")
    context = context.strip().upper() if isinstance(context, str) else context
    if context not in ("H", "MOH"):
        raise ValueError(f"context must be 'H' or 'MOH', got {context!r}.")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon not in (1, 2, 4, 8, 12):
        raise ValueError(f"horizon must be one of (1, 2, 4, 8, 12), got {horizon!r}.")

    options = {"static_hidden": 16, "dropout": 0.10}
    if model == "graph_wavenet":
        options.update(residual_channels=64, dilation_channels=64,
                       num_dilation_layers=5, dilation_base=2, adaptive_emb_dim=16,
                       mix_alpha=0.5, add_self_loops=True)
    elif model == "astgcn":
        options.update(temporal_hidden=64, spatial_hidden=64,
                       spatial_attention_hidden=64, temporal_attention_hidden=64)
    elif model in ("graph_sage", "gcn_conv"):
        options.update(temporal_hidden=48, spatial_hidden=96)
    elif model == "tcn":
        options.update(residual_channels=64, num_layers=5, dilation_base=2, kernel_size=2)
    elif model == "lstm":
        options.update(hidden_dim=64, num_layers=2)

    return ForecastConfig(model=model, level=level, include_weather=context == "H",
                          horizon=horizon, max_epochs=250, model_options=options).to_dict()
