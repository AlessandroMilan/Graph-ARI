"""Train neural networks and forecast directly from bundled municipal data.

Install ``graphari[training]`` to use the optional PyTorch/PyG implementation.
Configuration and model discovery are available without training dependencies.
"""

from .config import ForecastConfig, LoadDefaults, available_models

__all__ = ["ForecastConfig", "Forecaster", "ForecastData", "ForecastResult",
           "load_forecasting_data", "run_experiments", "collect_results",
           "available_models", "LoadDefaults"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    try:
        from . import _api
    except ModuleNotFoundError as exc:
        if exc.name in {"torch", "torch_geometric"} or (exc.name or "").startswith("torch_geometric."):
            raise ImportError("Forecasting requires optional dependencies: pip install 'graphari[training]'. "
                              "Install a suitable PyTorch CPU/CUDA wheel first if needed.") from exc
        raise
    value = getattr(_api, name)
    globals()[name] = value
    return value
