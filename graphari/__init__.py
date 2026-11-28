"""
graphari
========
Weekly municipal GPU/CPU graphs for geostatistical analysis of ARI mortality
and climate covariates in Mexico.

Quick start
-----------
>>> import graphari
>>> G = graphari.build_graph(week="2025/53", backend="networkx")
>>> X, order = graphari.get_node_feature_matrix(G)
>>> edge_index = graphari.get_edge_index(G, order)
"""

from graphari._backend import Graph, ego_graph
from graphari._data import (
    available_feature_tables,
    available_epiweeks,
    load_feature_tables,
)
from graphari._graph import (
    build_graph,
    build_graphs,
    get_edge_index,
    get_node_feature_matrix,
)

__version__ = "1.0.0"
__author__ = "Hector Alessandro Milan"
__all__ = [
    "Graph",
    "ego_graph",
    "build_graph",
    "build_graphs",
    "get_node_feature_matrix",
    "get_edge_index",
    "load_feature_tables",
    "available_feature_tables",
    "available_epiweeks",
    "ForecastConfig",
    "LoadDefaults",
    "Forecaster",
    "ForecastData",
    "ForecastResult",
    "load_forecasting_data",
    "run_experiments",
    "collect_results",
    "available_models",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from graphari import forecasting
    value = getattr(forecasting, name)
    globals()[name] = value
    return value
