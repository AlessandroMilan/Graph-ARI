# Public API reference

Use `import graphari as ga` for graphs and forecasting; use
`from graphari import benchmark` for saved results. This reference describes the
API implemented in this checkout, version `1.0.0`.

| Reference | Public names |
| --- | --- |
| [Graphs and data](graphs.md) | Graph, ego_graph, build_graph, build_graphs, get_node_feature_matrix, get_edge_index, load_feature_tables, available_feature_tables, available_epiweeks |
| [Forecasting](forecasting.md) | ForecastConfig, LoadDefaults, available_models, Forecaster, ForecastData, ForecastResult, load_forecasting_data, run_experiments, collect_results |
| [Saved-result benchmarks](benchmark.md) | available_forecasts, load_forecast, evaluate_forecasts, result_tables |

Base installation supports graphs and `benchmark` without PyTorch or RAPIDS.
Configuration, model discovery, and `LoadDefaults` also work without training
dependencies. Accessing other top-level forecasting names, including
`ga.ForecastResult` and `ga.collect_results`, currently loads the optional training
module. Results returned by `benchmark.load_forecast()` expose aggregation and
metrics without importing PyTorch. GPU dependencies are loaded only when needed.

The graph wrapper supports its documented inspection operations rather than the
full NetworkX API. Private modules prefixed with `_` are implementation details.
For task-oriented examples, read the [guide](../README.md).

[← Troubleshooting](../troubleshooting.md) · [Guide contents](../README.md) · [Graphs →](graphs.md)
