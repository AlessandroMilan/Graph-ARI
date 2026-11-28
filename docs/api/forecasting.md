# Forecasting API

Examples use `import graphari as ga`. Install the checkout's training extra for
training, data objects, and checkpoint operations. Configuration/discovery helpers
work without PyTorch. The [training chapter](../training.md) explains the workflow,
splits, and loss weights; [evaluation](../evaluation.md) explains metric semantics.

## available_models

```python
ga.available_models() -> list[str]
```

Returns graph_wavenet, astgcn, graph_sage, gcn_conv, tcn, lstm, dense.
Canonical identifiers are required by ForecastConfig and ordinary constructors.
The notebook execution order puts Graph-ARI/Graph WaveNet and TCN last.

## LoadDefaults

```python
ga.LoadDefaults(model, level, context, horizon) -> dict
```

`model` accepts canonical identifiers and case-insensitive display names,
including Graph-ARI/Graph WaveNet, GraphSAGE, GCN Conv/Graph Conv, and Dense MLP.
`level` accepts municipality/state/national case-insensitively. `context` accepts
H (weather) or MOH (no weather). `horizon` must be an integer in 1, 2, 4, 8, 12.
Invalid selectors raise `ValueError`.

Each call returns a fresh dictionary accepted by `Forecaster(**options)`, with
250 epochs, all batches, and explicit architecture settings. Ordinary config
fields below otherwise retain their defaults. Presets use dropout 0.10 for every
model and five blocks for both TCN and Graph WaveNet, including national WaveNet.
No external configuration files or training imports are required.

```python
options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
options.update(device="cpu", graph_backend="networkx")
model = ga.Forecaster(**options)
```

## ForecastConfig

```python
ga.ForecastConfig(**options)
config.to_dict() -> dict
config.with_updates(**changes) -> ga.ForecastConfig
```

Frozen dataclass of shared settings. `to_dict()` copies nested settings;
`with_updates()` creates a new validated configuration. Its model_options mapping
is an ordinary dictionary. Do not mutate it when sharing configurations.

### Configuration fields

| Field | Constructor default | Meaning |
| --- | --- | --- |
| `model` | `'dense'` | Canonical architecture identifier; available_models lists choices. |
| `level` | `'municipality'` | municipality, state, national supervision/output. |
| `include_weather` | `True` | True for H; False for MOH. |
| `horizon` | `1` | Positive target-lead count; presets support 1,2,4,8,12. |
| `lookback` | `26` | Positive history-window length in weeks. |
| `stride` | `1` | Positive step between window origins. |
| `weather_lag` | `2` | Nonnegative weather shift in weeks. |
| `train_end` | `'2022/52'` | Inclusive last training week. |
| `validation_end` | `'2023/52'` | Inclusive last validation week; later observations form test. |
| `batch_size` | `4` | Positive number of windows per batch. |
| `max_epochs` | `10` | Positive optimization epoch limit. |
| `learning_rate` | `0.001` | Positive AdamW learning rate. |
| `weight_decay` | `0.0001` | Nonnegative AdamW weight decay. |
| `patience` | `50` | Positive epochs without validation improvement before stopping. |
| `lr_patience` | `6` | Positive plateau-scheduler patience. |
| `min_learning_rate` | `1e-05` | Positive scheduler lower bound. |
| `grad_clip` | `1.0` | Positive gradient norm clipping limit. |
| `seed` | `7` | Random seed for Python, NumPy, and PyTorch. |
| `device` | `'auto'` | auto, cpu, cuda, or a valid PyTorch device string. |
| `graph_backend` | `'auto'` | auto, networkx, cugraph input graph backend. |
| `deterministic` | `True` | Requests deterministic PyTorch algorithms with warning-only fallback. |
| `model_options` | `{}` | Architecture overrides, table below. |
| `max_train_batches` | `None` | Positive batch limit or None for all; smoke checks only. |
| `max_validation_batches` | `None` | Positive batch limit or None for all; smoke checks only. |

Split endpoints normalize to YYYY/WW and train_end must precede validation_end.
Training requires endpoints present in the supplied data and complete
lookback+horizon windows in each training/validation region. Invalid model,
level, backend, numeric limits, or architecture mapping types raise ValueError;
unsupported constructor fields raise TypeError. Some architecture/device errors
are discovered during the forward check or fit rather than construction.

### Model-specific options

Pass architecture overrides in `model_options`; input dimensions, num_nodes,
horizon, and agg_matrix are resolved from the data and cannot be overridden here.
The following are direct-constructor defaults; LoadDefaults overrides dropout to
0.10 and TCN/WaveNet depth to five as described above.

| Model | Accepted options and direct defaults |
| --- | --- |
| `dense` | `static_hidden=16`, `dropout=0.1` |
| `lstm` | `static_hidden=16`, `hidden_dim=64`, `num_layers=2`, `dropout=0.1` |
| `gcn_conv` | `temporal_hidden=48`, `static_hidden=16`, `spatial_hidden=96`, `dropout=0.25` |
| `graph_sage` | `temporal_hidden=48`, `static_hidden=16`, `spatial_hidden=96`, `dropout=0.25` |
| `astgcn` | `temporal_hidden=64`, `static_hidden=16`, `spatial_hidden=64`, `spatial_attention_hidden=64`, `temporal_attention_hidden=64`, `dropout=0.1` |
| `graph_wavenet` | `static_hidden=16`, `residual_channels=64`, `dilation_channels=64`, `num_dilation_layers=5`, `dilation_base=2`, `adaptive_emb_dim=16`, `dropout=0.1`, `mix_alpha=0.5`, `add_self_loops=True` |
| `tcn` | `static_hidden=16`, `residual_channels=64`, `num_layers=4`, `dilation_base=2`, `kernel_size=2`, `dropout=0.1` |

Direct national Graph WaveNet uses four dilation layers; other levels use five.
Direct TCN uses four layers. Dense uses the final dynamic timestep, not a learned
sequence encoder; all models receive the same prepared history-window shape.
Unsupported option names or reserved input-dimension overrides raise ValueError
when building the model. PyTorch validates incompatible architecture dimensions.

## load_forecasting_data

```python
ga.load_forecasting_data(data_dir=None, *, backend="auto",
                         calendar_year_lengths=None) -> ga.ForecastData
```

Default data is bundled with the package. A custom directory must supply
mortality_cases.csv, 2m_mean_temperature.csv, total_precipitation.csv,
2m_relative_humidity.csv, 10m_wind_speed.csv, edges.csv, and adjacency_matrix.csv
with the [bundled schema](../../graphari/data/README.md), including matching
municipality sets and chronological unique weeks. All weather files are loaded
even for MOH. Topology uses all nodes, independent of historical creation dates.

`backend` selects graph initialization independently of the training device.
`calendar_year_lengths` maps years to 52 or 53, needed for new partial years when
reusing fitted calendar preprocessing. Known years must preserve saved lengths.
Missing files raise FileNotFoundError; invalid identifiers, dates, static values,
negative mortality, or spatial mismatches raise ValueError. Mortality missing or
nonfinite numeric cells become zero; weather missing values are standardized and
filled during preprocessing. Do not rely on imputation to correct schema errors.

## ForecastData

```python
ga.ForecastData(weeks, node_frame, mortality, weather, graph,
                calendar_year_lengths={})
```

Prefer the validated loader. Fields: weeks is ordered labels; node_frame has one
row per CVEGEO and metadata; mortality is float32 `(weeks, nodes)`; weather is
float32 `(weeks, nodes, 4)` ordered temperature/precipitation/humidity/wind; graph
is the fixed Graph wrapper; calendar_year_lengths supplies optional declarations.
The `node_order` property returns node_frame index order as a list. H prepares
eight dynamic channels and MOH four; static inputs have three channels.

## Forecaster

```python
ga.Forecaster(config=None, **config_values)
```

Supply either a ForecastConfig or its keyword fields, not both. Passing a dict as
positional config raises TypeError. Models start unfitted. `device='auto'` selects
CUDA when PyTorch can access it; cpu forces CPU and cuda requires CUDA.

### check_model

```python
model.check_model(data=None) -> dict
```

Loads bundled inputs unless ForecastData is supplied and checks a full-size
forward pass without optimization or artifacts. Returns model, device, trained
(False), node_output_shape, finite, parameters, architecture. It leaves the
Forecaster unfitted. Missing history or nonfinite predictions raise an error.

### fit

```python
model.fit(data=None, *, output_dir=None, overwrite=False, verbose=False) -> Forecaster
```

Loads inputs if needed, fits preprocessing, optimizes weighted Poisson loss, and
restores the best weighted-validation-loss weights. Returns self. Output directory
is optional; when supplied, writes best_model.pt and history.csv. Nonempty
directories raise FileExistsError unless overwrite=True. Batch limits affect
optimization only. Inspect config, data, device, history, best_epoch,
best_val_loss, training_seconds, and run_dir after fitting. Nonfinite loss or
gradients fail; CUDA/architecture/operation failures propagate.

### forecast

```python
model.forecast(data=None, *, origin_week=None) -> pandas.DataFrame
```

Predicts H future leads from one origin, defaulting to the latest input week.
An explicit origin_week must exactly match a supplied label and have sufficient
history. Returns H × output-units counts with RangeIndex named lead_weeks, 1..H;
attrs contain origin_week, level, model. No future observations/weather are
required. Output units follow municipal/state order or National_Total.

### predict

```python
model.predict(data=None, *, region="full") -> ga.ForecastResult
```

Regions: train, validation, test, full. Windows keep history and all targets
inside the chosen region. Historical predictions average overlapping windows;
unsupported dates remain NaN and support records contributing-window counts.
The returned frames span all supplied dates; dates outside selected coverage
are unsupported. Invalid regions or no complete windows raise ValueError.

### evaluate

```python
model.evaluate(data=None, *, region="test", decimals=2) -> dict
```

Equivalent to predict(region=region).metrics(decimals=decimals). Uses consensus
errors; full precision is available with decimals=None.

### save and load

```python
model.save(path) -> pathlib.Path
ga.Forecaster.load(path, *, data=None, device="auto") -> ga.Forecaster
```

Save writes one checkpoint atomically via a temporary file, creating parent
directories. It contains weights, settings, fitted preprocessing, spatial checks,
and training history; it does not contain original time series or a resumable
optimizer/scheduler. Existing checkpoint files are replaced. Load accepts a file
or a directory containing best_model.pt, checks format/spatial compatibility,
and returns a fitted model for inference. Calling fit again starts new training.

Data defaults to bundled inputs using the saved graph backend. For CPU restoration
of a checkpoint saved with forced cuGraph, pass CPU-loaded data explicitly:

```python
cpu_data = ga.load_forecasting_data(backend="networkx")
restored = ga.Forecaster.load("forecast.pt", data=cpu_data, device="cpu")
```

Updated time series must retain municipality order, state mapping, static values,
and weighted topology. Invalid checkpoint formats or spatial/calendar mismatch
raise ValueError; missing files raise FileNotFoundError.

### export

```python
model.export(output_dir=None, *, result=None, decimals=2) -> pandas.DataFrame
```

Uses output_dir or the last run_dir; an in-memory model needs an explicit path.
Default result is full historical predict(). Supply a matching native-level
ForecastResult to change coverage. Writes best_model.pt, history.csv,
latest_forecast.csv, overlap_support.csv, one combined metrics.csv, and
predictions_LEVEL.csv/observations_LEVEL.csv at native and all coarser levels.
Named files are replaced. Returns the combined metric table. Dates outside
selected support remain in prediction files as NaN. Values are not rounded;
metric numbers/CSV formatting default to two decimals. Invalid precision,
unit order, or result level raises ValueError.

Forecast/predict/evaluate/save/export require a fitted or loaded model, otherwise
RuntimeError. Alternate data is checked against fitted spatial inputs.

## ForecastResult

```python
ga.ForecastResult(predictions, observations, support, level, node_states, metadata={})
result.aggregate(level) -> ForecastResult
result.metrics(*, start_week=None, end_week=None, decimals=2) -> dict
```

Prefer results from predict() or benchmark.load_forecast(). Predictions and
observations are aligned week × unit DataFrames. Support is a week-indexed Series;
level is municipality/state/national; node_states maps CVEGEO to state; metadata
records origin information. DataFrame index is named Date.

Aggregate permits the same or coarser level only: municipality→state→national.
It sums before computing errors, preserves missing dates and support, and copies
metadata. Same-level aggregation returns self. Invalid/finer targets raise
ValueError. National output is a single National_Total column.

Metrics return evaluation_level, start_week, end_week, integer n_weeks/n_units,
wmape, rmse, pbias, and mae. Actual training support also
adds min_overlap/max_overlap. Archived support is only binary availability and
therefore omits overlap bounds. Dates are inclusive and unsupported dates are
excluded. No supported dates or incomplete finite values raise ValueError.
WMAPE/PBIAS are percentages, positive PBIAS means underprediction; RMSE/MAE are
counts per unit-week. Zero observed totals return None for percentage metrics.
Precision is a nonnegative integer or None; bool, negative, and other types
raise ValueError. Rounding affects the four metrics only, never predictions or
integer coverage fields. See [formulas](../evaluation.md).

## run_experiments

```python
ga.run_experiments(configs, *, output_dir="graphari_runs", data=None,
                   verbose=True) -> pandas.DataFrame
```

Requires a nonempty iterable of ForecastConfig objects, not dictionaries. Loads
inputs once using the first configuration's graph backend unless data is given.
Runs sequentially in numbered model/level/horizon directories; existing nonempty
run directories raise FileExistsError. Returns exported metrics with run_dir.

```python
base = ga.ForecastConfig(**ga.LoadDefaults("GCN Conv", "State", "H", 12))
configs = [base.with_updates(seed=s, max_epochs=10) for s in (7, 8)]
# Choose a fresh directory for each sweep.
summary = ga.run_experiments(configs, output_dir="graphari_runs/my-sweep")
```

## collect_results

```python
ga.collect_results(output_dir="graphari_runs") -> pandas.DataFrame
```

Recursively concatenates metrics.csv files and adds resolved run_dir. No files
returns an empty DataFrame. Existing exports may already be rounded. This table
uses include_weather/region and is not directly the benchmark schema, which needs
context/named period. Re-score predictions for the desired dates using the
[evaluation adapter](../evaluation.md#turn-newly-trained-results-into-comparison-tables).

[← Graphs](graphs.md) · [API contents](README.md) · [Benchmarks →](benchmark.md)
