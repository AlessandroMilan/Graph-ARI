# Train models and make forecasts

[Previous: Data and graphs](data-and-graphs.md) · [Documentation](README.md) · [Next: Evaluation](evaluation.md)

All seven models train on the municipal data supplied with Graph-ARI. Install
the [training dependencies](getting-started.md), then use the same `Forecaster`
interface for fitting, historical evaluation, future forecasts, and checkpoints.

## Start with an end-to-end run

```python
from datetime import datetime
from pathlib import Path
import graphari as ga

run_dir = Path("graphari_runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
model = ga.Forecaster(
    model="dense", level="state", horizon=12, max_epochs=10,
).fit(output_dir=run_dir, verbose=True)

future = model.forecast()                 # 12 leads × 32 states
test_result = model.predict(region="test")
print(test_result.metrics())
model.export(result=test_result)
```

No input paths are needed for bundled data. `fit()` restores the weights with
the lowest validation loss. The future forecast is a DataFrame indexed by
`lead_weeks`, starting at 1; its `attrs["origin_week"]` records the last input
week. It requires past observations and weather only.

Without `output_dir`, fitting stays in memory. Call `save(path)` or
`export(output_dir=...)` when you want files. Choose a fresh directory for each
run; fitting into a nonempty directory raises an error unless
`overwrite=True` is supplied explicitly.

## Choose a model and its settings

The notebooks below run **State / H / 12** configurations. Their order also
works well for execution checks, with Graph WaveNet and TCN last.

| Model identifier | What it learns | Complete notebook |
| --- | --- | --- |
| `dense` | An MLP using the final dynamic timestep and static inputs | [Dense](../notebooks/train_dense_state_h12.ipynb) |
| `lstm` | Temporal sequences with an LSTM | [LSTM](../notebooks/train_lstm_state_h12.ipynb) |
| `gcn_conv` | Temporal sequences and distance-weighted graph convolutions | [GCN Conv](../notebooks/train_gcn_conv_state_h12.ipynb) |
| `graph_sage` | Temporal sequences and GraphSAGE neighborhood aggregation | [GraphSAGE](../notebooks/train_graph_sage_state_h12.ipynb) |
| `astgcn` | Temporal encoding with spatial and temporal attention | [ASTGCN](../notebooks/train_astgcn_state_h12.ipynb) |
| `graph_wavenet` | Dilated temporal convolutions with geographic and adaptive graph mixing | [Graph WaveNet](../notebooks/train_graph_wavenet_state_h12.ipynb) |
| `tcn` | Dilated temporal convolutions without graph mixing | [TCN](../notebooks/train_tcn_state_h12.ipynb) |

`ga.available_models()` lists the accepted identifiers. Ordinary constructor
options provide a small starting configuration: `dense`, municipality
supervision, weather included, a one-week horizon, and ten epochs. For an
explicit preset, use `LoadDefaults`:

```python
options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
options["device"] = "auto"
model = ga.Forecaster(**options).fit()
```

`LoadDefaults(model, level, context, horizon)` returns a new dictionary. It
accepts case-insensitive model identifiers or display names, the levels
`municipality`, `state`, and `national`, the contexts `H` and `MOH`, and the
horizons `1`, `2`, `4`, `8`, and `12` weeks. These presets use all batches,
up to 250 epochs, 26 history weeks, batch size 4, and explicit architecture
settings. They use dropout 0.10 and five blocks for TCN and Graph WaveNet.

The constructor defaults and presets are different. For example, a direct TCN
constructor uses four blocks; the preset supplies five. A direct national
Graph WaveNet constructor uses four blocks; its preset supplies five. Both
paths currently use `weight_decay=0.0001`. Inspect or edit the returned
dictionary before fitting when you need specific settings.

## Start with a short run

For a short execution check, limit epochs and batches explicitly:

```python
options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
options.update(max_epochs=1, max_train_batches=2, max_validation_batches=2)
model = ga.Forecaster(**options).fit()
```

Remove the batch limits, or set them to `None`, for normal training. They limit
optimization work per epoch; they do not change the chronological splits or
the observations used to fit preprocessing and loss weights. A short check
establishes execution, not forecast quality. See the
[forecasting API reference](api/forecasting.md) for every configuration field,
its default, and model-specific architecture options.

## H and MOH inputs

H includes mortality history and four weather channels: temperature,
precipitation, relative humidity, and wind speed. MOH omits the weather
channels. Both include calendar sine/cosine features, the regime indicator,
latitude, longitude, and population.

```python
h_options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
moh_options = ga.LoadDefaults("GCN Conv", "State", "MOH", 12)

# Equivalent context selection when supplying constructor options directly:
moh_model = ga.Forecaster(
    model="gcn_conv", level="state", horizon=12,
    include_weather=False, max_epochs=10,
)
```

H has eight dynamic channels; MOH has four. Dewpoint is available through the
graph data API but is not a forecasting-model input. The current forecasting
loader reads all four climate files even for MOH, so schema-compatible custom
data must still provide them.

## Understand the splits and preprocessing

Default data regions are:

| Region | Inclusive weeks | Purpose |
| --- | --- | --- |
| `train` | `2003/01–2022/52` | Parameter optimization |
| `validation` | `2023/01–2023/52` | Scheduler, early stopping, and checkpoint selection |
| `test` | `2024/01–2025/53` | Held-out evaluation |
| `full` | `2003/01–2025/53` | Historical consensus reconstruction |

Set `train_end` and `validation_end` to change the boundaries. Both endpoints
must exist in the supplied data, and training must end first.

Every training, validation, or test sample keeps **its complete history and
all targets inside that region**. With 26 history weeks, the first possible
validation target is `2023/27`; the first possible isolated test target is
`2024/27`. A sample also needs its entire forecast horizon to fit before the
region ends. `predict(region="full")` constructs windows across the full
history instead, so its consensus coverage differs from isolated test
coverage. Use the [evaluation guide](evaluation.md) to select the appropriate
comparison.

Mortality enters dynamic features as `log1p(mortality)`; targets remain death
counts. Precipitation is also transformed with `log1p`. Weather is lagged by
two weeks by default; unavailable initial lag positions repeat the first
weather observation. Weather means and population standard deviations are
fitted per municipality and channel on the training region only. Missing or
nonfinite standardized weather values become zero.

Static inputs are latitude, longitude, and `log1p(population)`, standardized
across municipalities. Calendar features use the supplied year's 52/53-week
length, without reinterpreting labels as ISO dates. The regime indicator is
1 during `2020/09–2022/19`, 0.5 during `2022/20–2023/19`, and 0 elsewhere.
Saved preprocessing is reused for inference and checkpoint loading.

Training keeps a fixed municipality order and topology for every week. It
does not apply the historical municipality-creation filtering used by
`build_graph(week=...)`. State and national supervision sum municipal counts
after the model predicts them; selecting state supervision does not reduce
the number of municipal inputs.

## Loss weighting and checkpoint selection

Training and validation use the same bounded inverse-mortality weighting,
sometimes referred to as IPW. Let `c_t` be total national mortality at week
`t`, and let `R` contain all weeks through `validation_end`, including both
training and validation:

```text
c_ref = torch.median({c_t : t in R})
v_t   = clip(c_ref / (c_t + 1e-5), 0.1, 1.0)
w_b   = mean(v_t over the H target weeks of sample b)
```

`torch.median` uses the lower middle value when the reference count is even.
Each sample's `w_b` multiplies its Poisson negative log-likelihood at every
spatial unit and target lead. The loss is computed after pooling to the
supervision level and averaged over the batch, units, and leads. The reference
median and weekly weights therefore include validation observations by
design. **Test observations never enter this reference or its weights.**

Inference and evaluation do not read target-dependent temporal loss weights.
Evaluation metrics are unweighted consensus errors. Training uses AdamW,
gradient clipping, a plateau scheduler with reduction factor 0.5, and early
stopping; the scheduler and best-checkpoint selection monitor weighted
validation loss. `patience`, `lr_patience`, and `max_epochs` control those
limits.

## Select CPU and GPU behavior independently

`device` selects the PyTorch compute device. `graph_backend` selects how input
graph topology is constructed. They are independent:

```python
# CPU graph loading, GPU neural-network training:
model = ga.Forecaster(
    model="gcn_conv", device="cuda", graph_backend="networkx",
)

# CPU throughout:
model = ga.Forecaster(
    model="gcn_conv", device="cpu", graph_backend="networkx",
)
```

`device="auto"` uses CUDA when PyTorch can access it, otherwise CPU.
`device="cuda"` requires CUDA. `graph_backend="auto"` tries cuGraph and falls
back to NetworkX when backend availability or initialization fails;
`"cugraph"` requires successful GPU initialization. Graph construction on a
GPU does not by itself prove that neural-network training uses a GPU. For the
graph wrapper's operations and backend inspection, see the
[graphs API](api/graphs.md).

## Save, reload, and reuse data

`fit(output_dir=...)` writes `best_model.pt` and `history.csv` after training.
`save(path)` writes a checkpoint containing weights, configuration, fitted
preprocessing, spatial compatibility data, and training history. It does not
include the input time series or optimizer/scheduler state; loading restores
inference, not a resumable optimizer session. Calling `fit()` again starts
training again.

`export()` additionally writes:

| Files | Contents |
| --- | --- |
| `predictions_<level>.csv`, `observations_<level>.csv` | The selected consensus result at its native and coarser levels |
| `overlap_support.csv` | The number of contributing forecast windows per week |
| `latest_forecast.csv` | The latest single-origin future forecast |
| `metrics.csv` | Metrics for each exported spatial level |

Pass `result=model.predict(region="test")` to export isolated test results;
the default export reconstructs the full historical consensus. Predictions
and observations remain continuous/full precision. Metrics default to two
decimals; use `export(..., decimals=None)` for later numerical comparisons.

To reload on a CPU-only machine, explicitly load inputs on the CPU as well.
This also handles checkpoints whose saved configuration required cuGraph:

```python
cpu_data = ga.load_forecasting_data(backend="networkx")
restored = ga.Forecaster.load(
    run_dir / "best_model.pt", data=cpu_data, device="cpu",
)
print(restored.forecast())
```

Updated or custom inputs use the same loader:

```python
updated = ga.load_forecasting_data(
    "my_data", backend="networkx",
    calendar_year_lengths={2026: 52},  # Declare the actual length of a new partial year.
)
restored = ga.Forecaster.load("forecast.pt", data=updated, device="cpu")
future = restored.forecast()
```

The directory must follow the [data schema](data-and-graphs.md). A checkpoint
accepts updated time-series observations but requires the same municipality
order, state mapping, static attributes, and weighted topology. Previously
encoded calendar years must keep their saved lengths; declare the 52/53-week
length for a new partial year explicitly.

## Run an explicit configuration sweep

Use `ForecastConfig` objects for reusable settings and `run_experiments`.
`LoadDefaults` returns a dictionary, so convert it first:

```python
base = ga.ForecastConfig(**ga.LoadDefaults("GCN Conv", "State", "H", 12))
configs = [base.with_updates(seed=seed, max_epochs=10) for seed in (7, 8)]
data = ga.load_forecasting_data(backend="networkx")
sweep_dir = Path("graphari_runs") / datetime.now().strftime("sweep-%Y%m%d-%H%M%S-%f")

summary = ga.run_experiments(configs, data=data, output_dir=sweep_dir)
combined = ga.collect_results(sweep_dir)
```

Inputs are loaded once and each configuration gets a numbered output
directory. Without explicit `data`, the first configuration's graph backend
is used for the shared input load. `collect_results` concatenates exported
metrics; the [evaluation chapter](evaluation.md) shows how to construct the
separate schema required by comparison tables.

[Previous: Data and graphs](data-and-graphs.md) · [Next: Evaluation](evaluation.md)
