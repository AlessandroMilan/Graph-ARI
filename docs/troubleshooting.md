# Troubleshooting

[Previous: Reproducibility](reproducibility.md) · [Documentation](README.md) · [Next: API reference](api/README.md)

Start by identifying the Python environment and the stage that failed: input
loading, graph initialization, training, inference, or result scoring. The
following fixes match errors raised by the package.

## Training imports fail

`ImportError: Forecasting requires optional dependencies` means the active
interpreter cannot import PyTorch or PyTorch Geometric. Install the training
extra in that interpreter:

```bash
python -m pip install -e '.[training,notebook]'
```

Check which interpreter the notebook kernel uses:

```python
import sys
print(sys.executable)
```

The `notebook` extra installs execution/plotting tools and a Python kernel;
it does **not** install the JupyterLab application. Install and launch that
separately if needed:

```bash
python -m pip install jupyterlab
python -m ipykernel install --user --name graphari --display-name 'Python (Graph-ARI)'
python -m jupyterlab
```

Select the registered kernel in JupyterLab. See
[installation](getting-started.md) for environment and optional dependency choices.

## CUDA or cuGraph is unavailable

`CUDA training was requested but PyTorch cannot access a GPU` concerns the
neural-network device. Inspect PyTorch in the same interpreter:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
```

Use `device="cpu"` to train on the CPU, or install a CUDA-enabled PyTorch
build compatible with the machine's driver. `device="auto"` selects the CPU
when CUDA is unavailable.

`cuGraph initialization failed` concerns the graph backend. Use
`graph_backend="networkx"` for CPU graph construction, or install the
appropriate `gpu-cu12`/`gpu-cu13` extra and a compatible CUDA runtime.
Automatic backend selection can fall back during initialization; a forced
`"cugraph"` backend raises instead. Invalid input data and graph-operation
failures are not converted into automatic CPU fallbacks.

These controls are independent. This configuration trains with CUDA while
loading the graph on the CPU:

```python
import graphari as ga
options = ga.LoadDefaults("GCN Conv", "State", "H", 12)
options.update(device="cuda", graph_backend="networkx")
model = ga.Forecaster(**options)
```

Use `device="cpu", graph_backend="networkx"` for CPU throughout. The
repository's `requirements-training-cu129.txt` records its tested Linux CUDA
12.9 training environment; choose installation dependencies for your own
platform. See the [graphs API](api/graphs.md) for backend inspection and
the [forecasting API](api/forecasting.md) for device settings.

## Training runs out of GPU memory

Reduce `batch_size`, starting with 1. State and national supervision still
encode all municipalities before pooling, so a coarser output level does not
shrink the input graph. Batch-count limits shorten a run but do not reduce the
memory required by one batch.

For a quick execution check:

```python
options.update(
    batch_size=1, max_epochs=1,
    max_train_batches=1, max_validation_batches=1,
)
model = ga.Forecaster(**options).fit()
```

Larger architecture changes belong in the model's documented `model_options`.
Changing those options also changes the experiment being run. The seven
training notebooks keep their normal presets; the validation script applies
short-run overrides externally.

## A configuration dictionary is rejected

`config must be a ForecastConfig` means a dictionary was passed as the
positional configuration. Expand `LoadDefaults` when creating a forecaster:

```python
options = ga.LoadDefaults("TCN", "State", "H", 12)
model = ga.Forecaster(**options)
```

For `run_experiments`, convert each dictionary to `ga.ForecastConfig(**options)`.
That function accepts configuration objects, not dictionaries. Supply either
a `ForecastConfig` or constructor keywords to `Forecaster`, not both.

`Unsupported model option` means an architecture keyword is unknown or is
reserved for input dimensions. Check the [forecasting API](api/forecasting.md)
for that model's exact names; for example, TCN uses `num_layers`, whereas
Graph WaveNet uses `num_dilation_layers`.

## An output directory is not empty

`Output directory is not empty` is raised by `fit()` or `run_experiments()`
when a requested run directory already contains files. Choose a fresh
directory for another run:

```python
from datetime import datetime
from pathlib import Path

run_dir = Path("graphari_runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
model.fit(output_dir=run_dir)
```

Use `overwrite=True` with `fit()` only when you intend to replace its training
outputs. `export()` writes its named files to the supplied directory, so use
separate export directories when preserving several results. If an in-memory
model raises `Provide output_dir to export an in-memory model`, call
`model.export(output_dir=run_dir)`.

## No complete windows, or split endpoints are missing

`Training and validation endpoints must exist in the data` means the configured
weeks are absent. Set `train_end` and `validation_end` to actual supplied
labels, in chronological order.

`No complete history/target windows` means the selected region cannot fit
`lookback + horizon` weeks at the chosen stride. Reduce history/horizon or
provide a longer region. A validation or test window cannot borrow history
from the previous split. With default history, their first 26 weeks are
inputs before any targets can be scored.

`Fit or load a model before forecasting` means there is no trained model.
Call `.fit()` or `ga.Forecaster.load(...)` before `.forecast()`, `.predict()`,
`.evaluate()`, `.save()`, or `.export()`.

## Custom inputs fail alignment or checkpoint checks

Municipality columns must normalize to unique five-character CVEGEO strings.
Every required time-series table must have matching municipalities and weeks.
Reordered matching columns are aligned explicitly; missing, unexpected, or
duplicate normalized columns raise errors. Keep supplied week labels such as
`2025/53` instead of converting them to a different calendar. The
[data guide](data-and-graphs.md) lists the required CSV schema.

`Data must preserve the trained municipality order, static attributes, and
topology` means inference inputs do not match the checkpoint's spatial inputs.
Updated mortality and weather are allowed, but municipality order, states,
coordinates/population, and weighted edges must match the trained data.

To reload a checkpoint on a CPU-only machine, pass CPU-loaded inputs as well
as `device="cpu"`. This avoids reusing a saved forced-cuGraph setting:

```python
cpu_data = ga.load_forecasting_data(backend="networkx")
restored = ga.Forecaster.load("forecast.pt", data=cpu_data, device="cpu")
```

If you trained on custom inputs, replace the loader call with
`ga.load_forecasting_data("my_data", backend="networkx")` using compatible
inputs. A checkpoint does not bundle its original time series.

`New partial year ... needs an explicit calendar_year_lengths` requires the
new year's declared 52/53-week length:

```python
updated = ga.load_forecasting_data(
    "my_data", backend="networkx", calendar_year_lengths={2026: 52},
)
```

Choose the actual length used by your data. Known years must keep their saved
encoding. A new partial year cannot silently redefine that calendar.

## Evaluation has NaNs, undefined percentages, or misleading ranks

NaN predictions with zero support are expected during warm-up or outside a
selected split. Leave them missing; `metrics()` excludes unsupported dates.
`No supported forecast dates` means the requested range contains none.
`Metrics require complete finite unit-week observations and predictions`
indicates missing/nonfinite values on dates marked as supported.

WMAPE and PBIAS are undefined when observed mortality sums to zero; they are
returned as `None`. Comparison tables require finite metrics, so choose a
meaningful supported period with a nonzero observed total rather than
replacing undefined percentages with zero.

Keep full precision when building comparisons:

```python
from graphari import benchmark
metrics = benchmark.evaluate_forecasts(decimals=None)
tables = benchmark.result_tables(metrics)
```

Rounding before ranking can turn close scores into ties. `result_tables`
expects a `context`, a recognized named `period`, and balanced model/task
coverage. Exported `collect_results()` rows do not directly provide that
schema; use the working adapter in [evaluation](evaluation.md). Do not label
full-history scores as test scores or compare native WMAPEs from different
spatial targets.

## The saved forecast archive cannot be found

The 240 forecast/observation CSVs are included in the source repository and
source distribution, separately from the base wheel. With a wheel
installation, point the [benchmark API](api/benchmark.md) at an archive copy:

```python
saved = benchmark.load_forecast(
    "GCN Conv", "State", "H", 12,
    data_dir="/path/to/Graph-ARI/forecasts",
)
```

Alternatively set `GRAPHARI_FORECASTS_DIR` to that directory. Run the
reproduction notebook from a full checkout or provide the override.
An incomplete configuration raises an error naming its missing files.
Archived `support` records availability only; exact overlap counts and
original checkpoints cannot be recovered from these CSVs.

[Previous: Reproducibility](reproducibility.md) · [Next: API reference](api/README.md)
