# Reproduce figures and tables

[Documentation](README.md) · [Previous: evaluation](evaluation.md) · [Next: troubleshooting](troubleshooting.md) · [API reference](api/README.md)

Use the saved forecast archive to reproduce the numerical comparisons without
training models. Use the [seven training notebooks](../notebooks/README.md) to
create new predictions from the bundled inputs. These are separate workflows:
the archive contains fixed historical results, while new runs can produce
different predictions.

## Run the saved-result workflow

Work from a full Graph-ARI source checkout. The archive contains approximately
953 MB of CSVs and is included in the source distribution. It is excluded from
the base wheel; installing the wheel alone does not supply these forecasts.

From the repository root, install the checkout and notebook dependencies:

```bash
python -m pip install -e '.[notebook]'
python scripts/validate_results.py
```

The script executes every cell of
[reproduce_results.ipynb](../notebooks/reproduce_results.ipynb) in a fresh kernel
using the current Python interpreter. It writes the executed notebook and a
summary CSV to `build/validation/`, and tables and figures to
`build/reproduced-results/`. PyTorch, CUDA, the manuscript PDF, and the original
training repository are not required.

For an independent output directory, use:

```bash
python scripts/validate_results.py \
  --output build/validation/results-check.ipynb \
  --results-dir results/results-check
```

Choose a fresh results directory when comparing executions. The notebook
overwrites the outputs it creates but does not remove files left by earlier
versions. The validator accepts `--forecasts-dir /path/to/forecasts` for an
archive stored elsewhere.

For interactive use, open the notebook in a Jupyter interface installed in the
same environment. The `notebook` extra supplies kernel, plotting, and execution
dependencies; install JupyterLab separately if you need that interface. Relative
paths resolve against the kernel's working directory. The interactive default
`results/reproducibility` may therefore appear beneath `notebooks/`. Set
`GRAPHARI_RESULTS_DIR` to an absolute directory before starting the kernel to
control that location. `GRAPHARI_FORECASTS_DIR` selects an alternative archive.

## What the notebook verifies

The [archive guide](../forecasts/README.md) describes the 30 configuration
folders. They cover seven models, three supervision levels, H/MOH contexts,
and horizons of 1, 2, 4, 8, and 12 weeks: 210 model/configuration forecasts
plus 30 observation tables.

The notebook lists their actual source paths, checks every observation table
against bundled municipal mortality and its state/national sums, and verifies
the 1,201-week calendar. It also lists the training inputs: mortality,
temperature, precipitation, humidity, wind, municipality/static attributes,
and graph distances. No data is fetched from a parent workspace directory.

Evaluation produces 2,520 metric rows: six scoring windows for 210 native
forecasts and their supported coarser targets. Select
`evaluation_level == level` for the 1,260 native rows. Supervision identifies
where the training loss is applied; evaluation level identifies the units
where errors are measured.

| Scoring window | Inclusive weeks | Supported weeks |
| --- | --- | ---: |
| Historical | `2003/27–2025/53` | 1,175 |
| Pre-pandemic | `2003/27–2019/52` | 861 |
| Pandemic | `2020/01–2022/52` | 157 |
| Post-pandemic | `2023/01–2025/53` | 157 |
| Post-validation | `2024/13–2025/53` | 93 |
| Closing boundary | `2024/13–2025/42` | 82 |

Training ends at `2022/52` and validation at `2023/52`. Historical scores
include training observations. These scoring windows apply to archived
consensus forecasts; they differ from constructing isolated test-window loaders
for new training, where every history and target stays inside the test split.

## Generated tables

A fresh run writes **25 CSV files under `tables/`**. Ten correspond directly to
the manuscript's result tables:

| Table | CSV |
| --- | --- |
| 2 | `ranks.csv` |
| 3 | `weather_gain.csv` |
| A3 | `win_counts.csv` |
| A4 | `wmape_historical.csv` |
| A5 | `wmape_post_validation.csv` |
| A6 | `wmape_pandemic.csv` |
| A7 | `boundary_ranks.csv` |
| A8 | `pbias_historical.csv` |
| A9 | `pbias_pandemic.csv` |
| A10 | `pbias_post_validation.csv` |

The remaining 15 files expose the inputs and intermediate comparisons:

- `forecast_inventory.csv`, `observation_checks.csv`, and `training_inputs.csv`;
- `all_metrics.csv` and `native_metrics.csv`;
- `task_ranks.csv`, `rank_summary.csv`, and `family_wins.csv`;
- `weather_pairs.csv` and `weather_summary.csv`;
- `supervision_comparisons.csv`, `supervision_best.csv`,
  `supervision_choices.csv`, and `supervision_wins.csv`;
- `state_supervision_gain.csv`.

WMAPE and PBIAS matrices retain two column-header rows for context and horizon.
Load them with `pd.read_csv(path, header=[0, 1], index_col=[0, 1])`.
Architecture, notation, and hyperparameter Tables 1/A1/A2 cannot be derived
from forecast CSVs and are outside this notebook's scope.

## Generated figures

Each of these **seven figures** is exported under `figures/` as both PDF and
600-dpi PNG:

| Figure | Filename stem | Content |
| --- | --- | --- |
| 2 | `figure_2_timeline` | Mortality, temporal partitions, and scoring windows |
| 3 | `figure_3_model_ranks` | Historical and post-validation mean model ranks |
| 4 | `figure_4_state_supervision` | Best municipal-to-state and state-supervised forecasts |
| 5 | `figure_5_supervision_wins` | Winning supervision families at common targets |
| A2 | `figure_A2_historical` | Historical national trajectories, logarithmic scale |
| A3 | `figure_A3_pandemic` | Pandemic national trajectories |
| A4 | `figure_A4_post_validation` | Post-validation national trajectories |

`figure_exports.csv` in the output root records PNG format, pixel dimensions,
resolution metadata, and verification status. The conceptual architecture
Figures 1/A1 are outside the forecast-derived scope. Archive files are loaded
sequentially; only national trajectories are cached for the final panels.

## Interpret the comparisons

Predictions are target-date consensus averages of overlapping forecasts.
The first 26 archived rows are unsupported and remain NaN. Archived `support`
is a binary finite-date indicator; exact historical overlap counts and
individual-lead errors cannot be recovered. New training results retain actual
overlap counts in their support series.

The loader preserves supplied values, including integer state/national exports
and fractional municipal exports, and aligns columns by labels. It does not
round or refill predictions. Current training returns continuous counts, so
retraining is not a guarantee of identical archived scores. The archive contains
neither original checkpoints nor per-origin prediction arrays.

Evaluation metrics default to two decimal places. Ranking and selection must
use full precision: the notebook calls `evaluate_forecasts(decimals=None)`
and compares models before rounding the reported tables. Positive PBIAS means
underprediction. WMAPE/PBIAS use percentages; RMSE/MAE use deaths per unit-week
at the evaluation level. Percentage metrics are undefined for zero observed
totals. See [evaluation](evaluation.md) for metric definitions.

Mean ranks give each supervision/context/horizon task equal weight. Ties use
minimum ranks and credit every winning model; winning-family ties can make
family totals exceed the number of settings. Common-target figures compare
supervision families only after aggregating to the same evaluation units.

Figures A2/A3 shortlist three architectures per supervision level using
historical mean native ranks. Figure A4 uses post-validation ranks. Each
shortlisted architecture then uses whichever of H12/MOH12 has lower native
WMAPE in the displayed period. These are retrospective selections using the
outcomes being displayed, not prospective model-selection results. The curves
are national sums, while the legend's WMAPE is measured at the native level.

## Check new training separately

The [notebook index](../notebooks/README.md) links all seven State/H12 examples.
Install training dependencies and check execution with:

```bash
python -m pip install -e '.[training,notebook]'
python scripts/validate_training.py --all --device cpu
```

Use `--device cuda` with a working CUDA-enabled PyTorch installation. The script
runs Dense, LSTM, GCN Conv, GraphSAGE, ASTGCN, Graph-ARI (Graph WaveNet), then
TCN, using one epoch and two training/validation batches per model. It validates
inference, checkpoint reloads, and exports, and writes separate executed copies
and `summary.csv` under `build/validation/`. These checks establish execution,
not trained forecast quality. Source notebooks keep the full presets: up to
250 epochs with early stopping and every batch.

For another configuration, use the runner's `--level`, `--context`, and
`--horizon` options and provide an explicit `--output-dir`; source filenames
still identify their original State/H12 example. To inspect the graph workflow
independently, run `python scripts/validate_notebook.py --backend networkx` or
require GPU graph operations with `--backend cugraph`.

[Documentation](README.md) · [Previous: evaluation](evaluation.md) · [Next: troubleshooting](troubleshooting.md) · [API reference](api/README.md)
