# Saved forecast archive

[Documentation](../docs/README.md) · [Reproducibility guide](../docs/reproducibility.md) · [Notebook guide](../notebooks/README.md) · [API reference](../docs/api/README.md)

These are the 240 original CSV files supplied for the Graph-ARI comparisons.
There are 30 configurations:
three supervision levels, two feature contexts, and five forecast horizons. Each
configuration contains seven model forecasts and its corresponding observed
mortality table. The archive is about 953 MB before compression.

| Folder prefix | Supervision | Units |
| --- | --- | --- |
| `AllNodes` | Municipality | 2,478 CVEGEO identifiers |
| `State` | State | 32 state names |
| `National` | National | `National_Total` |

Append `H` for mortality plus weather or `MOH` for mortality without weather,
then `1`, `2`, `4`, `8`, or `12` for the forecast horizon in weeks. For example,
`StateH12` contains state-supervised, weather-inclusive, twelve-week forecasts.
All configurations retain the supplied 1,201 epidemiological weeks from
`2003/01` through `2025/53`.

Each directory contains:

- `mortality_cases.csv`: observed counts at that supervision level;
- `predictions_graph_wavenet.csv`, `predictions_astgcn.csv`,
  `predictions_graph_sage.csv`, `predictions_gcn_conv.csv`, `predictions_tcn.csv`,
  `predictions_lstm.csv`, and `predictions_dense.csv`: saved consensus forecasts.

The municipal observations match `graphari/data/mortality_cases.csv`. State and
national observations are sums of that municipal source. The reproducibility
notebook checks every observation file against these training inputs, lists the
actual paths used, and verifies all 210 model/configuration comparisons.

Forecasts average predictions from overlapping windows into target-date series.
The first 26 rows contain no supported forecast and must remain NaN. State and
national exports contain integer results; municipal exports retain fractional
overlap averages. These are the original values: the loader aligns unit labels
without changing or rounding predictions. State columns occur in different
orders in some files, so positional comparison is incorrect.

The CSV archive contains no original checkpoints or per-origin prediction
arrays. Exact historical overlap counts and individual-lead errors cannot be
recovered from it. The loader's `support` is a binary indicator of a finite
prediction date. New training runs use the current model implementation and
return continuous counts; their scores can differ from the archived runs.

Open [`notebooks/reproduce_results.ipynb`](../notebooks/reproduce_results.ipynb)
to generate figures and tables without training dependencies. From the
repository root:

```bash
python -m pip install -e '.[notebook]'
python scripts/validate_results.py --results-dir results/archived-results
```

Use a fresh results directory when comparing runs: existing unrelated files
are not removed. This workflow writes 25 table CSVs, seven figures in PDF and
600-dpi PNG, and `figure_exports.csv` with PNG verification results. The
[reproducibility guide](../docs/reproducibility.md) maps the outputs to tables
and figures and explains the six scoring windows.

The [seven training notebooks](../notebooks/README.md) show how to train new
models on the bundled inputs and export their results. Their State/H12
examples include Graph-ARI (Graph WaveNet), whose archive filename remains
`predictions_graph_wavenet.csv`. Reading the archive uses:

```python
from graphari import benchmark

result = benchmark.load_forecast("GCN Conv", "State", "H", 12)
print(result.metrics(start_week="2024/13", end_week="2025/53"))

# Compare using full precision; returned tables default to two decimals.
metrics = benchmark.evaluate_forecasts(decimals=None)
tables = benchmark.result_tables(metrics)
```

Evaluation metrics default to two decimal places. Pass `decimals=None` to
`metrics()` or `evaluate_forecasts()` for full precision. Supply unrounded
evaluations to `result_tables()` so rounding cannot introduce artificial ties;
its returned tables are rounded only after comparisons are computed.

This archive is included in the repository and source distribution. The base
wheel keeps training inputs but excludes these saved results. When using an
installed wheel, run the notebook from the source checkout or pass
`data_dir="/path/to/Graph-ARI/forecasts"` (or set `GRAPHARI_FORECASTS_DIR`).
No parent workspace, manuscript PDF, training repository, or GPU is required.
Interactive output paths are relative to the kernel's working directory. Set
`GRAPHARI_RESULTS_DIR` to an absolute path to choose where the notebook writes
tables and figures; the validator also accepts `--results-dir` and
`--forecasts-dir` explicitly.
