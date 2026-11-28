# Saved-result benchmark API

Use `from graphari import benchmark`. All four functions run with base
NumPy/pandas dependencies; no PyTorch, cuGraph, or GPU is required. See the
[reproducibility chapter](../reproducibility.md) for table/figure mappings.

## Archive discovery

Forecasts are separate from bundled training inputs and the base wheel. Functions
use explicit data_dir first, then GRAPHARI_FORECASTS_DIR, then the source package's
sibling forecasts directory, current-directory forecasts, or parent-directory
forecasts. No parent Data directory or manuscript PDF is required. Missing archive
raises FileNotFoundError with setup guidance. Custom archives can contain fewer
configuration folders, but each must be complete.

## available_forecasts

```python
benchmark.available_forecasts(data_dir=None) -> pandas.DataFrame
```

Lists model, level, context, horizon, configuration, predictions_path, and
observations_path, with actual file paths. The supplied archive has 210 rows.
Folders use AllNodes/State/National + H/MOH + 1/2/4/8/12. Each folder requires
seven model forecasts and mortality_cases.csv. Missing expected files raise
FileNotFoundError; unexpected CSVs raise ValueError.

## load_forecast

```python
benchmark.load_forecast(model, level, context, horizon, *, data_dir=None) -> ForecastResult
```

Selectors follow LoadDefaults, including display names. Aligns predictions to
observation labels and returns predictions, observations, binary support, level,
node_states, metadata. Preserves original values/rounding and warm-up NaNs.
Metadata includes source paths, model/context/horizon, and support_kind set to
finite_prediction. Exact overlap counts and per-origin errors are unavailable.

Requires chronological unique matching dates, unique normalized unit identifiers,
matching unit sets, numeric nonnegative finite observations, and predictions
without infinities/negative values. Every forecast row must either cover all units
or be wholly unsupported. These errors raise ValueError; missing files raise
FileNotFoundError. Reordered columns are accepted and aligned explicitly.

```python
from graphari import benchmark
result = benchmark.load_forecast("GCN Conv", "State", "H", 12)
print(result.metrics(start_week="2024/13", end_week="2025/53"))
```

## evaluate_forecasts

```python
benchmark.evaluate_forecasts(*, data_dir=None, include_aggregates=True,
                             periods=None, decimals=2) -> pandas.DataFrame
```

Loads one configuration at a time. By default scores native and every coarser
spatial target over six inclusive periods. include_aggregates=False limits scoring
to native supervision. periods may be a nonempty mapping from names to
(start_week, end_week), with either endpoint None. Arbitrary names work for tidy
evaluation, but result_tables only accepts the six named periods below.

| Period | Start | End |
| --- | --- | --- |
| historical | 2003/27 | 2025/53 |
| pre_pandemic | 2003/27 | 2019/52 |
| pandemic | 2020/01 | 2022/52 |
| post_pandemic | 2023/01 | 2025/53 |
| post_validation | 2024/13 | 2025/53 |
| closing_boundary | 2024/13 | 2025/42 |

Returns model, level, context, horizon, period plus metric fields:
evaluation_level, start_week, end_week, n_weeks, n_units, wmape, rmse, pbias, mae.
level is training supervision; evaluation_level identifies scoring units.
The full archive yields 2,520 rows, including 1,260 native rows. Unsupported
periods for a forecast are skipped; no supported output raises ValueError.
Invalid precision, period bounds, or include_aggregates also raises ValueError.

## result_tables

```python
benchmark.result_tables(metrics, *, decimals=2) -> dict[str, pandas.DataFrame]
```

Pass full-precision input for comparisons:

```python
metrics = benchmark.evaluate_forecasts(decimals=None)
tables = benchmark.result_tables(metrics)
print(tables["ranks"])
```

Required columns: model, level, context, horizon, period, n_weeks, n_units,
wmape, rmse, pbias, mae. Optional evaluation_level defaults to level. Each
supervision task must include its native evaluation. Accepted model/level/context
values are canonical; named periods must come from the six above.

Subsets are supported if every task compares the same model set and every period
has the same task grid. Within a task all models must share n_weeks and n_units.
Common-target supervision comparisons require matching context/horizon settings
across eligible supervision. Duplicate rows, missing columns, unknown values,
nonfinite scores, negative error magnitudes, or inconsistent coverage raise
ValueError. Non-DataFrame inputs raise TypeError. Undefined percentage scores
must be resolved before reporting; they are not accepted as finite comparisons.

Returns 19 tables: ranks, weather_gain, win_counts, boundary_ranks, task_ranks,
rank_summary, weather_pairs, weather_summary, family_wins; six wmape/pbias
matrices for historical, pandemic, post_validation; and supervision_comparisons,
supervision_best, supervision_choices, supervision_wins.

Ranks use native supervision, equal task weight, and minimum rank for ties.
All tied winners are credited. Supervision comparisons aggregate to common units
before selecting best architectures within each supervision. Family ties can
exceed the setting count. Weather gain is positive when H has lower WMAPE.
Missing periods produce empty outputs or omitted columns, never estimated values.

Comparisons precede output rounding. decimals defaults to 2; None keeps full
precision. Supplying already rounded inputs can create artificial ties; this
helper cannot recover lost precision. See the [new-results adapter](../evaluation.md#turn-newly-trained-results-into-comparison-tables)
for scoring newly trained models with this schema.

[← Forecasting](forecasting.md) · [API contents](README.md) · [Guide contents](../README.md)
