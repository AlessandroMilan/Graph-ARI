# Evaluate and compare forecasts

[Previous: Training](training.md) · [Documentation](README.md) · [Next: Reproducibility](reproducibility.md)

Graph-ARI separates a forecast from one origin, a historical consensus, and
metrics computed over that consensus. Start with a fitted or loaded
`Forecaster` from the [training guide](training.md).

## Choose the forecast you want to score

```python
future = model.forecast()                    # One origin; H future leads.
test_result = model.predict(region="test")   # Windows entirely inside the test region.
full_result = model.predict(region="full")   # Windows over the entire supplied history.

print(model.evaluate())                      # Isolated test consensus metrics.
print(test_result.metrics(decimals=None))    # Full precision.
```

`forecast()` returns a DataFrame. `predict()` returns a `ForecastResult` with:

| Attribute | Meaning |
| --- | --- |
| `predictions` | Consensus counts indexed by epidemiological week, with spatial units as columns |
| `observations` | Matching observed counts in the same unit order |
| `support` | Contributing-window count per week for newly computed predictions |
| `level` | `municipality`, `state`, or `national` output level |
| `node_states` | Municipality-to-state mapping used for aggregation |
| `metadata` | Model, region, horizon, or archive-source details |

Each valid historical window predicts several target weeks. `predict()`
averages predictions that cover the same week, so these are **consensus
errors**, not errors at one fixed lead. With stride 1, interior weeks can have
`horizon` contributing windows; coverage is smaller at the boundaries.
Unsupported dates remain NaN, with support zero. Do not replace those values
with zeros before evaluation.

Isolated train, validation, and test windows keep their full history and
targets inside the chosen split. With the default 26-week history, isolated
test predictions start at `2024/27`, even though the test data region begins
at `2024/01`. Full-history reconstruction can use earlier history across
split boundaries and has different coverage. Select the region and date
range before interpreting a score.

## Metrics, dates, and precision

```python
scores = full_result.metrics(
    start_week="2024/13", end_week="2025/53", decimals=None,
)
```

Date bounds are inclusive. Metrics use supported dates within those bounds
and every unit-week cell at the selected spatial level. They require finite
observations and predictions on supported dates. An empty supported range
raises `ValueError`.

For observed counts `y`, predictions `p`, and `N` supported unit-week cells:

```text
WMAPE = 100 × sum(abs(p - y)) / sum(y)
RMSE  = sqrt(sum((p - y)^2) / N)
PBIAS = 100 × sum(y - p) / sum(y)
MAE   = sum(abs(p - y)) / N
```

Positive PBIAS indicates underprediction; negative PBIAS indicates
overprediction. Opposing local residuals can cancel in PBIAS, so inspect it
alongside WMAPE and RMSE. If observed mortality sums to zero, WMAPE and PBIAS
are `None`; RMSE and MAE remain defined.

`metrics()`, `Forecaster.evaluate()`, and `Forecaster.export()` return metrics
rounded to two decimals by default. Set `decimals=None` to retain full
precision or use a nonnegative integer for another precision. Predictions,
observations, dates, and coverage counts are unchanged. **Keep full precision
before ranking or selecting winners**; rounding first can create artificial
ties. Formatting a printed table is separate from rounding the input values
used for comparisons.

## Aggregate to a common target

```python
national = test_result.aggregate("national")
print(national.metrics(decimals=None))

# For municipality-supervised results:
# state_result = municipal_result.aggregate("state")
```

Municipality results can be summed to states or the country; state results
can be summed to the country. Aggregation cannot recover finer spatial units.
It sums both predictions and observations and preserves unsupported dates.

Compare supervision levels at the **same evaluation target and dates**.
For example, aggregate municipal forecasts to states before comparing them
with state-supervised forecasts. Native municipal WMAPE and native state
WMAPE evaluate different unit-week residuals. Summing predictions before
calculating errors can cancel local errors, so national accuracy does not
establish accurate municipal allocation.

## Turn newly trained results into comparison tables

The [benchmark API](api/benchmark.md) accepts a tidy table with one row per
model, supervision level, context, horizon, period, and evaluation level.
`collect_results()` is useful for browsing exported runs, but its output is
**not directly compatible**: it contains a `region` and `include_weather`,
not the required named `period` and `context`, and its saved scores may
already be rounded. Relabeling a full-history score does not produce a
post-validation score. Recompute each requested date range from predictions.

This adapter works with fitted or reloaded models. It constructs the required
columns and retains metric precision:

```python
import pandas as pd
from graphari import benchmark

periods = {
    "historical": ("2003/27", "2025/53"),
    "pandemic": ("2020/01", "2022/52"),
    "post_validation": ("2024/13", "2025/53"),
    "closing_boundary": ("2024/13", "2025/42"),
}

def comparison_metrics(forecasters, periods):
    rows = []
    levels = ("municipality", "state", "national")
    for fitted in forecasters:
        config = fitted.config
        result = fitted.predict(region="full")
        for target in levels[levels.index(config.level):]:
            current = result.aggregate(target)
            for period, (start, end) in periods.items():
                rows.append({
                    "model": config.model,
                    "level": config.level,
                    "context": "H" if config.include_weather else "MOH",
                    "horizon": config.horizon,
                    "period": period,
                    **current.metrics(
                        start_week=start, end_week=end, decimals=None,
                    ),
                })
    return pd.DataFrame(rows)

metrics = comparison_metrics([model], periods)
tables = benchmark.result_tables(metrics)
print(tables["ranks"])
```

One model is sufficient to inspect the output structure. Supply multiple
models trained on matching inputs and configurations for meaningful model
comparisons. Every included task must contain the same set of models; every
period must contain the same task grid. Common-target supervision comparisons
also require matching context/horizon settings. Do not mix different seeds
as duplicate rows for one model/task; evaluate a seed separately or decide
on an explicit summary before constructing this schema.

The reporting helper recognizes `historical`, `pre_pandemic`, `pandemic`,
`post_pandemic`, `post_validation`, and `closing_boundary`. Custom date bounds
can use those names, but custom period names are not accepted by
`result_tables()`. Date ranges must contain supported observations and have
finite percentage metrics.

Ranks are calculated within each native supervision/context/horizon task,
then averaged with equal task weight. Ties receive the minimum rank and each
tied model receives a win. Winning model families and supervision levels
receive one win each per task; totals can exceed the task count if different
families tie. `result_tables()` compares supplied values before rounding its
numeric outputs to two decimals. Use `decimals=None` there too when the
returned tables will feed further numerical processing.

## Compare saved forecasts with new forecasts carefully

The repository archive contains historical consensus exports. Its municipal
predictions can be fractional; its state and national predictions are
integers. Current training returns continuous count estimates, without
recreating historical rounding conventions.

```python
saved = benchmark.load_forecast("GCN Conv", "State", "H", 12)
print(saved.metrics(start_week="2024/13", end_week="2025/53"))

archive_metrics = benchmark.evaluate_forecasts(decimals=None)
archive_tables = benchmark.result_tables(archive_metrics)
```

For an archived result, `support` is binary finite-prediction availability,
identified by `metadata["support_kind"] == "finite_prediction"`. Exact
overlap counts and per-origin lead predictions were not supplied, so archive
metrics omit overlap-count bounds. Newly trained results carry actual window
counts and can report `min_overlap` and `max_overlap`.

The archive's 93-week post-validation window starts at `2024/13`; its
82-week closing-boundary check ends at `2025/42`. These score saved
full-history consensus exports and differ from isolated test-loader scoring.
Scoring the same date range does not remove differences in training settings,
randomness, rounding, or contributing origins. Use the
[reproducibility chapter](reproducibility.md) for the archive's full periods,
tables, retrospective selection rules, and notebook.

See the [forecasting API](api/forecasting.md) for `ForecastResult`, inference,
and export signatures.

[Previous: Training](training.md) · [Next: Reproducibility](reproducibility.md)
