"""Load saved forecasts and compare models using NumPy and Pandas only.

The forecast archive lives in the source repository's ``forecasts`` directory.
It is separate from the training data bundled with the base installation.
"""

import csv
from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ._data import DATA_DIR, _normalize_index, normalize_cvegeo, normalize_epiweek
from ._graph import _load_nodes
from .forecasting.config import LEVELS, MODELS, LoadDefaults
from .forecasting._results import ForecastResult, _validate_decimals


__all__ = ["available_forecasts", "load_forecast", "evaluate_forecasts", "result_tables"]

_PREFIX = {"municipality": "AllNodes", "state": "State", "national": "National"}
_FOLDERS = re.compile(r"^(AllNodes|State|National)(MOH|H)(1|2|4|8|12)$")
_PERIODS = {
    "historical": ("2003/27", "2025/53"),
    "pre_pandemic": ("2003/27", "2019/52"),
    "pandemic": ("2020/01", "2022/52"),
    "post_pandemic": ("2023/01", "2025/53"),
    "post_validation": ("2024/13", "2025/53"),
    "closing_boundary": ("2024/13", "2025/42"),
}


def _archive_dir(data_dir):
    if data_dir is not None:
        directory = Path(data_dir).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Forecast archive directory does not exist: {directory}")
        return directory
    configured = os.environ.get("GRAPHARI_FORECASTS_DIR")
    if configured:
        return _archive_dir(configured)
    candidates = [Path(__file__).resolve().parent.parent / "forecasts",
                  Path.cwd() / "forecasts", Path.cwd().parent / "forecasts"]
    for directory in candidates:
        if directory.is_dir():
            return directory.resolve()
    raise FileNotFoundError(
        "Saved forecasts are supplied with the Graph-ARI source repository, separately "
        "from the base installation. Pass data_dir='/path/to/Graph-ARI/forecasts' "
        "or set GRAPHARI_FORECASTS_DIR to that directory.")


def available_forecasts(data_dir=None):
    """List available model/configuration CSV pairs and their actual file paths.

    Each configuration folder must contain all seven model forecasts and one
    observed mortality table. Incomplete configurations raise informative errors.
    A custom archive may contain a subset of the 30 configuration folders.
    """
    root = _archive_dir(data_dir)
    rows = []
    for folder in sorted(root.iterdir()):
        match = _FOLDERS.fullmatch(folder.name)
        if not folder.is_dir() or match is None:
            continue
        prefix, context, horizon = match.groups()
        level = next(level for level, value in _PREFIX.items() if value == prefix)
        expected = {"mortality_cases.csv", *(f"predictions_{m}.csv" for m in MODELS)}
        actual = {p.name for p in folder.glob("*.csv")}
        missing, extra = expected - actual, actual - expected
        if missing:
            raise FileNotFoundError(f"Incomplete forecast configuration {folder}: missing {sorted(missing)}.")
        if extra:
            raise ValueError(f"Unexpected CSV files in forecast configuration {folder}: {sorted(extra)}.")
        for model in MODELS:
            rows.append({"model": model, "level": level, "context": context, "horizon": int(horizon),
                         "configuration": folder.name,
                         "predictions_path": folder / f"predictions_{model}.csv",
                         "observations_path": folder / "mortality_cases.csv"})
    if not rows:
        raise FileNotFoundError(f"No forecast configuration folders found in {root}.")
    return pd.DataFrame(rows)


def _read_table(path, level, *, observed=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Forecast data file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    columns = [normalize_cvegeo(c) if level == "municipality" else c.strip() for c in header[1:]]
    if not columns or any(not c for c in columns) or len(columns) != len(set(columns)):
        raise ValueError(f"Empty or duplicate normalized unit columns in {path}.")
    frame = _normalize_index(pd.read_csv(path, index_col=0))
    frame.columns = columns
    if frame.empty or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Forecast weeks must be nonempty, unique, and chronological in {path}.")
    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nonnumeric forecast data in {path}.") from exc
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"Forecast and mortality counts must be nonnegative and cannot contain infinity: {path}.")
    if observed and not np.isfinite(values).all():
        raise ValueError(f"Observed mortality must be finite for every unit and week: {path}.")
    frame.index.name = "Date"
    return frame


@lru_cache(maxsize=1)
def _node_states():
    nodes, _ = _load_nodes(DATA_DIR / "edges.csv")
    return {node: attrs["state"] for node, attrs in nodes}


def _make_result(predictions, observations, model, level, context, horizon, source, observed_source):
    if not predictions.index.equals(observations.index):
        raise ValueError(f"Forecast/observed epidemiological weeks do not match: {source}.")
    expected, actual = set(observations.columns), set(predictions.columns)
    if actual != expected:
        raise ValueError(f"Forecast/observed unit columns do not match in {source}: "
                         f"missing={sorted(expected-actual)[:8]}, unexpected={sorted(actual-expected)[:8]}.")
    predictions = predictions.loc[:, observations.columns]
    missing = predictions.isna()
    if (missing.any(axis=1) & ~missing.all(axis=1)).any():
        raise ValueError(f"A forecast week must contain every unit or be entirely unsupported: {source}.")
    supported = ~missing.all(axis=1)
    if not supported.any():
        raise ValueError(f"No supported forecast weeks in {source}.")
    if level == "municipality":
        unknown = set(observations.columns) - _node_states().keys()
        if unknown:
            raise ValueError(f"Unknown municipality identifiers in {source}: {sorted(unknown)[:8]}.")
        states = {node: _node_states()[node] for node in observations.columns}
    else:
        states = {}
    # Saved CSVs contain consensus predictions, not the contributing origins.
    # Coverage is a binary availability indicator; exact overlap counts are unknown.
    support = supported.astype("int64").rename("available_forecast")
    metadata = {"model": model, "context": context, "horizon": horizon,
                "predictions_path": str(source), "observations_path": str(observed_source),
                "support_kind": "finite_prediction", "region": "historical"}
    return ForecastResult(predictions, observations, support, level, states, metadata)


def load_forecast(model, level, context, horizon, *, data_dir=None):
    """Load one archived model forecast with aligned observations.

    Units are matched by labels and reordered explicitly. Unsupported dates stay
    NaN. ``support`` is binary finite-date coverage: the archive does not store
    per-origin predictions or exact overlap counts. Values and historical
    rounding are preserved as supplied. No Torch or GPU dependencies are needed.
    """
    settings = LoadDefaults(model, level, context, horizon)
    model, level = settings["model"], settings["level"]
    context = "H" if settings["include_weather"] else "MOH"
    folder = _archive_dir(data_dir) / f"{_PREFIX[level]}{context}{horizon}"
    observed_source = folder / "mortality_cases.csv"
    source = folder / f"predictions_{model}.csv"
    observations = _read_table(observed_source, level, observed=True)
    predictions = _read_table(source, level)
    return _make_result(predictions, observations, model, level, context, horizon, source, observed_source)


def evaluate_forecasts(*, data_dir=None, include_aggregates=True, periods=None, decimals=2):
    """Compute tidy metrics for archived forecasts, loading one configuration at a time.

    Defaults cover historical, pre-pandemic, pandemic, post-pandemic, 93-week
    post-validation, and 82-week closing-boundary windows. Pass a mapping from
    period names to inclusive ``(start_week, end_week)`` pairs for custom dates.
    Weather normalization and model fitting are not part of saved-result scoring.

    ``level`` is the training supervision; ``evaluation_level`` is the target of
    the metric. By default, native and every coarser target are included. Select
    ``evaluation_level == level`` for native comparisons. Each unit-week cell
    contributes to the metric; mean model ranks must weight configurations equally.
    Metrics default to two decimal places. Set ``decimals=None`` when passing
    evaluations to :func:`result_tables` so close scores retain their ordering.
    """
    _validate_decimals(decimals)
    if not isinstance(include_aggregates, bool):
        raise ValueError("include_aggregates must be True or False.")
    selected_periods = _PERIODS if periods is None else periods
    if not selected_periods:
        raise ValueError("Provide at least one evaluation period.")
    normalized = {}
    for name, bounds in selected_periods.items():
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f"Period {name!r} needs an inclusive (start_week, end_week) pair.")
        start, end = (normalize_epiweek(w) if w is not None else None for w in bounds)
        if start is not None and end is not None and start > end:
            raise ValueError(f"Period {name!r}: start_week must not follow end_week.")
        normalized[name] = start, end
    inventory = available_forecasts(data_dir)
    rows = []
    for (level, context, horizon), group in inventory.groupby(["level", "context", "horizon"], sort=False):
        observed_source = group.iloc[0].observations_path
        observations = _read_table(observed_source, level, observed=True)
        for item in group.itertuples(index=False):
            result = _make_result(_read_table(item.predictions_path, level), observations,
                                  item.model, level, context, horizon, item.predictions_path, observed_source)
            targets = LEVELS[LEVELS.index(level):] if include_aggregates else (level,)
            for target in targets:
                current = result.aggregate(target)
                for period, (start, end) in normalized.items():
                    try:
                        metrics = current.metrics(start_week=start, end_week=end, decimals=decimals)
                    except ValueError as exc:
                        if str(exc).startswith("No supported forecast dates"):
                            continue
                        raise
                    rows.append({"model": item.model, "level": level, "context": context,
                                 "horizon": horizon, "period": period, **metrics})
    if not rows:
        raise ValueError("No supported forecast dates in the requested evaluation periods.")
    return pd.DataFrame(rows)


def result_tables(metrics, *, decimals=2):
    """Summarize tidy forecast metrics into comparison and sensitivity tables.

    Tables recognize the named periods ``historical``, ``pre_pandemic``,
    ``pandemic``, ``post_pandemic``, ``post_validation``, and
    ``closing_boundary``. To summarize custom date bounds, pass those bounds to
    :func:`evaluate_forecasts` under these period names. Evaluations with other
    period names remain available as tidy metrics but are not accepted here.
    Comparisons use the supplied precision before returned tables are rounded
    to two decimals. Pass ``evaluate_forecasts(decimals=None)`` as input to
    preserve exact rankings; ``decimals=None`` also keeps table outputs precise.
    """
    from ._reporting import result_tables as generate
    return generate(metrics, decimals=decimals)
