"""Tables derived from saved forecasts, without training dependencies.

Rank comparisons give each supervision/context/horizon task equal weight. Tied
models receive the minimum rank and each receives a win. A tied winning family
receives one win per task, so cross-family ties can make family totals exceed
the task count. Selection and ranking use supplied metric values before output
rounding. Supply evaluate_forecasts(decimals=None) to preserve full precision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecasting._results import _validate_decimals


_MODELS = ("graph_wavenet", "astgcn", "graph_sage", "gcn_conv", "tcn", "lstm", "dense")
_LEVELS = ("municipality", "state", "national")
_PERIODS = ("historical", "pre_pandemic", "pandemic", "post_pandemic",
            "post_validation", "closing_boundary")
_TASK = ["period", "level", "context", "horizon"]
_FAMILIES = {model: ("Graph DL" if model in _MODELS[:4] else "Traditional DL")
             for model in _MODELS}
_REQUIRED = {"model", "level", "context", "horizon", "period", "n_weeks", "n_units",
             "wmape", "rmse", "pbias", "mae"}


def _validated(metrics: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame")
    missing = sorted(_REQUIRED - set(metrics.columns))
    if missing:
        raise ValueError(f"Missing metric columns: {', '.join(missing)}")
    if metrics.empty:
        raise ValueError("At least one complete task is required")
    if not metrics.columns.is_unique:
        raise ValueError("Metric column names must be unique")
    frame = metrics.copy()
    if "evaluation_level" not in frame:
        frame["evaluation_level"] = frame["level"]
    for column, choices in (("model", _MODELS), ("level", _LEVELS),
                            ("evaluation_level", _LEVELS),
                            ("context", ("H", "MOH")), ("period", _PERIODS)):
        unexpected = set(frame[column]) - set(choices)
        if unexpected:
            raise ValueError(f"Unexpected {column} values: {unexpected}")
    if any(_LEVELS.index(target) < _LEVELS.index(level)
           for level, target in zip(frame["level"], frame["evaluation_level"])):
        raise ValueError("evaluation_level must be the native level or a coarser level")
    for column in ("horizon", "n_weeks", "n_units", "wmape", "rmse", "pbias", "mae"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numeric values")
        if column in ("horizon", "n_weeks", "n_units"):
            if (values <= 0).any() or (values != np.floor(values)).any():
                raise ValueError(f"{column} must contain positive integers")
            frame[column] = values.astype(int)
        elif column != "pbias" and (values < 0).any():
            raise ValueError(f"{column} must be nonnegative")
        else:
            frame[column] = values
    task_columns = _TASK + ["evaluation_level"]
    if frame.duplicated(task_columns + ["model"]).any():
        raise ValueError("Duplicate model results for the same period/level/context/horizon task")
    expected_models = set(frame["model"])
    for task, group in frame.groupby(task_columns, sort=False):
        if set(group["model"]) != expected_models:
            raise ValueError(f"Incomplete model comparison for task {task}")
        if group["n_weeks"].nunique() != 1 or group["n_units"].nunique() != 1:
            raise ValueError(f"Models must use identical observations for task {task}")
    coverage = ["level", "context", "horizon", "evaluation_level"]
    tasks = frame[coverage].drop_duplicates()
    expected_tasks = set(tasks.itertuples(index=False, name=None))
    for period, group in frame.groupby("period", sort=False):
        present = set(group[coverage].itertuples(index=False, name=None))
        if present != expected_tasks:
            raise ValueError(f"Incomplete task coverage for period {period}")
    native = frame[frame["evaluation_level"] == frame["level"]]
    if len(native[_TASK].drop_duplicates()) != len(frame[_TASK].drop_duplicates()):
        raise ValueError("Each supervision task must include its native evaluation level")
    return frame


def _matrix(frame: pd.DataFrame, period: str, value: str) -> pd.DataFrame:
    selected = frame[frame["period"] == period]
    if selected.empty:
        return pd.DataFrame()
    wide = selected.pivot(index=["level", "model"], columns=["context", "horizon"], values=value)
    index = [(level, model) for level in _LEVELS for model in _MODELS
             if (level, model) in wide.index]
    columns = [(context, horizon) for context in ("H", "MOH")
               for horizon in sorted(selected["horizon"].unique())
               if (context, horizon) in wide.columns]
    return wide.reindex(index=pd.MultiIndex.from_tuples(index, names=wide.index.names),
                        columns=pd.MultiIndex.from_tuples(columns, names=wide.columns.names))


def _best_models(group: pd.DataFrame, context: str) -> tuple[object, float]:
    selected = group[(group["context"] == context) & (group["horizon"] == 12)]
    if selected.empty:
        return None, float("nan")
    minimum = selected["wmape"].min()
    winners = set(selected.loc[selected["wmape"] == minimum, "model"])
    return ", ".join(model for model in _MODELS if model in winners), float(minimum)


def _supervision_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    for target, group in frame.groupby(["period", "evaluation_level"], sort=False):
        expected = set(group[["context", "horizon"]].itertuples(index=False, name=None))
        for level, supervision in group.groupby("level", sort=False):
            observed = set(supervision[["context", "horizon"]].itertuples(index=False, name=None))
            if observed != expected:
                raise ValueError(f"Supervision comparisons require matched context/horizon settings: {target}, {level}")
    comparison = frame.groupby(["period", "evaluation_level", "level"], sort=False).agg(
        mean_wmape=("wmape", "mean"), tasks=("wmape", "size")).reset_index()
    settings = ["period", "evaluation_level", "context", "horizon"]
    within_level = settings + ["level"]
    best = frame[frame["wmape"] == frame.groupby(within_level)["wmape"].transform("min")].copy()
    choices = best[best["wmape"] == best.groupby(settings)["wmape"].transform("min")].copy()
    unique_choices = choices.drop_duplicates(settings + ["level"])
    wins = unique_choices.groupby(["period", "evaluation_level", "level"]).size().rename("wins")
    counts = frame[settings].drop_duplicates().groupby(["period", "evaluation_level"]).size().rename("settings")
    available = pd.MultiIndex.from_frame(comparison[["period", "evaluation_level", "level"]])
    wins = wins.reindex(available, fill_value=0).reset_index().merge(
        counts.reset_index(), on=["period", "evaluation_level"], validate="many_to_one")
    columns = settings + ["level", "model", "wmape", "rmse", "pbias", "mae"]
    return {"supervision_comparisons": comparison, "supervision_best": best[columns].reset_index(drop=True),
            "supervision_choices": choices[columns].reset_index(drop=True), "supervision_wins": wins}


def result_tables(metrics: pd.DataFrame, *, decimals=2) -> dict[str, pd.DataFrame]:
    """Summarize native forecast evaluations into numeric comparison tables.

    ``metrics`` contains one row per model, supervision level, context, horizon,
    and period. Metric values use percentage units for WMAPE/PBIAS and count
    units for RMSE/MAE. Levels are ``municipality``, ``state``, ``national``;
    contexts are ``H`` and ``MOH``. Period names are ``historical``,
    ``pre_pandemic``, ``pandemic``, ``post_pandemic``, ``post_validation``, and
    ``closing_boundary``. Subsets are supported, but every supplied task and
    period must compare the same models and task coverage. If supplied,
    ``evaluation_level`` identifies native and coarser target evaluations.
    Native rows alone enter ranks, weather comparisons and appendix matrices;
    ``supervision_*`` tables compare supervision at identical target levels
    and require matched context/horizon settings across eligible supervision.

    ``ranks`` compares historical and recent ranks; ``weather_gain`` summarizes
    recent H/MOH pairs, where positive gain means H has lower WMAPE;
    ``win_counts`` counts native-task winners by model family. WMAPE/PBIAS
    matrices retain all level/model rows and context/horizon columns. The
    additional tidy tables ``task_ranks``, ``rank_summary``, ``weather_pairs``,
    ``weather_summary``, and ``family_wins`` support plotting and inspection.
    Missing periods produce empty tables or missing columns, never estimates.
    Comparisons precede output rounding. Returned numeric values default to two
    decimals; ``decimals=None`` retains full precision. Supply unrounded metrics
    (``evaluate_forecasts(decimals=None)``) to avoid introducing artificial ties.
    """
    _validate_decimals(decimals)
    all_evaluations = _validated(metrics)
    frame = all_evaluations[all_evaluations["evaluation_level"] == all_evaluations["level"]].copy()
    frame["wmape_rank"] = frame.groupby(_TASK)["wmape"].rank(method="min")
    frame["rmse_rank"] = frame.groupby(_TASK)["rmse"].rank(method="min")
    summary = frame.groupby(["period", "model"], sort=False).agg(
        mean_rank=("wmape_rank", "mean"), rmse_mean_rank=("rmse_rank", "mean"),
        wins=("wmape_rank", lambda ranks: int((ranks == 1).sum())),
        tasks=("wmape_rank", "size"), mean_wmape=("wmape", "mean")).reset_index()
    ranks = pd.DataFrame(index=pd.Index([m for m in _MODELS if m in set(frame["model"])], name="model"))
    for period, value, column in (
        ("historical", "mean_rank", "historical_wmape_rank"),
        ("historical", "wins", "historical_wins"),
        ("post_validation", "mean_rank", "post_validation_wmape_rank"),
        ("post_validation", "rmse_mean_rank", "post_validation_rmse_rank"),
    ):
        selected = summary[summary["period"] == period].set_index("model")
        if not selected.empty:
            ranks[column] = selected[value]

    keys = ["period", "level", "horizon", "model"]
    columns = keys + ["wmape", "rmse", "pbias", "mae"]
    pairs = frame[frame["context"] == "H"][columns].merge(
        frame[frame["context"] == "MOH"][columns], on=keys,
        suffixes=("_H", "_MOH"), validate="one_to_one")
    pairs["H_gain"] = pairs["wmape_MOH"] - pairs["wmape_H"]
    weather = pairs.groupby(["period", "level"], sort=False).agg(
        pairs=("H_gain", "size"), H_wins=("H_gain", lambda values: int((values > 0).sum())),
        MOH_wins=("H_gain", lambda values: int((values < 0).sum())),
        ties=("H_gain", lambda values: int((values == 0).sum())),
        mean_H_gain=("H_gain", "mean"), median_H_gain=("H_gain", "median")).reset_index()
    best_rows = []
    for (period, level), group in frame.groupby(["period", "level"], sort=False):
        best_h, value_h = _best_models(group, "H")
        best_moh, value_moh = _best_models(group, "MOH")
        best_rows.append({"period": period, "level": level,
                          "best_H12_model": best_h, "best_H12_wmape": value_h,
                          "best_MOH12_model": best_moh, "best_MOH12_wmape": value_moh})
    weather = weather.merge(pd.DataFrame(best_rows), on=["period", "level"],
                            how="left", validate="one_to_one")
    if not weather.empty:
        weather = weather.sort_values(
            ["period", "level"], key=lambda values: values.map(
                {name: index for index, name in enumerate(_PERIODS if values.name == "period" else _LEVELS)}
            ), kind="stable").reset_index(drop=True)

    family = frame[frame["wmape_rank"] == 1].copy()
    family["family"] = family["model"].map(_FAMILIES)
    family = family.drop_duplicates(_TASK + ["family"])
    counts = family.groupby(["period", "level", "family"]).size().rename("wins")
    present_periods = [p for p in _PERIODS if p in set(frame["period"])]
    present_levels = [level for level in _LEVELS if level in set(frame["level"])]
    present_families = [f for f in ("Graph DL", "Traditional DL")
                        if f in {_FAMILIES[m] for m in frame["model"]}]
    family_index = pd.MultiIndex.from_product(
        [present_periods, present_levels, present_families], names=["period", "level", "family"])
    family_wins = counts.reindex(family_index, fill_value=0).reset_index()
    win_counts = family_wins.pivot(index=["level", "family"], columns="period", values="wins")
    win_counts = win_counts.reindex(
        index=pd.MultiIndex.from_product([present_levels, present_families], names=["level", "family"]),
        columns=[period for period in present_periods if period != "closing_boundary"])
    boundary = summary[summary["period"].isin(["post_validation", "closing_boundary"])].pivot(
        index="model", columns="period", values="mean_rank")
    boundary = boundary.rename(columns={"post_validation": "post_validation_rank",
                                         "closing_boundary": "closing_boundary_rank"})
    boundary = boundary.reindex(columns=[c for c in ("post_validation_rank", "closing_boundary_rank")
                                         if c in boundary.columns])
    boundary.columns.name = None

    tables = {
        "ranks": ranks.reset_index(), "weather_gain": weather[weather["period"] == "post_validation"].reset_index(drop=True),
        "win_counts": win_counts, "boundary_ranks": boundary.reset_index(),
        "task_ranks": frame, "rank_summary": summary, "weather_pairs": pairs,
        "weather_summary": weather, "family_wins": family_wins,
    }
    for metric in ("wmape", "pbias"):
        for period in ("historical", "pandemic", "post_validation"):
            tables[f"{metric}_{period}"] = _matrix(frame, period, metric)
    tables.update(_supervision_tables(all_evaluations))
    return tables if decimals is None else {name: table.round(decimals) for name, table in tables.items()}
