"""Calendar-aligned forecasts, aggregation, and evaluation metrics."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from graphari._data import normalize_epiweek


def _validate_decimals(decimals):
    if decimals is not None and (
        isinstance(decimals, (bool, np.bool_))
        or not isinstance(decimals, (int, np.integer))
        or decimals < 0
    ):
        raise ValueError("decimals must be a nonnegative integer or None.")


@dataclass
class ForecastResult:
    """Consensus predictions, observations, and overlap support by calendar week.

    Warm-up dates are NaN, not fabricated zeros. Support counts expose partially
    supported closing dates. Metrics describe consensus, not fixed-lead error.
    """

    predictions: pd.DataFrame
    observations: pd.DataFrame
    support: pd.Series
    level: str
    node_states: dict
    metadata: dict = field(default_factory=dict)

    def aggregate(self, level):
        ranks = {"municipality": 0, "state": 1, "national": 2}
        if level not in ranks or ranks[level] < ranks[self.level]:
            raise ValueError("Forecasts can only be aggregated to the same or a coarser level.")
        if level == self.level:
            return self
        if level == "national":
            pred = self.predictions.sum(axis=1, min_count=1).to_frame("National_Total")
            obs = self.observations.sum(axis=1, min_count=1).to_frame("National_Total")
        else:
            groups = {}
            for node in self.predictions.columns:
                groups.setdefault(self.node_states[node], []).append(node)
            pred = pd.DataFrame({s: self.predictions[nodes].sum(axis=1, min_count=1) for s, nodes in groups.items()})
            obs = pd.DataFrame({s: self.observations[nodes].sum(axis=1, min_count=1) for s, nodes in groups.items()})
        return ForecastResult(pred, obs, self.support.copy(), level, self.node_states,
                              dict(self.metadata, aggregation="post_hoc_sum", evaluation_level=level))

    def metrics(self, *, start_week=None, end_week=None, decimals=2):
        """Compute WMAPE (%), RMSE, PBIAS (%), and MAE over supported dates.

        Positive PBIAS means underprediction. Dates with no forecast support are
        excluded. Use start_week/end_week to evaluate any inclusive date range.
        Overlap bounds are included when support contains actual window counts;
        archived binary availability does not provide those counts.
        Metrics are rounded to two decimal places by default. Use
        ``decimals=None`` for full precision, including downstream rankings.
        Dates and integer coverage counts are unchanged.
        """
        _validate_decimals(decimals)
        start = normalize_epiweek(start_week) if start_week is not None else None
        end = normalize_epiweek(end_week) if end_week is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError("start_week must not follow end_week.")
        index = self.predictions.index
        selected = np.ones(len(index), dtype=bool)
        if start:
            selected &= index >= start
        if end:
            selected &= index <= end
        supported = selected & (self.support.to_numpy() > 0)
        if not supported.any():
            raise ValueError("No supported forecast dates in the selected range.")
        pred = self.predictions.loc[supported].to_numpy(dtype=float)
        obs = self.observations.loc[supported].to_numpy(dtype=float)
        if not np.isfinite(pred).all() or not np.isfinite(obs).all():
            raise ValueError("Metrics require complete finite unit-week observations and predictions.")
        error = pred - obs
        denominator = float(obs.sum())
        metrics = {"evaluation_level": self.level,
                "start_week": str(index[supported][0]), "end_week": str(index[supported][-1]),
                "n_weeks": int(supported.sum()), "n_units": int(pred.shape[1]),
                "wmape": float(100 * np.abs(error).sum() / denominator) if denominator else None,
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "pbias": float(-100 * error.sum() / denominator) if denominator else None,
                "mae": float(np.abs(error).mean())}
        if self.metadata.get("support_kind") != "finite_prediction":
            metrics["min_overlap"] = int(self.support.loc[supported].min())
            metrics["max_overlap"] = int(self.support.loc[supported].max())
        if decimals is not None:
            for name in ("wmape", "rmse", "pbias", "mae"):
                if metrics[name] is not None:
                    metrics[name] = float(np.round(metrics[name], decimals))
        return metrics
