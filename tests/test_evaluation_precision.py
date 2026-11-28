"""Evaluation rounding must preserve precise calculations and coverage metadata."""

import numpy as np
import pandas as pd
import pytest

from graphari import benchmark as gb
from graphari.forecasting._results import ForecastResult


@pytest.fixture
def result():
    index = pd.Index(["2024/12", "2024/13", "2024/14"], name="Date")
    observed = pd.DataFrame([[2., 5.], [3., 7.], [11., 13.]], index=index, columns=["A", "B"])
    predicted = pd.DataFrame([[np.nan, np.nan], [3.8765, 6.2345], [10.1234, 14.8765]],
                             index=index, columns=observed.columns)
    return ForecastResult(predicted, observed, pd.Series([0, 2, 1], index=index), "state", {})


@pytest.mark.parametrize("decimals", [None, 0, 1, 2, 3, np.int64(2)])
def test_metric_values_round_after_calculation_without_changing_inputs(result, decimals):
    before = result.predictions.copy(deep=True)
    error = result.predictions.iloc[1:].to_numpy() - result.observations.iloc[1:].to_numpy()
    total = result.observations.iloc[1:].to_numpy().sum()
    expected = {"wmape": 100 * np.abs(error).sum() / total,
                "rmse": np.sqrt(np.mean(error ** 2)),
                "pbias": -100 * error.sum() / total, "mae": np.abs(error).mean()}
    scores = result.metrics(decimals=decimals)
    for name, value in expected.items():
        assert scores[name] == (float(value) if decimals is None else float(np.round(value, decimals)))
        assert isinstance(scores[name], float)
    assert scores["start_week"] == "2024/13" and scores["end_week"] == "2024/14"
    assert {name: scores[name] for name in ("n_weeks", "n_units", "min_overlap", "max_overlap")} == {
        "n_weeks": 2, "n_units": 2, "min_overlap": 1, "max_overlap": 2}
    assert all(isinstance(scores[name], int) for name in ("n_weeks", "n_units", "min_overlap", "max_overlap"))
    assert result.metrics() == result.metrics(decimals=2)
    pd.testing.assert_frame_equal(result.predictions, before, check_exact=True)


def test_spatial_aggregation_precedes_evaluation_rounding():
    observed = pd.DataFrame([[10., 10.]], index=["2024/13"], columns=["A", "B"])
    result = ForecastResult(observed + .004, observed, pd.Series([1], index=observed.index), "state", {})
    assert result.metrics()["mae"] == 0.
    assert result.aggregate("national").metrics()["mae"] == .01
    assert result.predictions.iloc[0, 0] == 10.004


def test_zero_observed_totals_remain_undefined_after_rounding(result):
    result.observations.iloc[:] = 0
    scores = result.metrics()
    assert scores["wmape"] is None and scores["pbias"] is None
    assert np.isfinite(scores["rmse"]) and np.isfinite(scores["mae"])


@pytest.mark.parametrize("decimals", [-1, 1.5, "2", True, np.bool_(False)])
def test_invalid_precision_fails_before_loading_data(result, tmp_path, decimals):
    with pytest.raises(ValueError, match="decimals"):
        result.metrics(decimals=decimals)
    with pytest.raises(ValueError, match="decimals"):
        gb.evaluate_forecasts(data_dir=tmp_path / "missing", decimals=decimals)
    with pytest.raises(ValueError, match="decimals"):
        gb.result_tables(pd.DataFrame(), decimals=decimals)
