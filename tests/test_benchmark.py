"""Saved-forecast scoring must preserve labels, coverage, and original values."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import graphari as ga
from graphari import benchmark as gb


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "AllNodesH12"
    folder.mkdir()
    weeks = ["2024/12", "2024/13", "2024/14"]
    observed = pd.DataFrame([[1, 2], [3, 4], [5, 6]], index=pd.Index(weeks, name="Date"), columns=["01001", "02001"])
    observed.to_csv(folder / "mortality_cases.csv")
    for model in ga.available_models():
        prediction = observed.astype(float) + 0.5
        prediction.iloc[0] = np.nan
        prediction.loc[:, ["02001", "01001"]].to_csv(folder / f"predictions_{model}.csv")
    return tmp_path


def test_saved_forecast_aligns_reordered_columns_preserves_nan_and_fraction(archive):
    result = gb.load_forecast("GCN Conv", "Municipality", "h", 12, data_dir=archive)
    assert result.predictions.columns.tolist() == ["01001", "02001"]
    assert result.predictions.iloc[0].isna().all()
    assert result.support.tolist() == [0, 1, 1]
    assert result.metadata["support_kind"] == "finite_prediction"
    assert result.predictions.iloc[1].tolist() == [3.5, 4.5]
    assert result.metrics()["wmape"] == 11.11
    assert result.metrics(decimals=None)["wmape"] == pytest.approx(100 * 2 / 18)
    state = result.aggregate("state")
    assert state.predictions.columns.tolist() == ["Aguascalientes", "Baja California"]
    national = result.aggregate("national")
    assert national.predictions.iloc[0].isna().all()
    assert national.predictions.iloc[1, 0] == 8
    for evaluated in (result, state, national):
        assert evaluated.metadata["support_kind"] == "finite_prediction"
        assert not {"min_overlap", "max_overlap"} & evaluated.metrics().keys()


def test_true_training_support_still_reports_overlap_counts(archive):
    archived = gb.load_forecast("dense", "municipality", "H", 12, data_dir=archive)
    trained = type(archived)(
        archived.predictions, archived.observations,
        pd.Series([0, 2, 12], index=archived.support.index),
        archived.level, archived.node_states,
    )
    for evaluated in (trained, trained.aggregate("state"), trained.aggregate("national")):
        metrics = evaluated.metrics()
        assert metrics["min_overlap"] == 2 and metrics["max_overlap"] == 12
        assert metrics["n_weeks"] == 2


def test_inventory_and_explicit_incomplete_configuration(archive):
    inventory = gb.available_forecasts(archive)
    assert len(inventory) == 7 and set(inventory.model) == set(ga.available_models())
    assert all(Path(p).is_file() for p in inventory.predictions_path)
    (archive / "AllNodesH12/predictions_dense.csv").unlink()
    with pytest.raises(FileNotFoundError, match="predictions_dense"):
        gb.available_forecasts(archive)


@pytest.mark.parametrize("problem, pattern", [
    ("missing_unit", "unit columns"), ("duplicate_unit", "duplicate normalized"),
    ("duplicate_week", "Duplicate normalized"), ("partial_nan", "every unit"),
    ("infinity", "infinity"), ("negative", "nonnegative"),
    ("misaligned_week", "weeks do not match"), ("nonnumeric", "Nonnumeric"),
])
def test_invalid_forecasts_raise_instead_of_filling_or_dropping(archive, problem, pattern):
    path = archive / "AllNodesH12/predictions_dense.csv"
    frame = pd.read_csv(path, index_col=0)
    if problem == "missing_unit":
        frame = frame.iloc[:, :1]
    elif problem == "duplicate_unit":
        frame.columns = ["01001", "1001"]
    elif problem == "duplicate_week":
        frame.index = ["2024/12", "2024/13", "2024/13"]
    elif problem == "partial_nan":
        frame.iloc[1, 0] = np.nan
    elif problem == "infinity":
        frame.iloc[1, 0] = np.inf
    elif problem == "negative":
        frame.iloc[1, 0] = -1
    elif problem == "misaligned_week":
        frame.index = ["2024/12", "2024/13", "2024/15"]
    elif problem == "nonnumeric":
        frame = frame.astype(object)
        frame.iloc[1, 0] = "bad"
    frame.to_csv(path)
    with pytest.raises(ValueError, match=pattern):
        gb.load_forecast("dense", "municipality", "H", 12, data_dir=archive)


def test_evaluation_uses_common_targets_and_inclusive_ranges(archive):
    scores = gb.evaluate_forecasts(data_dir=archive, periods={"recent": ("2024/13", "2024/14")})
    assert len(scores) == 21
    assert set(scores.evaluation_level) == {"municipality", "state", "national"}
    assert scores.n_weeks.eq(2).all()
    assert not {"min_overlap", "max_overlap"} & set(scores.columns)
    assert scores.wmape.nunique() == 1
    assert scores.loc[scores.evaluation_level.eq("national"), "rmse"].eq(1).all()
    precise = gb.evaluate_forecasts(data_dir=archive, decimals=None,
                                     periods={"recent": ("2024/13", "2024/14")})
    pd.testing.assert_frame_equal(scores, precise.round(2), check_exact=True)
    native = gb.evaluate_forecasts(data_dir=archive, include_aggregates=False,
                                   periods={"recent": ("2024/13", "2024/14")})
    assert len(native) == 7 and native.evaluation_level.eq(native.level).all()
    with pytest.raises(ValueError, match="start_week"):
        gb.evaluate_forecasts(data_dir=archive, periods={"bad": ("2024/14", "2024/13")})
    with pytest.raises(ValueError, match="No supported"):
        gb.evaluate_forecasts(data_dir=archive, periods={"bad": (None, "2024/12")})


def test_observation_nan_is_not_filled(archive):
    path = archive / "AllNodesH12/mortality_cases.csv"
    frame = pd.read_csv(path, index_col=0).astype(float)
    frame.iloc[0, 0] = np.nan
    frame.to_csv(path)
    with pytest.raises(ValueError, match="Observed mortality must be finite"):
        gb.load_forecast("dense", "municipality", "H", 12, data_dir=archive)


def test_zero_prediction_is_supported(archive):
    path = archive / "AllNodesH12/predictions_dense.csv"
    frame = pd.read_csv(path, index_col=0)
    frame.iloc[1:] = 0
    frame.to_csv(path)
    result = gb.load_forecast("dense", "municipality", "H", 12, data_dir=archive)
    assert result.support.tolist() == [0, 1, 1]
    assert result.metrics()["wmape"] == 100


def test_saved_analysis_does_not_import_optional_training_dependencies(archive):
    code = '''
import sys, importlib.abc
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torch_geometric', 'cugraph', 'cudf', 'cupy'}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, BlockTraining())
from graphari import benchmark as gb
result = gb.load_forecast('dense', 'municipality', 'H', 12, data_dir=sys.argv[1])
assert result.metrics()['n_weeks'] == 2
assert 'torch' not in sys.modules and 'cugraph' not in sys.modules
'''
    subprocess.run([sys.executable, "-c", code, str(archive)], check=True, capture_output=True, text=True)
