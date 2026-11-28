import numpy as np
import pandas as pd
import pytest

from graphari._reporting import result_tables


def row(model="dense", level="state", context="H", horizon=12,
        period="post_validation", wmape=10.0, **updates):
    values = dict(model=model, level=level, context=context, horizon=horizon,
                  period=period, n_weeks=93, n_units=32, wmape=wmape,
                  rmse=wmape * 2, pbias=-wmape / 2, mae=wmape / 3)
    values.update(updates)
    return values


def test_task_ranks_have_equal_weight_and_use_unrounded_values():
    data = pd.DataFrame([
        row("gcn_conv", horizon=1, wmape=1.004, n_units=1000),
        row("dense", horizon=1, wmape=1.003, n_units=1000),
        row("gcn_conv", horizon=12, wmape=1, n_units=1),
        row("dense", horizon=12, wmape=100, n_units=1),
    ])
    original = data.copy(deep=True)
    tables = result_tables(data)
    ranked = tables["task_ranks"].set_index(["horizon", "model"])
    assert round(1.004, 2) == round(1.003, 2)
    assert ranked.loc[(1, "dense"), "wmape_rank"] == 1
    assert ranked.loc[(1, "gcn_conv"), "wmape_rank"] == 2
    assert ranked.loc[1, "wmape"].eq(1).all()
    summary = tables["rank_summary"].set_index("model")
    assert summary["mean_rank"].to_dict() == {"gcn_conv": 1.5, "dense": 1.5}
    assert summary["wins"].to_dict() == {"gcn_conv": 1, "dense": 1}
    assert summary["tasks"].to_dict() == {"gcn_conv": 2, "dense": 2}
    pd.testing.assert_frame_equal(data, original)


def test_ties_receive_minimum_rank_and_one_win_per_winning_family():
    rows = [row("astgcn", wmape=1), row("gcn_conv", wmape=1), row("dense", wmape=2),
            row("astgcn", horizon=1, wmape=1), row("gcn_conv", horizon=1, wmape=2),
            row("dense", horizon=1, wmape=1)]
    tables = result_tables(pd.DataFrame(rows))
    ranked = tables["task_ranks"].set_index(["horizon", "model"])
    assert ranked.loc[(12, "dense"), "wmape_rank"] == 3
    family = tables["family_wins"].set_index("family")["wins"]
    assert family.to_dict() == {"Graph DL": 2, "Traditional DL": 1}
    assert tables["rank_summary"].set_index("model").loc["astgcn", "wins"] == 2


def test_weather_gain_matches_identical_models_and_horizons():
    rows = []
    # Positive H gain means lower weather-inclusive WMAPE.
    for model, horizon, base, gain in [("dense", 1, 5, 2), ("gcn_conv", 1, 8, -4),
                                      ("dense", 12, 4, 0), ("gcn_conv", 12, 4, 6)]:
        rows.extend([row(model, horizon=horizon, context="H", wmape=base),
                     row(model, horizon=horizon, context="MOH", wmape=base + gain)])
    tables = result_tables(pd.DataFrame(rows))
    weather = tables["weather_gain"].iloc[0]
    assert (weather["pairs"], weather["H_wins"], weather["MOH_wins"], weather["ties"]) == (4, 2, 1, 1)
    assert weather["mean_H_gain"] == weather["median_H_gain"] == 1
    assert weather["best_H12_model"] == "gcn_conv, dense"
    assert weather["best_H12_wmape"] == 4
    assert weather["best_MOH12_model"] == "dense"
    assert sorted(tables["weather_pairs"]["H_gain"]) == [-4, 0, 2, 6]


def test_wide_tables_keep_context_order_and_numeric_precision():
    rows = [row(model, level=level, context=context, horizon=horizon,
                period=period, wmape=12.123456, pbias=-2.345678)
            for period in ("historical", "post_validation", "pandemic", "closing_boundary")
            for level in ("state", "national") for model in ("dense", "gcn_conv")
            for context in ("MOH", "H") for horizon in (12, 1)]
    tables = result_tables(pd.DataFrame(rows))
    matrix = tables["wmape_historical"]
    assert matrix.index.tolist() == [("state", "gcn_conv"), ("state", "dense"),
                                     ("national", "gcn_conv"), ("national", "dense")]
    assert matrix.columns.tolist() == [("H", 1), ("H", 12), ("MOH", 1), ("MOH", 12)]
    assert np.all(matrix.to_numpy() == 12.12)
    assert np.all(tables["pbias_pandemic"].to_numpy() == -2.35)
    precise = result_tables(pd.DataFrame(rows), decimals=None)
    assert np.all(precise["wmape_historical"].to_numpy() == 12.123456)
    for name, table in tables.items():
        pd.testing.assert_frame_equal(table, precise[name].round(2), check_exact=True)
    assert set(tables["ranks"].columns) == {"model", "historical_wmape_rank", "historical_wins",
                                             "post_validation_wmape_rank", "post_validation_rmse_rank"}
    assert set(tables["boundary_ranks"].columns) == {"model", "post_validation_rank", "closing_boundary_rank"}


def test_weather_winners_are_selected_before_rounding_small_differences():
    data = pd.DataFrame([
        row("dense", context="H", wmape=1.004),
        row("dense", context="MOH", wmape=1.003),
        row("gcn_conv", context="H", wmape=1.003),
        row("gcn_conv", context="MOH", wmape=1.004),
    ])
    weather = result_tables(data)["weather_gain"].iloc[0]
    assert (weather.H_wins, weather.MOH_wins, weather.ties) == (1, 1, 0)
    assert weather.best_H12_model == "gcn_conv"
    assert weather.best_MOH12_model == "dense"


def test_native_rank_tables_exclude_coarser_targets_and_compare_common_targets():
    rows = []
    for level in ("municipality", "state", "national"):
        for model in ("gcn_conv", "dense"):
            native = row(model, level=level, wmape=1 if model == "dense" else 2,
                         evaluation_level=level)
            rows.append(native)
            if level != "national":
                rows.append(dict(native, evaluation_level="national",
                                 wmape=(3 if level == "municipality" else 2) + (model == "dense")))
            if level == "municipality":
                rows.append(dict(native, evaluation_level="state", wmape=5 + (model == "dense")))
    tables = result_tables(pd.DataFrame(rows))
    assert len(tables["task_ranks"]) == 6
    assert tables["rank_summary"].set_index("model")["mean_rank"].to_dict() == {"gcn_conv": 2, "dense": 1}
    best = tables["supervision_best"]
    state = best[(best["evaluation_level"] == "state") & (best["level"] == "municipality")]
    assert state["model"].tolist() == ["gcn_conv"]
    wins = tables["supervision_wins"].set_index(["evaluation_level", "level"])
    assert wins.loc[("state", "state"), "wins"] == 1
    assert wins.loc[("state", "municipality"), "wins"] == 0
    assert wins.loc[("national", "national"), "wins"] == 1
    assert (wins["settings"] == 1).all()
    comparison = tables["supervision_comparisons"]
    assert (comparison["tasks"] == 2).all()


def test_supervision_winners_select_best_model_before_comparing_levels():
    rows = [row("gcn_conv", level="municipality", wmape=20),
            row("dense", level="municipality", wmape=30),
            row("gcn_conv", level="municipality", evaluation_level="state", wmape=2),
            row("dense", level="municipality", evaluation_level="state", wmape=3),
            row("gcn_conv", level="state", wmape=1),
            row("dense", level="state", wmape=100)]
    for values in rows:
        values.setdefault("evaluation_level", values["level"])
    tables = result_tables(pd.DataFrame(rows))
    comparison = tables["supervision_comparisons"].set_index(["evaluation_level", "level"])
    assert comparison.loc[("state", "state"), "mean_wmape"] == 50.5
    assert comparison.loc[("state", "municipality"), "mean_wmape"] == 2.5
    choices = tables["supervision_choices"]
    assert choices.loc[choices.evaluation_level == "state", ["level", "model"]].to_dict("records") == [
        {"level": "state", "model": "gcn_conv"}]
    # Ties credit both supervision levels, but two tied models at one level
    # still give that supervision only one win for the setting.
    rows[-2]["wmape"] = rows[-1]["wmape"] = 2
    tied = result_tables(pd.DataFrame(rows))["supervision_wins"]
    tied = tied[tied.evaluation_level == "state"].set_index("level")
    assert tied["wins"].to_dict() == {"municipality": 1, "state": 1}


@pytest.mark.parametrize("damage, message", [
    (lambda d: d.drop(columns="wmape"), "Missing metric columns"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "Duplicate model results"),
    (lambda d: d.drop(index=0), "Incomplete model comparison"),
    (lambda d: d[~((d.period == "historical") & (d.horizon == 1))], "Incomplete task coverage"),
    (lambda d: d.assign(wmape=np.inf), "finite numeric"),
    (lambda d: d.assign(n_weeks=0), "positive integers"),
    (lambda d: d.assign(wmape=-1), "nonnegative"),
    (lambda d: d.assign(context="unknown"), "Unexpected context"),
])
def test_incomplete_or_invalid_comparisons_raise(damage, message):
    data = pd.DataFrame([row(model, horizon=horizon, period=period)
                         for model in ("dense", "gcn_conv") for horizon in (1, 12)
                         for period in ("historical", "post_validation")])
    with pytest.raises(ValueError, match=message):
        result_tables(damage(data))


def test_models_must_use_matching_observations():
    with pytest.raises(ValueError, match="identical observations"):
        result_tables(pd.DataFrame([row("dense", n_weeks=93), row("gcn_conv", n_weeks=92)]))


def test_subset_context_has_no_fabricated_weather_comparison():
    tables = result_tables(pd.DataFrame([row()]))
    assert tables["weather_gain"].empty
    assert tables["weather_pairs"].empty
    assert tables["wmape_historical"].empty


def test_coarser_only_comparisons_do_not_replace_native_results():
    with pytest.raises(ValueError, match="native evaluation level"):
        result_tables(pd.DataFrame([row(level="municipality", evaluation_level="state")]))
    with pytest.raises(ValueError, match="native level or a coarser level"):
        result_tables(pd.DataFrame([row(level="national", evaluation_level="state")]))


def test_supervision_comparisons_require_matched_settings():
    rows = [row(level="municipality", horizon=1, evaluation_level="municipality"),
            row(level="municipality", horizon=1, evaluation_level="state"),
            row(level="state", horizon=12, evaluation_level="state")]
    with pytest.raises(ValueError, match="matched context/horizon settings"):
        result_tables(pd.DataFrame(rows))
