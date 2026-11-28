"""Standalone preprocessing, neural-network training, and inference checks.

Short optimizer runs cover five architectures. Graph WaveNet and TCN are
validated through forward passes without optimizer runs.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch import nn
from torch_geometric.data import Batch

import graphari as ga
from graphari.forecasting._api import _build_model
from graphari.forecasting._dataset import (WindowDataset, pooling_matrix, prepare_data,
                                           regime, region_window_starts)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def raw_data(tmp_path_factory):
    path = tmp_path_factory.mktemp("forecast-data")
    nodes = ["01001", "01002", "02001", "02002"]
    weeks = [f"2003/{i:02d}" for i in range(1, 53)] + [f"2004/{i:02d}" for i in range(1, 9)]
    frame = pd.DataFrame({"CVEGEO": nodes, "CVE_ENT": ["01", "01", "02", "02"],
                          "CVE_MUN": ["001", "002", "001", "002"], "NOMGEO": ["A", "A", "B", "B"],
                          "NOMMUN": ["a", "b", "c", "d"], "centroid_lon": [-100, -99, -98, -97],
                          "centroid_lat": [20, 21, 22, 23], "creation_week": ["1974/01"] * 4,
                          "Population": [100, 200, 300, 400]})
    frame.to_csv(path / "edges.csv", index=False)
    pd.DataFrame([[0, 2, 0, 0], [2, 0, 3, 0], [0, 3, 0, 0], [0, 0, 0, 0]],
                 index=nodes, columns=nodes).to_csv(path / "adjacency_matrix.csv")
    values = np.arange(240, dtype=float).reshape(60, 4)
    for i, name in enumerate(["mortality_cases", "2m_mean_temperature", "total_precipitation",
                              "2m_relative_humidity", "10m_wind_speed"]):
        data = (values % 7) if i == 0 else values / 10 + i
        pd.DataFrame(data, index=pd.Index(weeks, name="Date"), columns=nodes).to_csv(path / f"{name}.csv")
    return ga.load_forecasting_data(path, backend="networkx")


def config(**kwargs):
    return ga.ForecastConfig(model="dense", lookback=4, horizon=2, train_end="2003/30",
                             validation_end="2003/45", batch_size=2, max_epochs=1,
                             max_train_batches=1, max_validation_batches=1, device="cpu").with_updates(**kwargs)


@pytest.mark.parametrize("model", ga.available_models())
@pytest.mark.parametrize("level", ["municipality", "state", "national"])
def test_loaded_defaults_construct_and_run_each_architecture(raw_data, model, level):
    settings = ga.LoadDefaults(model, level, "H", 12)
    c = config(**settings).with_updates(train_end="2003/30", validation_end="2003/45")
    prepared = prepare_data(raw_data, c)
    network, resolved = _build_model(c, prepared)
    batch = Batch.from_data_list([WindowDataset(prepared, c, [0])[0]])
    network.eval()
    with torch.no_grad():
        counts = network(batch).reshape(1, 4, 12)
    assert torch.isfinite(counts).all() and torch.all(counts > 0)
    assert resolved["dropout"] == 0.1
    if model == "tcn":
        assert len(network.tcn_core) == 5
    elif model == "graph_wavenet":
        assert resolved["num_dilation_layers"] == 5


def test_split_isolation_lag_and_training_statistics(raw_data):
    c = config()
    p = prepare_data(raw_data, c, training=True)
    assert p.regions == {"train": (0, 30), "validation": (30, 45), "test": (45, 60), "full": (0, 60)}
    for begin, end in p.regions.values():
        starts = region_window_starts(begin, end, 4, 2)
        assert all(s >= begin and s + 6 <= end for s in starts)
    # The first two observations repeat the first weather source week.
    torch.testing.assert_close(p.dynamic[0, :, 1:5], p.dynamic[1, :, 1:5])
    torch.testing.assert_close(p.dynamic[0, :, 1:5], p.dynamic[2, :, 1:5])
    expected_weather = torch.from_numpy(raw_data.weather.copy())
    expected_weather[:, :, 1] = torch.log1p(expected_weather[:, :, 1])
    lagged = expected_weather[torch.arange(60).sub(2).clamp_min(0)]
    torch.testing.assert_close(p.statistics["weather_mean"], lagged[:30].mean(dim=0, keepdim=True))
    assert p.temporal_weights.shape == (45,)
    assert p.statistics["loss_reference_median"] == p.target[:45].sum(dim=1).median()
    assert p.dynamic.shape == (60, 4, 8)
    assert prepare_data(raw_data, c.with_updates(include_weather=False), training=True).dynamic.shape == (60, 4, 4)
    sample = WindowDataset(p, c, [0], weighted=True)[0]
    assert sample.x.shape == (4, 4, 8)
    torch.testing.assert_close(sample.y, p.target[4:6].T)
    torch.testing.assert_close(sample.temporal_weights, p.temporal_weights[4:6].mean().reshape(1))
    with pytest.raises(ValueError, match="validation boundary"):
        WindowDataset(p, c, [44], weighted=True)[0]


def test_future_observations_do_not_fit_preprocessing_or_weights(raw_data):
    from dataclasses import replace
    weather, mortality = raw_data.weather.copy(), raw_data.mortality.copy()
    weather[45:] = 1e6
    mortality[45:] = 1e6
    changed = replace(raw_data, weather=weather, mortality=mortality)
    before = prepare_data(raw_data, config(), training=True)
    after = prepare_data(changed, config(), training=True)
    for name in before.statistics:
        torch.testing.assert_close(before.statistics[name], after.statistics[name])
    torch.testing.assert_close(before.temporal_weights, after.temporal_weights)


def test_regime_boundaries_and_gaussian_distances(raw_data):
    assert [regime(w) for w in ["2020/08", "2020/09", "2022/19", "2022/20", "2023/19", "2023/20"]] == [0, 1, 1, 0.5, 0.5, 0]
    p = prepare_data(raw_data, config(), training=True)
    assert p.edge_index.tolist() == [[0, 1, 1, 2], [1, 2, 0, 1]]
    np.testing.assert_allclose(p.edge_weight[:2].numpy(), np.exp(-np.array([2, 3])**2 / 2.5**2))
    assert pooling_matrix(raw_data, "state")[0].tolist() == [[1, 1, 0, 0], [0, 0, 1, 1]]


def test_saved_calendar_periods_and_new_partial_year_guard(raw_data):
    from dataclasses import replace
    original = prepare_data(raw_data, config(), training=True)
    first = replace(raw_data, weeks=raw_data.weeks[:10], mortality=raw_data.mortality[:10], weather=raw_data.weather[:10])
    subset = prepare_data(first, config(), statistics=original.statistics)
    torch.testing.assert_close(subset.dynamic[:, :, -2:], original.dynamic[:10, :, -2:])
    future = replace(first, weeks=[f"2005/{i:02d}" for i in range(1, 11)])
    with pytest.raises(ValueError, match="New partial year"):
        prepare_data(future, config(), statistics=original.statistics)
    declared = replace(future, calendar_year_lengths={2005: 52})
    prepared = prepare_data(declared, config(), statistics=original.statistics)
    assert prepared.dynamic[0, 0, -2].item() == pytest.approx(np.sin(2*np.pi/52))


def test_weighted_poisson_is_computed_after_spatial_pooling(raw_data):
    class FixedRates(nn.Module):
        def forward(self, batch):
            return torch.full((batch.x.shape[0], 2), 1.5)
    c = config(level="state")
    f = ga.Forecaster(c)
    f.data, f.prepared = raw_data, prepare_data(raw_data, c, training=True)
    f.model, f.device = FixedRates(), torch.device("cpu")
    f.pool, f.units = pooling_matrix(raw_data, "state")
    loader = f._loader(f.prepared, "validation", weighted=True)
    batch = next(iter(loader))
    target = torch.einsum("sn,bnh->bsh", f.pool, batch.y.reshape(2, 4, 2))
    expected = (nn.PoissonNLLLoss(log_input=False, full=True, reduction="none")(
        torch.full_like(target, 3.0), target) * batch.temporal_weights.reshape(2, 1, 1)).mean()
    assert f._epoch(loader, False)["loss"] == pytest.approx(expected.item())


@pytest.mark.parametrize("model", ["dense", "lstm", "astgcn", "graph_sage", "gcn_conv"])
def test_short_training_reload_and_future_inference(raw_data, tmp_path, model):
    c = config(model=model, level="state")
    forecaster = ga.Forecaster(c).fit(raw_data, output_dir=tmp_path)
    assert forecaster.best_epoch == 1
    assert np.isfinite(forecaster.best_val_loss)
    latest = forecaster.forecast()
    assert latest.shape == (2, 2) and (latest.to_numpy() > 0).all()
    reloaded = ga.Forecaster.load(forecaster.run_dir, data=raw_data, device="cpu")
    np.testing.assert_array_equal(latest, reloaded.forecast())
    result = reloaded.predict()
    assert result.support.iloc[:4].eq(0).all()
    assert result.support.iloc[5:-1].eq(2).all()
    assert result.predictions.iloc[:4].isna().all().all()
    assert result.aggregate("national").predictions.shape == (60, 1)
    assert result.metrics()["n_weeks"] == 56
    metrics = forecaster.export(result=result)
    assert set(metrics.evaluation_level) == {"state", "national"}
    collected = ga.collect_results(tmp_path)
    assert set(collected.evaluation_level) == {"state", "national"}
    assert collected.limited_batches.all()
    assert {p.suffix for p in tmp_path.iterdir()} == {".pt", ".csv"}
    assert reloaded.evaluate()["start_week"] == "2003/50"
    with pytest.raises(FileExistsError):
        ga.Forecaster(c).fit(raw_data, output_dir=tmp_path)


@pytest.mark.parametrize("model", ga.available_models())
@pytest.mark.parametrize("level", ["municipality", "state", "national"])
def test_forward_shape_and_pooling_for_all_models(raw_data, model, level):
    p = prepare_data(raw_data, config(model=model), training=True)
    model_object, _ = _build_model(config(model=model, level=level), p)
    batch = Batch.from_data_list([WindowDataset(p, config(), [0])[0]] * 2)
    model_object.eval()
    with torch.no_grad():
        pred = model_object(batch).reshape(2, 4, 2)
    assert torch.isfinite(pred).all() and torch.all(pred > 0)
    state = torch.einsum("sn,bnh->bsh", pooling_matrix(raw_data, "state")[0], pred)
    torch.testing.assert_close(state.sum(dim=1), pred.sum(dim=1))


def test_evaluation_and_export_precision(raw_data, tmp_path):
    forecaster = ga.Forecaster(config(level="state")).fit(raw_data, verbose=False)
    precise = forecaster.evaluate(decimals=None)
    rounded = forecaster.evaluate()
    for name in ("wmape", "rmse", "pbias", "mae"):
        assert rounded[name] == float(np.round(precise[name], 2))
    result = forecaster.predict(region="test")
    predictions = result.predictions.copy(deep=True)
    exported = forecaster.export(tmp_path / "rounded", result=result)
    unrounded = forecaster.export(tmp_path / "precise", result=result, decimals=None)
    pd.testing.assert_frame_equal(exported, unrounded.round(2), check_exact=True)
    saved = pd.read_csv(tmp_path / "rounded" / "metrics.csv")
    for name in ("wmape", "rmse", "pbias", "mae"):
        np.testing.assert_array_equal(saved[name], exported[name])
    pd.testing.assert_frame_equal(result.predictions, predictions, check_exact=True)
    with pytest.raises(ValueError, match="decimals"):
        forecaster.export(tmp_path / "invalid", decimals=-1)
    assert not (tmp_path / "invalid").exists()


def test_consensus_keeps_fractional_counts_and_coverage(raw_data):
    class ConstantLeads(nn.Module):
        def forward(self, batch):
            return torch.tensor([0.2, 0.6]).expand(batch.x.shape[0], -1)
    c = config(level="state")
    f = ga.Forecaster(c)
    f.data, f.prepared = raw_data, prepare_data(raw_data, c)
    f.model, f.device = ConstantLeads(), torch.device("cpu")
    f.pool, f.units = pooling_matrix(raw_data, "state")
    result = f.predict()
    assert result.predictions.iloc[5, 0] == pytest.approx(0.8)
    assert result.support.iloc[4] == result.support.iloc[-1] == 1
    assert result.support.iloc[5] == 2
    assert result.metrics(start_week="2004/01", end_week="2004/08")["n_weeks"] == 8
    with pytest.raises(ValueError, match="start_week"):
        result.metrics(start_week="2004/08", end_week="2004/01")
    with pytest.raises(ValueError, match="No supported"):
        result.metrics(end_week="2003/04")


def test_checkpoint_accepts_updated_observations_but_checks_spatial_inputs(raw_data, tmp_path):
    from dataclasses import replace
    f = ga.Forecaster(config()).fit(raw_data)
    path = f.save(tmp_path / "model.pt")
    changed = replace(raw_data, mortality=raw_data.mortality + 1)
    loaded = ga.Forecaster.load(path, data=changed, device="cpu")
    assert loaded.forecast().shape == (2, 4)
    assert loaded.history == f.history
    for name in f.prepared.statistics:
        torch.testing.assert_close(f.prepared.statistics[name], loaded.prepared.statistics[name])
    static = raw_data.node_frame.copy()
    static.loc[static.index[0], "population"] += 1
    with pytest.raises(ValueError, match="static attributes"):
        ga.Forecaster.load(path, data=replace(raw_data, node_frame=static))
    with pytest.raises(ValueError, match="municipality order"):
        f.forecast(replace(raw_data, node_frame=raw_data.node_frame.iloc[::-1]))
    with pytest.raises(ValueError, match="topology"):
        f.forecast(replace(raw_data, graph=raw_data.graph.subgraph(raw_data.node_order[:2])))


def test_fit_loads_bundled_inputs_without_configuration_files(raw_data, tmp_path, monkeypatch):
    import graphari.forecasting._api as api
    calls = []
    def bundled(**kwargs):
        calls.append(kwargs)
        return raw_data
    monkeypatch.setattr(api, "load_forecasting_data", bundled)
    monkeypatch.chdir(tmp_path)
    f = ga.Forecaster(**config().to_dict()).fit()
    assert len(calls) == 1 and f.run_dir is None
    assert list(tmp_path.iterdir()) == []
    assert f.forecast().shape == (2, 4)
    with pytest.raises(ValueError, match="output_dir"):
        f.export()
    f.export(tmp_path / "outputs", result=f.predict(region="test"))
    assert ga.collect_results(tmp_path).region.eq("test").all()
    restored = ga.Forecaster.load(tmp_path / "outputs", device="cpu")
    np.testing.assert_array_equal(f.forecast(), restored.forecast())
    assert len(calls) == 2


def test_explicit_model_runs_and_csv_collection(raw_data, tmp_path):
    configs = [config(), config(model="lstm", include_weather=False)]
    result = ga.run_experiments(configs, data=raw_data, output_dir=tmp_path, verbose=False)
    assert len(result) == 6
    assert set(result.model) == {"dense", "lstm"}
    pd.testing.assert_frame_equal(result, ga.collect_results(tmp_path), check_dtype=False)
    with pytest.raises(FileExistsError):
        ga.run_experiments(configs, data=raw_data, output_dir=tmp_path, verbose=False)
    with pytest.raises(ValueError, match="ForecastConfig"):
        ga.run_experiments([], data=raw_data)
