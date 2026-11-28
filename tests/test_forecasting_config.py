import subprocess
import sys

import pytest

import graphari as ga


def test_model_discovery_and_useful_defaults():
    assert ga.available_models() == ["graph_wavenet", "astgcn", "graph_sage", "gcn_conv", "tcn", "lstm", "dense"]
    config = ga.ForecastConfig()
    assert config.model == "dense" and config.include_weather
    assert config.max_epochs == 10


@pytest.mark.parametrize("kwargs", [{"model": "unknown"}, {"level": "city"}, {"horizon": 0},
                                   {"train_end": "2024/01"}, {"max_train_batches": 0},
                                   {"include_weather": "yes"}, {"learning_rate": float("nan")}])
def test_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        ga.ForecastConfig(**kwargs)


def test_optional_reusable_configuration():
    config = ga.ForecastConfig(model="dense")
    short = config.with_updates(max_epochs=1, max_train_batches=2)
    assert short.max_epochs == 1 and config.max_epochs == 10
    assert ga.ForecastConfig(**config.to_dict()) == config


@pytest.mark.parametrize("model", ga.available_models())
@pytest.mark.parametrize("level", ["municipality", "state", "national"])
@pytest.mark.parametrize("context", ["H", "MOH"])
@pytest.mark.parametrize("horizon", [1, 2, 4, 8, 12])
def test_defaults_cover_supported_model_combinations(model, level, context, horizon):
    settings = ga.LoadDefaults(model, level, context, horizon)
    config = ga.ForecastConfig(**settings)
    assert (config.model, config.level, config.horizon) == (model, level, horizon)
    assert config.include_weather == (context == "H")
    assert config.max_epochs == 250 and config.batch_size == 4
    assert config.lookback == 26 and config.stride == 1 and config.weather_lag == 2
    assert config.train_end == "2022/52" and config.validation_end == "2023/52"
    assert config.learning_rate == 1e-3 and config.weight_decay == 0.0001
    assert config.patience == 50 and config.lr_patience == 6 and config.grad_clip == 1
    assert config.max_train_batches is config.max_validation_batches is None
    assert config.model_options["static_hidden"] == 16
    assert config.model_options["dropout"] == 0.10


@pytest.mark.parametrize("display, canonical", [
    ("GCN Conv", "gcn_conv"), ("Graph Conv", "gcn_conv"),
    ("Graph-ARI", "graph_wavenet"), ("Graph WaveNet", "graph_wavenet"),
    ("GraphSAGE", "graph_sage"), ("ASTGCN", "astgcn"),
    ("TCN", "tcn"), ("LSTM", "lstm"), ("Dense MLP", "dense"),
])
def test_defaults_accept_display_names(display, canonical):
    settings = ga.LoadDefaults(display, " State ", " moh ", 12)
    assert settings["model"] == canonical and settings["level"] == "state"
    assert settings["include_weather"] is False


@pytest.mark.parametrize("arguments, field", [
    (("unknown", "state", "H", 12), "model"),
    ((None, "state", "H", 12), "model"),
    (("dense", "city", "H", 12), "level"),
    (("dense", "state", "weather", 12), "context"),
    (("dense", "state", "H", 3), "horizon"),
    (("dense", "state", "H", True), "horizon"),
    (("dense", "state", "H", "12"), "horizon"),
])
def test_defaults_validate_selectors(arguments, field):
    with pytest.raises(ValueError, match=field):
        ga.LoadDefaults(*arguments)


def test_defaults_are_independent_and_override_legacy_architectures():
    first = ga.LoadDefaults("gcn_conv", "state", "H", 12)
    assert first["model_options"] == {"static_hidden": 16, "temporal_hidden": 48,
                                       "spatial_hidden": 96, "dropout": 0.1}
    first["model_options"]["dropout"] = 0.5
    first["max_epochs"] = 1
    second = ga.LoadDefaults("gcn_conv", "state", "H", 12)
    assert second["model_options"]["dropout"] == 0.1 and second["max_epochs"] == 250
    assert ga.LoadDefaults("tcn", "state", "H", 12)["model_options"]["num_layers"] == 5
    assert ga.LoadDefaults("graph_wavenet", "national", "H", 12)["model_options"]["num_dilation_layers"] == 5


def test_discovery_and_core_package_do_not_require_torch():
    code = '''
import sys, importlib.abc
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torch_geometric'}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, BlockTraining())
import graphari as ga
assert len(ga.available_models()) == 7
assert ga.ForecastConfig(model='lstm').model == 'lstm'
assert ga.LoadDefaults('GCN Conv', 'State', 'H', 12)['max_epochs'] == 250
assert 'torch' not in sys.modules
try:
    ga.Forecaster()
except ImportError as exc:
    assert 'graphari[training]' in str(exc)
else:
    raise AssertionError('Missing optional dependency error was not raised')
'''
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
