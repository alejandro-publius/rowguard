"""Config merge and --set override parsing (NumPy/torch not needed)."""
from rowguard.config import Config, deep_merge, load_config
from rowguard.cli import _DEFAULT_CONFIG


def test_scientific_notation_set_is_float():
    # PyYAML leaves "1e-3" as a str; the loader must recover a float so the optimizer works.
    cfg = load_config(str(_DEFAULT_CONFIG), sets=["train.lr=1e-3"])
    assert isinstance(cfg.train.lr, float)
    assert abs(cfg.train.lr - 0.001) < 1e-12


def test_set_types():
    cfg = load_config(
        str(_DEFAULT_CONFIG),
        sets=["train.epochs=5", "model.pretrained=false", "data.image_size=[96, 96]"],
    )
    assert cfg.train.epochs == 5 and isinstance(cfg.train.epochs, int)
    assert cfg.model.pretrained is False
    assert cfg.data.image_size == [96, 96]


def test_deep_merge_nested():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    over = {"a": {"y": 20}, "c": 4}
    merged = deep_merge(base, over)
    assert merged == {"a": {"x": 1, "y": 20}, "b": 3, "c": 4}
    assert base["a"]["y"] == 2  # base untouched


def test_dot_and_dict_access():
    cfg = Config({"train": {"lr": 0.1}, "names": ["a", "b"]})
    assert cfg.train.lr == 0.1
    assert cfg["train"]["lr"] == 0.1
    assert cfg.get("train.lr") == 0.1
    assert cfg.get("missing.key", "d") == "d"
    assert cfg.names == ["a", "b"]
