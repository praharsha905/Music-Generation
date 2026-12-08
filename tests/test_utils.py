from pathlib import Path

from src.utils import apply_overrides, deep_merge, load_config, stable_seed


def test_deep_merge_nested():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    out = deep_merge(base, {"b": {"d": 4}, "e": 5})
    assert out == {"a": 1, "b": {"c": 2, "d": 4}, "e": 5}
    assert base["b"]["d"] == 3  # input not mutated


def test_overrides_parse_types():
    cfg = apply_overrides({"train": {"lr": 0.001}}, ["train.lr=3e-4", "train.amp=true", "name=x"])
    assert cfg["train"]["lr"] == 3e-4 and cfg["train"]["amp"] is True and cfg["name"] == "x"


def test_load_config_inheritance(tmp_path: Path):
    (tmp_path / "base.yaml").write_text("seed: 1\ndata:\n  a: 1\n  b: 2\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\ndata:\n  b: 3\n")
    cfg = load_config(tmp_path / "child.yaml", overrides=["seed=7"])
    assert cfg == {"seed": 7, "data": {"a": 1, "b": 3}, "name": "child"}


def test_stable_seed_is_deterministic():
    assert stable_seed("train", 42) == stable_seed("train", 42)
    assert stable_seed("train", 42) != stable_seed("val", 42)
