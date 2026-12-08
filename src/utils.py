"""Shared utilities: config loading with inheritance, seeding, devices, logging, JSON I/O."""

from __future__ import annotations

import copy
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


# --------------------------------------------------------------------------- config

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(text: str) -> Any:
    """Parse a CLI override value with YAML rules ("3" -> 3, "true" -> True, "a" -> "a").

    PyYAML reads "3e-4" (no dot) as a string, so numeric-looking strings fall back to float.
    """
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted ``key.sub=value`` overrides, e.g. ``train.lr=3e-4``."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        dotted, raw = item.split("=", 1)
        node = out
        keys = dotted.strip().split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override inside non-dict key {k!r} in {dotted!r}")
        node[keys[-1]] = _parse_scalar(raw)
    return out


def _load_yaml_with_bases(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("base", None)
    if parent:
        cfg = deep_merge(_load_yaml_with_bases(path.parent / parent), cfg)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolving ``base:`` parents (relative paths) recursively.

    ``name`` defaults to the leaf config's file stem (never inherited from a parent).
    """
    path = Path(path)
    cfg = _load_yaml_with_bases(path)
    cfg.setdefault("name", path.stem)
    return apply_overrides(cfg, overrides)


# --------------------------------------------------------------------------- seeding

def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def stable_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed from arbitrary parts (unlike built-in hash(), stable across runs)."""
    import zlib

    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0xFFFFFFFF


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: give every worker its own distinct, reproducible RNG streams."""
    try:
        import torch

        base = torch.initial_seed() % 2**32
    except ImportError:
        base = 0
    seed = (base + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- device / logging / io

def get_device(prefer: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_logger(name: str = "text_ma_lstm", log_file: str | Path | None = None) -> logging.Logger:
    """Console (and optional file) logger with a compact format; safe to call repeatedly."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
