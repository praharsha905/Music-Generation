"""CLI to train any model config (M1..M5 or ablation)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import train_experiment
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Text-to-Music experiment config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoint output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed

    out_dir = args.out_dir or (Path("outputs") / cfg["experiment_name"])
    summary = train_experiment(cfg, out_dir=out_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
