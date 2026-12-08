"""Train one experiment config. Re-running the same command resumes from last.pt.

Usage:
    python scripts/train.py --config configs/m4_text_ma_lstm.yaml
    python scripts/train.py --config configs/m4_text_ma_lstm.yaml --run-dir /content/drive/MyDrive/runs/m4_seed43 seed=43
    python scripts/train.py --config configs/smoke.yaml            # quick CPU check
Extra ``key.sub=value`` arguments override the config (e.g. train.epochs=3).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.trainer import train  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None, help="default: outputs/runs/<config name>_seed<seed>")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    cfg["paths"]["processed_dir"] = str((ROOT / cfg["paths"]["processed_dir"]).resolve()) \
        if not Path(cfg["paths"]["processed_dir"]).is_absolute() else cfg["paths"]["processed_dir"]
    run_dir = Path(args.run_dir) if args.run_dir else ROOT / cfg["paths"]["output_dir"] / "runs" / f"{cfg['name']}_seed{cfg['seed']}"
    summary = train(cfg, run_dir, resume=not args.no_resume, device=args.device)
    best = summary.get("best_val", {})
    print(f"\nbest epoch {summary.get('best_epoch')} | val NLL/note {best.get('val_nll_per_note', float('nan')):.4f} "
          f"| bits/note {best.get('val_bits_per_note', float('nan')):.3f} | run dir {run_dir}")


if __name__ == "__main__":
    main()
