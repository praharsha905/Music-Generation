"""Evaluate trained checkpoints on identical conditions (generation + test NLL per note).

Usage:
    python scripts/evaluate.py --checkpoints outputs/runs/*/best.pt
    python scripts/evaluate.py --checkpoints outputs/runs/m4_text_ma_lstm_seed42/best.pt --limit 10   # quick
Writes outputs/eval/<run>/{summary.json, samples.jsonl, midi/}. Re-running skips finished runs
unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import MemorizationIndex  # noqa: E402
from src.evaluation.suite import evaluate_checkpoint, load_split_songs  # noqa: E402
from src.utils import get_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="paths or glob patterns to best.pt files")
    ap.add_argument("--processed-dir", default=str(ROOT / "data" / "processed" / "pop909"))
    ap.add_argument("--out-root", default=str(ROOT / "outputs" / "eval"))
    ap.add_argument("--sets", default="templated,freeform")
    ap.add_argument("--split", default="test", choices=["val", "test"],
                    help="use val for tuning decisions; test only for the final numbers")
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--best-of", type=int, default=4)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=None, help="only the first N conditions (quick checks)")
    ap.add_argument("--no-nll", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    paths = sorted({p for pattern in args.checkpoints for p in (glob.glob(pattern) or [pattern])})
    device = get_device(args.device)
    print(f"{len(paths)} checkpoint(s) on {device}; building memorization index from the training songs...")
    memo = MemorizationIndex(load_split_songs(args.processed_dir, "train"), n=2)
    gen = {"max_bars": args.bars, "best_of_n": args.best_of, "cfg_scale": args.cfg_scale,
           "temperature": args.temperature, "top_p": args.top_p}
    for path in paths:
        run = Path(path).parent.name
        out = Path(args.out_root) / run
        if (out / "summary.json").exists() and not args.overwrite:
            print(f"skip {run} (already evaluated)")
            continue
        print(f"evaluating {run} ...")
        s = evaluate_checkpoint(path, args.processed_dir, out, gen, tuple(args.sets.split(",")), args.limit,
                                device, memo=memo, compute_nll=not args.no_nll, split=args.split)
        tpl = s["rerank"].get("templated", {}).get("adherence", {}).get("mean", float("nan"))
        ff = s["rerank"].get("freeform_all", {}).get("adherence", {}).get("mean", float("nan"))
        print(f"  done in {s['seconds']}s | bits/note {s.get('test_bits_per_note', float('nan')):.3f} | "
              f"adherence templated {tpl:.3f} free-form {ff:.3f}")


if __name__ == "__main__":
    main()
