"""Download (optional), parse, split and encode POP909 into data/processed/pop909.

Usage:  python scripts/prepare_data.py [--download] [--config configs/base.yaml] [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataset  # noqa: E402
from src.data.pop909 import download_pop909  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N songs (quick checks)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / cfg["paths"]["processed_dir"]
    if args.download:
        download_pop909(raw_dir)
    t0 = time.time()
    summary = build_dataset(
        raw_dir, out_dir,
        ratios=cfg["data"]["split"], seed=cfg["seed"], max_bars=cfg["data"]["max_bars"],
        segment_len=cfg["data"]["segment_bars"], workers=args.workers, limit=args.limit,
    )
    for name, s in summary["splits"].items():
        print(f"{name:5s}: {s['songs']} songs, {s['bars']} bars, {s['notes']} notes, tokens {s['tokens']}")
    print(f"saved to {out_dir} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
