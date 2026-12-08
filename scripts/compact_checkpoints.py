"""Shrink existing checkpoints: drop frozen pretrained weights and delete last.pt of completed runs.

Safe: each checkpoint is verified to reload before it is replaced.
Usage:  python scripts/compact_checkpoints.py --runs-root /content/drive/MyDrive/Music-Generation-v2/runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.text_to_music import TextToMusic, compact_state_dict, load_compact_state_dict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    args = ap.parse_args()
    saved = 0
    for run in sorted(Path(args.runs_root).glob("*_seed*")):
        summary = run / "train_summary.json"
        completed = summary.exists() and json.loads(summary.read_text()).get("completed")
        for name in ("best.pt", "last.pt"):
            path = run / name
            if not path.exists():
                continue
            before = path.stat().st_size
            if name == "last.pt" and completed:
                path.unlink()
                saved += before
                print(f"{run.name}/last.pt deleted (run completed) -{before / 1e6:.0f} MB")
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = TextToMusic(ck["config"]["model"])
            load_compact_state_dict(model, ck["model"])
            ck["model"] = compact_state_dict(model)
            load_compact_state_dict(TextToMusic(ck["config"]["model"]), ck["model"])   # verify reload
            tmp = path.with_suffix(".pt.tmp")
            torch.save(ck, tmp)
            tmp.replace(path)
            after = path.stat().st_size
            saved += before - after
            print(f"{run.name}/{name}: {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")
    print(f"freed {saved / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
