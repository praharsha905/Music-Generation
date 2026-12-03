"""CLI to download (optional), parse, split, and cache POP909 MIDI files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import build_processed_dataset
from src.data.download import download_pop909


def find_midi_files(data_dir: Path) -> list[Path]:
    """Locate primary POP909 MIDI files (ignoring versioned alignment duplicates)."""
    all_midis = sorted(data_dir.rglob("*.mid")) + sorted(data_dir.rglob("*.midi"))
    filtered = [p for p in all_midis if "versions" not in p.parts]
    return filtered or all_midis


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free POP909 dataset shards.")
    parser.add_argument("--download", action="store_true", help="Clone POP909 from GitHub.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Raw MIDI directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Output shard directory.")
    parser.add_argument("--max-bars", type=int, default=64, help="Maximum bars to keep per song.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.download:
        download_pop909(args.data_dir)

    midis = find_midi_files(args.data_dir)
    if not midis:
        raise FileNotFoundError(f"No MIDI files found under {args.data_dir}")

    counts = build_processed_dataset(
        midi_paths=midis,
        out_dir=args.out_dir,
        seed=args.seed,
        max_bars=args.max_bars,
    )
    print(json.dumps({"midi_found": len(midis), "splits": counts}, indent=2))


if __name__ == "__main__":
    main()
