"""Parse every POP909 song and report data-quality statistics (no files are written).

Usage:  python scripts/inspect_pop909.py --raw-dir data/raw [--download] [--limit 50]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.midi_io import parse_midi  # noqa: E402
from src.data.pop909 import download_pop909, list_song_ids, load_song, read_index, resolve_songs_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--download", action="store_true", help="git-clone POP909 into --raw-dir first")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.download:
        download_pop909(args.raw_dir)
    songs_dir = resolve_songs_dir(args.raw_dir)
    index = read_index(songs_dir)
    ids = list_song_ids(songs_dir)[: args.limit]
    meter = Counter("4/4 grid" if index.get(s) is None or index[s].is_simple_duple else "other meter" for s in ids)

    stats: dict[str, list] = {k: [] for k in ("bars", "notes", "qerr", "qerr_tick", "pickup", "tempo", "dups", "chords")}
    tick_grid_misaligned, failures = 0, []
    tracks = Counter()
    for sid in ids:
        if index.get(sid) is not None and not index[sid].is_simple_duple:
            continue
        try:
            song = load_song(songs_dir, sid)
            naive = parse_midi(songs_dir / sid / f"{sid}.mid", song_id=sid)  # tick grid, bar 0 at tick 0
        except Exception as exc:  # report, never hide
            failures.append((sid, repr(exc)))
            continue
        stats["bars"].append(song.n_bars)
        stats["notes"].append(len(song.notes))
        stats["qerr"].append(song.meta["quantization_error_beats"])
        stats["qerr_tick"].append(naive.meta["quantization_error_beats"])
        stats["pickup"].append(song.meta["pickup_bars"])
        stats["tempo"].append(song.tempo_bpm)
        stats["dups"].append(song.meta["duplicates_removed"])
        stats["chords"].append(len(song.meta["chords"]))
        tracks.update(n.track for n in song.notes)
        # Is the first annotated downbeat on a bar line of the naive tick grid?
        onsets_aligned = song.notes[0].onset % song.steps_per_bar if song.notes else 0
        naive_first = naive.notes[0].onset % naive.steps_per_bar if naive.notes else 0
        if onsets_aligned != naive_first:
            tick_grid_misaligned += 1

    n = len(stats["bars"])
    print(f"songs found: {len(ids)}  | meter: {dict(meter)}")
    print(f"parsed (4/4 only): {n}  | failures: {len(failures)}")
    for sid, err in failures[:10]:
        print("  FAIL", sid, err)
    if n:
        b = np.array(stats["bars"])
        print(f"bars/song: mean {b.mean():.1f}, median {np.median(b):.0f}, min {b.min()}, max {b.max()};"
              f" songs > 64 bars: {(b > 64).sum()} ({(b > 64).mean():.0%})")
        print(f"notes/song: mean {np.mean(stats['notes']):.0f}  | duplicates removed/song: {np.mean(stats['dups']):.1f}")
        print(f"tempo bpm: median {np.median(stats['tempo']):.1f}, range {min(stats['tempo']):.0f}-{max(stats['tempo']):.0f}")
        print(f"songs with a pickup bar: {sum(p > 0 for p in stats['pickup'])}")
        print(f"mean quantization error (beats): annotated grid {np.mean(stats['qerr']):.4f}"
              f" vs tick grid {np.mean(stats['qerr_tick']):.4f}")
        print(f"first-note bar position differs between annotated and tick grid: {tick_grid_misaligned}/{n} songs")
        print(f"chord spans/song: mean {np.mean(stats['chords']):.0f}")
        total = sum(tracks.values())
        print("track share:", {name: f"{tracks[i] / total:.0%}" for i, name in enumerate(('MELODY', 'BRIDGE', 'PIANO'))})


if __name__ == "__main__":
    main()
