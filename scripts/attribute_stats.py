"""Attribute statistics over 8-bar segments of all 4/4 POP909 songs.

Reports tertile thresholds, class balance, segment-vs-song label disagreement (why per-segment
labels matter) and how often unconstrained Krumhansl-Schmuckler agrees with the annotated key.

Usage:  python scripts/attribute_stats.py --raw-dir data/raw [--limit 100] [--out docs/attribute_stats.json]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.attributes import (  # noqa: E402
    Thresholds,
    compute_attributes,
    estimate_key,
    fit_thresholds,
    measure,
    segment_bars,
)
from src.data.pop909 import list_song_ids, load_song, read_index, resolve_songs_dir  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--segment-bars", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    songs_dir = resolve_songs_dir(args.raw_dir)
    index = read_index(songs_dir)
    ids = [s for s in list_song_ids(songs_dir) if s not in index or index[s].is_simple_duple][: args.limit]

    songs = [load_song(songs_dir, sid) for sid in ids]
    raw: dict[str, list[float]] = {"tempo_bpm": [], "onsets_per_bar": [], "mean_velocity": [], "melody_pitch": []}
    for song in songs:
        raw["tempo_bpm"].append(song.tempo_bpm)  # one value per song
        for s, e in segment_bars(song.n_bars, args.segment_bars):
            notes = song.notes_in_bars(s, e)
            if len(notes) < 4:
                continue
            m = measure(notes, e - s)
            for k in ("onsets_per_bar", "mean_velocity", "melody_pitch"):
                raw[k].append(m[k])
    th = fit_thresholds(raw)

    counts = {k: Counter() for k in ("tempo", "mode", "density", "dynamics", "register", "mood")}
    disagree = Counter()
    n_seg = 0
    ks_song_agree = ks_song_total = 0
    for song in songs:
        whole = compute_attributes(song, thresholds=th)
        main = song.meta.get("main_key")
        if main:
            ks_song_total += 1
            ks_song_agree += estimate_key(song.notes) == (int(main[0]), main[1])
        for s, e in segment_bars(song.n_bars, args.segment_bars):
            if len(song.notes_in_bars(s, e)) < 4:
                continue
            a = compute_attributes(song, s, e, thresholds=th)
            n_seg += 1
            for k in counts:
                counts[k][getattr(a, k)] += 1
            for k in ("density", "dynamics", "register", "mood", "mode"):
                disagree[k] += getattr(a, k) != getattr(whole, k)

    print(f"songs: {len(songs)}  | 8-bar segments with notes: {n_seg}")
    print("thresholds (tertiles):", th.to_dict())
    for k, c in counts.items():
        total = sum(c.values())
        print(f"  {k:9s}", {lab: f"{v / total:.0%}" for lab, v in sorted(c.items())})
    print("segment label differs from whole-song label:",
          {k: f"{v / n_seg:.0%}" for k, v in disagree.items()})
    print(f"unconstrained K-S key == annotated main key: {ks_song_agree}/{ks_song_total}"
          f" ({ks_song_agree / max(1, ks_song_total):.0%})")

    if args.out:
        save_json(
            {
                "songs": len(songs),
                "segments": n_seg,
                "thresholds": th.to_dict(),
                "class_balance": {k: dict(c) for k, c in counts.items()},
                "segment_vs_song_disagreement": {k: round(v / n_seg, 4) for k, v in disagree.items()},
                "ks_vs_annotated_key_agreement": round(ks_song_agree / max(1, ks_song_total), 4),
            },
            args.out,
        )
        print("saved", args.out)


if __name__ == "__main__":
    main()
