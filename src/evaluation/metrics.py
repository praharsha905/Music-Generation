"""Metrics on generated (or real) music. Step 9 needs adherence and basic musicality for the
reranker; Step 10 adds the full evaluation suite.

Prompt adherence is measured with the *same* attribute definitions used for training labels
(src/data/attributes.py), on the generated notes and the generated tempo token. Key/mode of
generated music use the unconstrained Krumhansl-Schmuckler estimate (82% agreement with human
key labels on POP909 - report this as the measurement's ceiling).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.data.attributes import (
    Attributes,
    Thresholds,
    compute_attributes,
    estimate_key,
)
from src.data.midi_io import Note, Song

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)  # natural minor


def song_from_notes(notes: Sequence[Note], tempo_bpm: float, n_bars: int | None = None, song_id: str = "gen") -> Song:
    last = max((n.onset // 16 for n in notes), default=0)
    return Song(song_id, list(notes), float(tempo_bpm), max(n_bars or 0, last + 1))


def measured_attributes(song: Song, thresholds: Thresholds) -> Attributes:
    """Attributes of generated music: no annotations, so the key is estimated freely."""
    return compute_attributes(song, thresholds=thresholds, candidate_keys=list(
        (r, m) for r in range(12) for m in ("major", "minor")))


def prompt_adherence(song: Song, mentioned: dict[str, Any], thresholds: Thresholds) -> dict[str, Any]:
    """Per-attribute hit (1/0) for every attribute the prompt mentioned, plus their mean."""
    a = measured_attributes(song, thresholds)
    got = {"tempo": a.tempo, "key": a.key_root, "mode": a.mode, "density": a.density,
           "dynamics": a.dynamics, "register": a.register, "mood": a.mood}
    hits = {k: float(got[k] == v) for k, v in mentioned.items() if k in got and v is not None}
    return {"hits": hits, "score": float(np.mean(list(hits.values()))) if hits else float("nan"), "measured": got}


def scale_consistency(notes: Sequence[Note]) -> float:
    """Fraction of (duration-weighted) notes inside the best-fitting major/minor scale."""
    if not notes:
        return 0.0
    root, mode = estimate_key(notes)
    scale = {(root + i) % 12 for i in (MAJOR_SCALE if mode == "major" else MINOR_SCALE)}
    w = np.array([max(1, n.duration) for n in notes], dtype=float)
    inside = np.array([n.pitch % 12 in scale for n in notes], dtype=float)
    return float((w * inside).sum() / w.sum())


def empty_bar_rate(notes: Sequence[Note], n_bars: int) -> float:
    if n_bars <= 0:
        return 1.0
    used = {n.onset // 16 for n in notes}
    return float(sum(1 for b in range(n_bars) if b not in used) / n_bars)


def notes_per_bar(notes: Sequence[Note], n_bars: int) -> float:
    return len(notes) / max(1, n_bars)
