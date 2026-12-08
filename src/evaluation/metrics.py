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


# =========================================================================== Step 10: full suite

def pitch_class_entropy(notes: Sequence[Note]) -> float:
    """Shannon entropy (bits) of the pitch-class histogram; real POP909 is typically ~2.8-3.2."""
    if not notes:
        return 0.0
    h = np.bincount([n.pitch % 12 for n in notes], minlength=12).astype(float)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def groove_consistency(notes: Sequence[Note], n_bars: int) -> float:
    """Mean similarity of onset patterns between consecutive bars (1 = identical rhythm), as in
    Wu & Yang's grooving-pattern similarity; empty bar pairs are skipped."""
    patterns = np.zeros((max(1, n_bars), 16), dtype=bool)
    for n in notes:
        b = n.onset // 16
        if b < n_bars:
            patterns[b, n.onset % 16] = True
    sims = [1.0 - np.logical_xor(patterns[i], patterns[i + 1]).sum() / 16.0
            for i in range(n_bars - 1) if patterns[i].any() or patterns[i + 1].any()]
    return float(np.mean(sims)) if sims else 0.0


def pitch_range(notes: Sequence[Note]) -> float:
    return float(max(n.pitch for n in notes) - min(n.pitch for n in notes)) if notes else 0.0


def polyphony(notes: Sequence[Note]) -> float:
    """Mean number of notes starting together (per onset step that has any note)."""
    if not notes:
        return 0.0
    counts = np.bincount([n.onset for n in notes])
    return float(counts[counts > 0].mean())


def mean_duration(notes: Sequence[Note]) -> float:
    return float(np.mean([n.duration for n in notes])) if notes else 0.0


FEATURES = {
    "pitch_class_entropy": lambda s: pitch_class_entropy(s.notes),
    "scale_consistency": lambda s: scale_consistency(s.notes),
    "groove_consistency": lambda s: groove_consistency(s.notes, s.n_bars),
    "notes_per_bar": lambda s: notes_per_bar(s.notes, s.n_bars),
    "pitch_range": lambda s: pitch_range(s.notes),
    "polyphony": lambda s: polyphony(s.notes),
    "mean_duration": lambda s: mean_duration(s.notes),
    "empty_bar_rate": lambda s: empty_bar_rate(s.notes, s.n_bars),
}


def song_features(song: Song) -> dict[str, float]:
    return {k: float(f(song)) for k, f in FEATURES.items()}


def overlapped_area(a: Sequence[float], b: Sequence[float], n_grid: int = 512) -> float:
    """Overlap of two Gaussian-KDE densities (Yang & Lerch, 2020): 1 = identical distributions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi - lo < 1e-9:
        return 1.0
    pad = 0.1 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, n_grid)

    def kde(x: np.ndarray) -> np.ndarray:
        bw = 1.06 * max(x.std(ddof=1), 1e-3 * (hi - lo)) * len(x) ** (-1 / 5)   # Silverman's rule
        d = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))
        return d

    pa, pb = kde(a), kde(b)
    return float(np.trapz(np.minimum(pa, pb), grid)) if hasattr(np, "trapz") else float(np.trapezoid(np.minimum(pa, pb), grid))


SEGMENT_ATTRS = ("key", "mode", "density", "dynamics", "register", "mood")   # tempo is global


def forgetting_curve(song: Song, mentioned: dict[str, Any], thresholds: Thresholds,
                     ranges: Sequence[tuple[int, int]] = ((0, 4), (4, 8), (8, 12), (12, 16))) -> dict[str, float]:
    """Prompt adherence measured separately on successive bar ranges (tempo excluded: it is global).

    A model that 'forgets' the prompt scores well in bars 1-4 and worse later."""
    wanted = {k: v for k, v in mentioned.items() if k in SEGMENT_ATTRS and v is not None}
    out: dict[str, float] = {}
    for s, e in ranges:
        label = f"bars_{s + 1}_{e}"
        if not wanted or s >= song.n_bars or not song.notes_in_bars(s, e):
            out[label] = float("nan")
            continue
        seg = Song(song.song_id, song.notes_in_bars(s, e), song.tempo_bpm, song.n_bars)
        a = compute_attributes(seg, s, min(e, song.n_bars), thresholds=thresholds,
                               candidate_keys=[(r, m) for r in range(12) for m in ("major", "minor")])
        got = {"key": a.key_root, "mode": a.mode, "density": a.density, "dynamics": a.dynamics,
               "register": a.register, "mood": a.mood}
        out[label] = float(np.mean([got[k] == v for k, v in wanted.items()]))
    return out


# --------------------------------------------------------------------------- memorization

def _bar_fingerprints(notes: Sequence[Note], n_bars: int, relative: bool) -> list[int | None]:
    bars: list[list[tuple[int, int, int]]] = [[] for _ in range(n_bars)]
    for n in notes:
        b = n.onset // 16
        if b < n_bars:
            bars[b].append((n.onset % 16, n.pitch, n.track))
    prints: list[int | None] = []
    for content in bars:
        if not content:
            prints.append(None)
            continue
        if relative:  # transposition-invariant: pitches relative to the bar's lowest pitch
            base = min(p for _, p, _ in content)
            content = [(o, p - base, t) for o, p, t in content]
        prints.append(hash(tuple(sorted(content))))
    return prints


class MemorizationIndex:
    """Index of every n-bar sequence in the training songs; reports how much generated music copies it."""

    def __init__(self, songs: Sequence[Song], n: int = 2) -> None:
        self.n = n
        self.exact: set = set()
        self.relative: set = set()
        for s in songs:
            for rel, store in ((False, self.exact), (True, self.relative)):
                fp = _bar_fingerprints(s.notes, s.n_bars, rel)
                for i in range(len(fp) - n + 1):
                    window = tuple(fp[i : i + n])
                    if None not in window:
                        store.add(window)

    def score(self, song: Song) -> dict[str, float]:
        """Fraction of the generated song's non-empty n-bar windows that occur in the training set."""
        out = {}
        for rel, store, name in ((False, self.exact, "copied_exact"), (True, self.relative, "copied_transposed")):
            fp = _bar_fingerprints(song.notes, song.n_bars, rel)
            windows = [tuple(fp[i : i + self.n]) for i in range(len(fp) - self.n + 1)]
            windows = [w for w in windows if None not in w]
            out[name] = float(np.mean([w in store for w in windows])) if windows else 0.0
        return out
