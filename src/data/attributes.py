"""Musical attributes for any bar range of a song (used for prompts, training labels and evaluation).

The same functions label training windows and measure generated music, so prompt adherence is
always judged with exactly the definitions the model was trained on.

Attributes (classification targets):
    tempo    slow / medium / fast           from BPM
    key      12 pitch classes + mode        annotated keys when available, else Krumhansl-Schmuckler
    density  sparse / moderate / dense      note onsets per bar (all tracks)
    dynamics soft / moderate / loud         mean velocity
    register low / mid / high               mean MELODY pitch
Mood (happy / calm / sad / tense) is *derived* (mode x arousal) and used only as prompt wording,
never as an independent target, because it carries no information beyond the attributes above.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from src.data.midi_io import Note, Song

PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
TEMPO_CLASSES = ("slow", "medium", "fast")
MODE_CLASSES = ("major", "minor")
DENSITY_CLASSES = ("sparse", "moderate", "dense")
DYNAMICS_CLASSES = ("soft", "moderate", "loud")
REGISTER_CLASSES = ("low", "mid", "high")
MOOD_CLASSES = ("happy", "calm", "sad", "tense")

# Krumhansl-Kessler key profiles, index 0 = tonic.
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Thresholds:
    """Class boundaries (lower, upper) for the bucketed attributes.

    Defaults are tertiles over all 857 4/4 POP909 songs (tempo: per song; others: per 8-bar
    segment; see docs/attribute_stats.json). ``fit_thresholds`` refits them on the training split
    only, so validation/test never influence the label definitions.
    """

    tempo_bpm: tuple[float, float] = (68.0, 84.88)
    onsets_per_bar: tuple[float, float] = (12.5, 16.5)
    mean_velocity: tuple[float, float] = (80.0, 89.39)
    melody_pitch: tuple[float, float] = (67.82, 73.4)

    def to_dict(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Sequence[float]]) -> "Thresholds":
        return cls(**{k: (float(v[0]), float(v[1])) for k, v in d.items()})


def bucket(value: float, bounds: tuple[float, float], classes: Sequence[str]) -> str:
    """Three-way bucketing: value < lo -> classes[0]; lo <= value < hi -> classes[1]; else classes[2]."""
    lo, hi = bounds
    return classes[0] if value < lo else (classes[1] if value < hi else classes[2])


# --------------------------------------------------------------------------- key estimation

def pitch_class_histogram(notes: Sequence[Note]) -> np.ndarray:
    """Duration-weighted pitch-class histogram; melody notes weighted 1.2x."""
    hist = np.zeros(12)
    for n in notes:
        hist[n.pitch % 12] += max(1, n.duration) * (1.2 if n.track == 0 else 1.0)
    return hist


def key_scores(hist: np.ndarray) -> dict[tuple[int, str], float]:
    """Pearson correlation of the histogram with all 24 rotated key profiles."""
    scores: dict[tuple[int, str], float] = {}
    if hist.sum() <= 0 or np.allclose(hist, hist[0]):
        return scores
    for root in range(12):
        scores[(root, "major")] = float(np.corrcoef(hist, np.roll(MAJOR_PROFILE, root))[0, 1])
        scores[(root, "minor")] = float(np.corrcoef(hist, np.roll(MINOR_PROFILE, root))[0, 1])
    return scores


def estimate_key(
    notes: Sequence[Note],
    candidates: Sequence[tuple[int, str]] | None = None,
    fallback: tuple[int, str] = (0, "major"),
) -> tuple[int, str]:
    """Best-correlating key, optionally restricted to ``candidates`` (e.g. a song's annotated keys)."""
    scores = key_scores(pitch_class_histogram(notes))
    if not scores:
        return candidates[0] if candidates else fallback
    pool = [k for k in (candidates or []) if k in scores] or list(scores)
    return max(pool, key=lambda k: scores[k])


# --------------------------------------------------------------------------- attributes

@dataclass
class Attributes:
    """Raw measurements plus their class labels for one bar range."""

    tempo_bpm: float
    key_root: int
    mode: str
    onsets_per_bar: float
    mean_velocity: float
    melody_pitch: float
    tempo: str
    density: str
    dynamics: str
    register: str
    mood: str
    n_bars: int
    n_notes: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def key_name(self) -> str:
        return PITCH_NAMES[self.key_root]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["key_name"] = self.key_name
        return d

    def targets(self) -> dict[str, int]:
        """Integer class ids for the auxiliary prediction heads."""
        return {
            "tempo": TEMPO_CLASSES.index(self.tempo),
            "key": self.key_root,
            "mode": MODE_CLASSES.index(self.mode),
            "density": DENSITY_CLASSES.index(self.density),
            "dynamics": DYNAMICS_CLASSES.index(self.dynamics),
            "register": REGISTER_CLASSES.index(self.register),
        }


def derive_mood(mode: str, tempo: str, density: str, dynamics: str) -> str:
    """Valence from mode, arousal from tempo + density + dynamics (each -1/0/+1)."""
    score = {"slow": -1, "medium": 0, "fast": 1}[tempo]
    score += {"sparse": -1, "moderate": 0, "dense": 1}[density]
    score += {"soft": -1, "moderate": 0, "loud": 1}[dynamics]
    high = score >= 1
    if mode == "major":
        return "happy" if high else "calm"
    return "tense" if high else "sad"


def measure(notes: Sequence[Note], n_bars: int) -> dict[str, float]:
    """Raw (unbucketed) measurements for a list of notes spanning ``n_bars`` bars."""
    n_bars = max(1, n_bars)
    onsets = {(n.onset, n.track) for n in notes}
    melody = [n.pitch for n in notes if n.track == 0] or [n.pitch for n in notes] or [60]
    return {
        "onsets_per_bar": len(onsets) / n_bars,
        "mean_velocity": float(np.mean([n.velocity for n in notes])) if notes else 64.0,
        "melody_pitch": float(np.mean(melody)),
    }


def compute_attributes(
    song: Song,
    start_bar: int = 0,
    end_bar: int | None = None,
    thresholds: Thresholds | None = None,
    candidate_keys: Sequence[tuple[int, str]] | None = None,
) -> Attributes:
    """Attributes for bars ``[start_bar, end_bar)`` of ``song``.

    ``candidate_keys`` defaults to the song's annotated keys (``song.meta['annotated_keys']``);
    the segment's key is the best-fitting candidate, which handles songs that modulate.
    """
    th = thresholds or Thresholds()
    end_bar = song.n_bars if end_bar is None else end_bar
    notes = song.notes_in_bars(start_bar, end_bar)
    n_bars = max(1, end_bar - start_bar)

    if candidate_keys is None:
        ann = song.meta.get("annotated_keys") or []
        candidate_keys = [(int(r), str(m)) for r, m, *_ in ann] or None
    main = song.meta.get("main_key")
    fallback = (int(main[0]), str(main[1])) if main else (0, "major")
    key_root, mode = estimate_key(notes, candidate_keys, fallback)

    raw = measure(notes, n_bars)
    tempo = bucket(song.tempo_bpm, th.tempo_bpm, TEMPO_CLASSES)
    density = bucket(raw["onsets_per_bar"], th.onsets_per_bar, DENSITY_CLASSES)
    dynamics = bucket(raw["mean_velocity"], th.mean_velocity, DYNAMICS_CLASSES)
    register = bucket(raw["melody_pitch"], th.melody_pitch, REGISTER_CLASSES)
    return Attributes(
        tempo_bpm=round(song.tempo_bpm, 2),
        key_root=int(key_root),
        mode=mode,
        onsets_per_bar=round(raw["onsets_per_bar"], 3),
        mean_velocity=round(raw["mean_velocity"], 2),
        melody_pitch=round(raw["melody_pitch"], 2),
        tempo=tempo,
        density=density,
        dynamics=dynamics,
        register=register,
        mood=derive_mood(mode, tempo, density, dynamics),
        n_bars=n_bars,
        n_notes=len(notes),
    )


def segment_bars(n_bars: int, segment_len: int = 8, min_len: int = 4) -> list[tuple[int, int]]:
    """Consecutive non-overlapping bar ranges; a short tail (< min_len) is merged into the last one."""
    ranges = [(s, min(s + segment_len, n_bars)) for s in range(0, n_bars, segment_len)]
    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < min_len:
        last = ranges.pop()
        ranges[-1] = (ranges[-1][0], last[1])
    return ranges


def fit_thresholds(values: dict[str, Sequence[float]]) -> Thresholds:
    """Tertile boundaries from training-split measurements (keys = Thresholds field names).

    Attributes missing from ``values`` keep their default boundaries.
    """
    bounds = asdict(Thresholds())
    for name, vals in values.items():
        if name not in bounds:
            raise KeyError(f"Unknown threshold name: {name}")
        lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [1 / 3, 2 / 3])
        bounds[name] = (round(float(lo), 2), round(float(hi), 2))
    return Thresholds(**bounds)


def transpose_attributes(attrs: Attributes, semitones: int, thresholds: Thresholds | None = None) -> Attributes:
    """Attributes after transposing the music by ``semitones``.

    The key root and melody pitch move, so the register label is re-bucketed (v1 forgot this).
    """
    from dataclasses import replace

    th = thresholds or Thresholds()
    pitch = round(attrs.melody_pitch + semitones, 2)
    return replace(
        attrs,
        key_root=(attrs.key_root + semitones) % 12,
        melody_pitch=pitch,
        register=bucket(pitch, th.melody_pitch, REGISTER_CLASSES),
    )
