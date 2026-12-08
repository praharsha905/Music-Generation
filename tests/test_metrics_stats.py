import math
import random

import numpy as np

from src.data.attributes import Thresholds
from src.data.midi_io import Note, Song
from src.evaluation.metrics import (
    MemorizationIndex,
    forgetting_curve,
    groove_consistency,
    overlapped_area,
    pitch_class_entropy,
    prompt_adherence,
    scale_consistency,
    song_features,
)
from src.evaluation.stats import bootstrap_ci, holm, mann_whitney_u

C_MAJOR = [60, 62, 64, 65, 67, 69, 71]


def _song(pitches, bars=8, per_bar=8, vel=85, bass=None):
    """Melody cycling through ``pitches``; optional tonic bass note per bar to make the key unambiguous."""
    notes = [Note(b * 16 + i * 2, 2, pitches[(b * per_bar + i) % len(pitches)], vel, 0)
             for b in range(bars) for i in range(per_bar)]
    if bass is not None:
        notes += [Note(b * 16, 16, bass, vel, 2) for b in range(bars)]
    return Song("s", sorted(notes, key=lambda n: (n.onset, n.track)), 100.0, bars)


def test_basic_musical_metrics():
    s = _song(C_MAJOR, per_bar=7)                                  # 7 pitches x 8 bars: uniform
    assert scale_consistency(s.notes) == 1.0
    assert math.isclose(pitch_class_entropy(s.notes), math.log2(7), rel_tol=1e-6)
    assert groove_consistency(s.notes, s.n_bars) == 1.0           # same rhythm every bar
    chromatic = _song(list(range(60, 72)))
    assert scale_consistency(chromatic.notes) < 0.8
    assert set(song_features(s)) >= {"pitch_class_entropy", "groove_consistency", "polyphony"}


def test_prompt_adherence_and_forgetting_curve():
    s = _song(C_MAJOR, bars=16, bass=48)                           # tonic bass: clearly C major
    th = Thresholds()
    res = prompt_adherence(s, {"mode": "major", "key": 0, "tempo": "fast"}, th)
    assert res["hits"] == {"mode": 1.0, "key": 1.0, "tempo": 1.0} and res["score"] == 1.0
    assert prompt_adherence(s, {"mode": "minor"}, th)["score"] == 0.0
    curve = forgetting_curve(s, {"mode": "major", "tempo": "slow"}, th)
    assert set(curve) == {"bars_1_4", "bars_5_8", "bars_9_12", "bars_13_16"}
    assert all(v == 1.0 for v in curve.values())                     # tempo excluded (global)


def test_overlapped_area():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 400), rng.normal(0, 1, 400)
    far = rng.normal(8, 1, 400)
    assert overlapped_area(a, b) > 0.85 and overlapped_area(a, far) < 0.05


def test_memorization_index():
    train = [_song(C_MAJOR, bars=8)]
    idx = MemorizationIndex(train, n=2)
    assert idx.score(_song(C_MAJOR, bars=4))["copied_exact"] == 1.0
    up = _song([p + 2 for p in C_MAJOR], bars=4)
    sc = idx.score(up)
    assert sc["copied_exact"] == 0.0 and sc["copied_transposed"] == 1.0
    rnd = random.Random(1)
    novel = Song("n", [Note(b * 16 + rnd.randrange(16), 1, rnd.randrange(40, 90), 80, 2) for b in range(6) for _ in range(5)], 100, 6)
    assert idx.score(novel)["copied_transposed"] == 0.0


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5, float("nan")])
    assert m == 3.0 and lo < 3.0 < hi
    assert bootstrap_ci([]) [0] != bootstrap_ci([])[0]               # NaN for empty input


def test_mann_whitney_against_known_values():
    # Hand-checked: a < b completely -> U = 0, small p; identical -> p = 1
    u, p = mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert u == 0 and p < 0.02
    assert math.isclose(mann_whitney_u([1, 2, 3], [1, 2, 3])[1], 1.0)
    rng = np.random.default_rng(0)
    p_same = mann_whitney_u(rng.normal(0, 1, 200), rng.normal(0, 1, 200))[1]
    p_diff = mann_whitney_u(rng.normal(0, 1, 200), rng.normal(0.5, 1, 200))[1]
    assert p_same > 0.05 and p_diff < 1e-4


def test_holm_correction():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(adj["a"], 0.03) and math.isclose(adj["c"], 0.06) and math.isclose(adj["b"], 0.06)
