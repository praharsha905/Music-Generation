from src.data.attributes import (
    Thresholds,
    bucket,
    compute_attributes,
    derive_mood,
    estimate_key,
    fit_thresholds,
    segment_bars,
    transpose_attributes,
)
from src.data.midi_io import Note, Song

C_MAJOR = [60, 62, 64, 65, 67, 69, 71, 72]
A_MINOR_HARMONIC = [57, 59, 60, 62, 64, 65, 68, 69]


def _scale_song(pitches, bars=8, velocity=85, per_bar=8):
    notes = []
    for b in range(bars):
        for i in range(per_bar):
            p = pitches[(b * per_bar + i) % len(pitches)]
            notes.append(Note(b * 16 + i * 2, 2, p, velocity, 0))
            if i % 4 == 0:  # tonic chord support in the accompaniment
                notes.append(Note(b * 16 + i * 2, 8, pitches[0] - 12, velocity, 2))
    return Song("t", notes, 100.0, bars)


def test_estimate_key_major_and_minor():
    assert estimate_key(_scale_song(C_MAJOR).notes) == (0, "major")
    assert estimate_key(_scale_song(A_MINOR_HARMONIC).notes) == (9, "minor")


def test_estimate_key_respects_candidates():
    notes = _scale_song(C_MAJOR).notes
    assert estimate_key(notes, candidates=[(7, "major"), (2, "minor")]) in {(7, "major"), (2, "minor")}
    assert estimate_key([], candidates=None, fallback=(5, "minor")) == (5, "minor")


def test_bucket_edges():
    assert [bucket(v, (1.0, 2.0), "abc") for v in (0.9, 1.0, 1.9, 2.0)] == ["a", "b", "b", "c"]


def test_segment_bars_merges_short_tail():
    assert segment_bars(18, 8, 4) == [(0, 8), (8, 18)]
    assert segment_bars(20, 8, 4) == [(0, 8), (8, 16), (16, 20)]


def test_compute_attributes_on_window():
    song = _scale_song(C_MAJOR, bars=8)
    th = Thresholds()
    a = compute_attributes(song, 0, 4, thresholds=th)
    assert (a.key_root, a.mode) == (0, "major")
    assert a.n_bars == 4 and a.onsets_per_bar == 10.0  # 8 melody + 2 accompaniment onsets per bar
    assert a.tempo == "fast" and a.density == "sparse"
    assert set(a.targets()) == {"tempo", "key", "mode", "density", "dynamics", "register"}


def test_transpose_rebuckets_register():
    th = Thresholds(melody_pitch=(60.0, 70.0))
    a = compute_attributes(_scale_song(C_MAJOR), thresholds=th)  # melody mean ~66 -> mid
    assert a.register == "mid"
    up = transpose_attributes(a, 6, th)
    assert up.key_root == 6 and up.register == "high"


def test_fit_thresholds_tertiles():
    th = fit_thresholds({"mean_velocity": list(range(1, 100))})
    lo, hi = th.mean_velocity
    assert 33 <= lo <= 34 and 66 <= hi <= 67
    assert th.tempo_bpm == Thresholds().tempo_bpm  # untouched attributes keep defaults


def test_derive_mood():
    assert derive_mood("major", "fast", "dense", "loud") == "happy"
    assert derive_mood("minor", "slow", "sparse", "soft") == "sad"
    assert derive_mood("minor", "fast", "moderate", "moderate") == "tense"
    assert derive_mood("major", "medium", "moderate", "moderate") == "calm"
