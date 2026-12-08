from pathlib import Path

import mido
import numpy as np

from src.data.midi_io import Note, parse_midi, seconds_to_beats, ticks_to_seconds, write_midi


def test_write_parse_roundtrip(tmp_path: Path):
    notes = [Note(0, 4, 60, 80, 0), Note(4, 8, 64, 70, 1), Note(16, 16, 48, 90, 2), Note(17, 2, 67, 60, 0)]
    path = write_midi(notes, 100.0, tmp_path / "x.mid")
    song = parse_midi(path)
    got = sorted((n.onset, n.duration, n.pitch, n.velocity, n.track) for n in song.notes)
    want = sorted((n.onset, n.duration, n.pitch, n.velocity, n.track) for n in notes)
    assert got == want
    assert song.n_bars == 2 and abs(song.tempo_bpm - 100.0) < 0.5


def test_restruck_note_is_kept(tmp_path: Path):
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="MELODY"))
    # same pitch struck twice before the first note-off (overlapping) -> two notes, FIFO pairing
    tr.append(mido.Message("note_on", note=60, velocity=80, time=0))
    tr.append(mido.Message("note_on", note=60, velocity=70, time=240))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=240))
    tr.append(mido.Message("note_off", note=60, velocity=0, time=240))
    mid.tracks.append(tr)
    mid.save(tmp_path / "r.mid")
    song = parse_midi(tmp_path / "r.mid")
    assert len(song.notes) == 2


def test_ticks_to_seconds_with_tempo_change():
    tmap = [(0, 500_000), (480, 1_000_000)]  # 120 bpm, then 60 bpm after one beat
    secs = ticks_to_seconds(np.array([0, 480, 960]), tmap, 480)
    assert np.allclose(secs, [0.0, 0.5, 1.5])


def test_seconds_to_beats_interpolates_and_extrapolates():
    bt = np.array([1.0, 2.0, 3.0])
    assert np.allclose(seconds_to_beats(np.array([0.5, 1.5, 3.5]), bt), [-0.5, 0.5, 2.5])


def test_annotation_alignment_and_pickup(tmp_path: Path):
    # 120 bpm (0.5 s/beat). Annotated beats at 0.25, 0.75, 1.25 ...; the first DOWNbeat is the
    # 2nd beat (0.75 s). A note at 0.25 s is a 1-beat pickup -> one pickup bar is inserted.
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="MELODY"))
    tr.append(mido.Message("note_on", note=60, velocity=80, time=240))   # 0.25 s
    tr.append(mido.Message("note_off", note=60, velocity=0, time=480))   # 0.75 s
    tr.append(mido.Message("note_on", note=62, velocity=80, time=0))     # 0.75 s = downbeat
    tr.append(mido.Message("note_off", note=62, velocity=0, time=480))
    mid.tracks.append(tr)
    mid.save(tmp_path / "a.mid")
    beat_times = [0.25 + 0.5 * i for i in range(10)]
    downbeats = [i % 4 == 1 for i in range(10)]
    song = parse_midi(tmp_path / "a.mid", beat_times=beat_times, downbeat_flags=downbeats)
    assert song.meta["pickup_bars"] == 1
    onsets = [n.onset for n in song.notes]
    assert onsets == [12, 16]         # pickup on beat 4 of bar 0; downbeat note opens bar 1
    assert song.meta["quantization_error_beats"] < 1e-6
