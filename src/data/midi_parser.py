"""Pure-Python multi-track MIDI parser and musical attribute extractor using mido."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mido
import numpy as np

# Krumhansl-Schmuckler key profiles (C=0 .. B=11)
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TRACK_NAMES = ("MELODY", "BRIDGE", "PIANO")


@dataclass
class NoteEvent:
    """Single quantized note event in 16th-note grid units."""

    onset_step: int
    duration_step: int
    pitch: int
    velocity: int
    track_id: int  # 0=MELODY, 1=BRIDGE, 2=PIANO


@dataclass
class ParsedSong:
    """Quantized multi-track song with extracted ground-truth musical attributes."""

    song_id: str
    notes: list[NoteEvent]
    tempo_bpm: float
    total_bars: int
    attributes: dict[str, Any]


def _map_track_name(name: str, fallback_idx: int) -> int:
    upper = (name or "").upper()
    if "MELODY" in upper or "VOCAL" in upper or "LEAD" in upper:
        return 0
    if "BRIDGE" in upper or "SECOND" in upper or "COUNTER" in upper:
        return 1
    if "PIANO" in upper or "ACCOMP" in upper or "CHORD" in upper:
        return 2
    return min(fallback_idx, 2)


def estimate_key(notes: list[NoteEvent]) -> tuple[int, str]:
    """Estimate (root_pc, 'major' | 'minor') via Krumhansl-Schmuckler correlation."""
    if not notes:
        return 0, "major"

    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        weight = max(1, n.duration_step) * (1.2 if n.track_id == 0 else 1.0)
        hist[n.pitch % 12] += weight

    if hist.sum() == 0:
        return 0, "major"

    best_corr = -1e9
    best_root = 0
    best_mode = "major"
    for root in range(12):
        maj_rot = np.roll(MAJOR_PROFILE, root)
        min_rot = np.roll(MINOR_PROFILE, root)
        maj_corr = float(np.corrcoef(hist, maj_rot)[0, 1])
        min_corr = float(np.corrcoef(hist, min_rot)[0, 1])
        if maj_corr > best_corr:
            best_corr, best_root, best_mode = maj_corr, root, "major"
        if min_corr > best_corr:
            best_corr, best_root, best_mode = min_corr, root, "minor"
    return best_root, best_mode


def extract_attributes(
    notes: list[NoteEvent],
    tempo_bpm: float,
    total_bars: int,
    emotion_override: str | None = None,
) -> dict[str, Any]:
    """Compute interpretable musical attributes directly from quantized notes."""
    if not notes:
        return {
            "tempo_bpm": tempo_bpm,
            "tempo_bucket": "medium",
            "key_root": 0,
            "key_name": "C",
            "mode": "major",
            "density_bucket": "moderate",
            "velocity_bucket": "moderate",
            "register_bucket": "mid",
            "mood": emotion_override or "calm",
            "notes_per_bar": 0.0,
            "mean_velocity": 64.0,
            "mean_pitch": 60.0,
        }

    key_root, mode = estimate_key(notes)
    notes_per_bar = len(notes) / max(1, total_bars)
    mean_vel = float(np.mean([n.velocity for n in notes]))
    melody_pitches = [n.pitch for n in notes if n.track_id == 0] or [n.pitch for n in notes]
    mean_pitch = float(np.mean(melody_pitches))

    if tempo_bpm < 82:
        tempo_bucket = "slow"
    elif tempo_bpm <= 114:
        tempo_bucket = "medium"
    else:
        tempo_bucket = "fast"

    if notes_per_bar < 10.0:
        density_bucket = "sparse"
    elif notes_per_bar <= 20.0:
        density_bucket = "moderate"
    else:
        density_bucket = "dense"

    if mean_vel < 62.0:
        velocity_bucket = "soft"
    elif mean_vel <= 86.0:
        velocity_bucket = "moderate"
    else:
        velocity_bucket = "energetic"

    if mean_pitch < 58.0:
        register_bucket = "low"
    elif mean_pitch <= 70.0:
        register_bucket = "mid"
    else:
        register_bucket = "high"

    if emotion_override is not None:
        mood = emotion_override
    else:
        # Valence proxy: mode; Arousal proxy: tempo + density + velocity
        arousal_score = (
            (1 if tempo_bucket == "fast" else (-1 if tempo_bucket == "slow" else 0))
            + (1 if density_bucket == "dense" else (-1 if density_bucket == "sparse" else 0))
            + (1 if velocity_bucket == "energetic" else (-1 if velocity_bucket == "soft" else 0))
        )
        high_arousal = arousal_score >= 1
        if mode == "major":
            mood = "happy" if high_arousal else "calm"
        else:
            mood = "tense" if high_arousal else "sad"

    return {
        "tempo_bpm": round(float(tempo_bpm), 2),
        "tempo_bucket": tempo_bucket,
        "key_root": int(key_root),
        "key_name": PITCH_NAMES[key_root],
        "mode": mode,
        "density_bucket": density_bucket,
        "velocity_bucket": velocity_bucket,
        "register_bucket": register_bucket,
        "mood": mood,
        "notes_per_bar": round(float(notes_per_bar), 2),
        "mean_velocity": round(mean_vel, 2),
        "mean_pitch": round(mean_pitch, 2),
    }


def parse_midi_file(
    midi_path: str | Path,
    song_id: str | None = None,
    steps_per_beat: int = 4,
    steps_per_bar: int = 16,
    max_bars: int | None = None,
    emotion_override: str | None = None,
) -> ParsedSong:
    """Parse a MIDI file into quantized 16th-note NoteEvents across up to 3 tracks."""
    path = Path(midi_path)
    mid = mido.MidiFile(path)
    tpb = max(1, mid.ticks_per_beat)
    ticks_per_step = tpb / float(steps_per_beat)

    tempo_us = 500_000  # default 120 BPM
    found_tempo = False
    notes: list[NoteEvent] = []
    non_drum_track_idx = 0

    for track in mid.tracks:
        track_name = track.name or ""
        abs_ticks = 0
        active: dict[tuple[int, int], tuple[int, int]] = {}
        track_notes: list[NoteEvent] = []
        assigned_track_id: int | None = None

        for msg in track:
            abs_ticks += msg.time
            if msg.type == "set_tempo" and not found_tempo:
                tempo_us = msg.tempo
                found_tempo = True
            elif msg.type in ("note_on", "note_off"):
                if getattr(msg, "channel", 0) == 9:
                    continue  # skip percussion channel
                if assigned_track_id is None:
                    assigned_track_id = _map_track_name(track_name, non_drum_track_idx)
                    non_drum_track_idx += 1

                key = (getattr(msg, "channel", 0), msg.note)
                is_note_on = msg.type == "note_on" and msg.velocity > 0
                if is_note_on:
                    active[key] = (abs_ticks, int(msg.velocity))
                else:
                    if key in active:
                        start_tick, vel = active.pop(key)
                        onset_step = int(round(start_tick / ticks_per_step))
                        dur_step = max(1, min(32, int(round((abs_ticks - start_tick) / ticks_per_step))))
                        pitch = int(np.clip(msg.note, 21, 108))
                        if max_bars is None or onset_step < max_bars * steps_per_bar:
                            track_notes.append(
                                NoteEvent(
                                    onset_step=onset_step,
                                    duration_step=dur_step,
                                    pitch=pitch,
                                    velocity=int(np.clip(vel, 1, 127)),
                                    track_id=assigned_track_id,
                                )
                            )
        notes.extend(track_notes)

    notes.sort(key=lambda n: (n.onset_step, n.track_id, n.pitch))
    tempo_bpm = float(np.clip(mido.tempo2bpm(tempo_us), 45.0, 200.0))
    max_step = max((n.onset_step + n.duration_step for n in notes), default=steps_per_bar)
    total_bars = max(1, int(np.ceil(max_step / float(steps_per_bar))))
    attrs = extract_attributes(notes, tempo_bpm, total_bars, emotion_override=emotion_override)

    return ParsedSong(
        song_id=song_id or path.stem,
        notes=notes,
        tempo_bpm=tempo_bpm,
        total_bars=total_bars,
        attributes=attrs,
    )


def write_notes_to_midi(
    notes: list[NoteEvent],
    tempo_bpm: float,
    out_path: str | Path,
    ticks_per_beat: int = 480,
    steps_per_beat: int = 4,
) -> Path:
    """Export quantized multi-track NoteEvents to a standard Type-1 MIDI file."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat, type=1)
    step_ticks = ticks_per_beat // steps_per_beat

    # Meta tempo track
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(40.0, min(210.0, tempo_bpm))), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)

    programs = {0: 0, 1: 48, 2: 0}  # Acoustic Grand Piano, String Ensemble / Pad, Piano
    for track_id, track_name in enumerate(TRACK_NAMES):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=track_name, time=0))
        tr.append(mido.Message("program_change", program=programs[track_id], channel=track_id, time=0))

        events: list[tuple[int, int, mido.Message]] = []
        for n in notes:
            if n.track_id != track_id:
                continue
            on_tick = max(0, n.onset_step * step_ticks)
            off_tick = max(on_tick + step_ticks // 2, (n.onset_step + n.duration_step) * step_ticks)
            events.append(
                (on_tick, 1, mido.Message("note_on", note=int(n.pitch), velocity=int(n.velocity), channel=track_id))
            )
            events.append(
                (off_tick, 0, mido.Message("note_off", note=int(n.pitch), velocity=0, channel=track_id))
            )

        events.sort(key=lambda item: (item[0], item[1]))
        prev_tick = 0
        for tick, _, msg in events:
            delta = max(0, tick - prev_tick)
            tr.append(msg.copy(time=delta))
            prev_tick = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    mid.save(out)
    return out
