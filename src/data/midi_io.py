"""Beat-aligned MIDI parsing and writing.

Notes are quantized on a 16th-note grid *relative to annotated beats* when beat times are
available (POP909), so bar lines follow the song's real downbeats instead of tick 0.
Without annotations (e.g. Lakh later), the tick grid (ticks_per_beat) is used.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import mido
import numpy as np

TRACK_NAMES = ("MELODY", "BRIDGE", "PIANO")
PITCH_MIN, PITCH_MAX = 21, 108          # piano range
MAX_DURATION_STEPS = 64                 # 4 bars of 16ths; tokenizers may clip further


@dataclass
class Note:
    """A quantized note. ``onset``/``duration`` are in 16th-note steps from bar 0."""

    onset: int
    duration: int
    pitch: int
    velocity: int
    track: int  # 0=MELODY, 1=BRIDGE, 2=PIANO


@dataclass
class Song:
    """A parsed, bar-aligned song. Bar ``b`` covers steps ``[b*steps_per_bar, (b+1)*steps_per_bar)``."""

    song_id: str
    notes: list[Note]
    tempo_bpm: float
    n_bars: int
    steps_per_beat: int = 4
    beats_per_bar: int = 4
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def steps_per_bar(self) -> int:
        return self.steps_per_beat * self.beats_per_bar

    def notes_in_bars(self, start_bar: int, end_bar: int) -> list[Note]:
        lo, hi = start_bar * self.steps_per_bar, end_bar * self.steps_per_bar
        return [n for n in self.notes if lo <= n.onset < hi]


# --------------------------------------------------------------------------- helpers

def map_track_name(name: str, fallback_index: int) -> int:
    upper = (name or "").upper()
    if any(k in upper for k in ("MELODY", "VOCAL", "LEAD")):
        return 0
    if any(k in upper for k in ("BRIDGE", "SECOND", "COUNTER")):
        return 1
    if any(k in upper for k in ("PIANO", "ACCOMP", "CHORD")):
        return 2
    return min(fallback_index, 2)


def _tempo_map(mid: mido.MidiFile) -> list[tuple[int, int]]:
    """Sorted (tick, microseconds_per_beat) changes from all tracks; default 120 BPM."""
    changes: dict[int, int] = {0: 500_000}
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                changes[tick] = msg.tempo
    return sorted(changes.items())


def ticks_to_seconds(ticks: np.ndarray, tempo_map: list[tuple[int, int]], tpb: int) -> np.ndarray:
    """Convert absolute ticks to seconds using a piecewise-constant tempo map."""
    ticks = np.asarray(ticks, dtype=np.float64)
    map_ticks = np.array([t for t, _ in tempo_map], dtype=np.float64)
    tempos = np.array([us for _, us in tempo_map], dtype=np.float64)
    sec_per_tick = tempos / 1e6 / tpb
    seg_secs = np.concatenate([[0.0], np.cumsum(np.diff(map_ticks) * sec_per_tick[:-1])])
    idx = np.searchsorted(map_ticks, ticks, side="right") - 1
    return seg_secs[idx] + (ticks - map_ticks[idx]) * sec_per_tick[idx]


def seconds_to_beats(seconds: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """Fractional beat index for each time, by linear interpolation over annotated beats.

    Times before the first / after the last beat are extrapolated with the edge beat length.
    """
    seconds = np.asarray(seconds, dtype=np.float64)
    bt = np.asarray(beat_times, dtype=np.float64)
    idx = np.arange(len(bt), dtype=np.float64)
    out = np.interp(seconds, bt, idx)
    first_len = bt[1] - bt[0]
    last_len = bt[-1] - bt[-2]
    out = np.where(seconds < bt[0], (seconds - bt[0]) / first_len, out)
    out = np.where(seconds > bt[-1], idx[-1] + (seconds - bt[-1]) / last_len, out)
    return out


@dataclass
class _RawNote:
    start_tick: int
    end_tick: int
    pitch: int
    velocity: int
    track: int


def _read_raw_notes(mid: mido.MidiFile) -> list[_RawNote]:
    """Pair note-on/off messages (FIFO per channel+pitch, so re-struck notes are kept)."""
    notes: list[_RawNote] = []
    track_counter = 0
    for track in mid.tracks:
        track_id: int | None = None
        active: dict[tuple[int, int], deque] = defaultdict(deque)
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type not in ("note_on", "note_off") or msg.channel == 9:  # skip drums
                continue
            if track_id is None:
                track_id = map_track_name(track.name, track_counter)
                track_counter += 1
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity > 0:
                active[key].append((tick, msg.velocity))
            elif active[key]:
                start, vel = active[key].popleft()
                if tick > start:
                    notes.append(_RawNote(start, tick, msg.note, vel, track_id))
    return notes


# --------------------------------------------------------------------------- parse

def parse_midi(
    path: str | Path,
    song_id: str | None = None,
    beat_times: Sequence[float] | None = None,
    downbeat_flags: Sequence[bool] | None = None,
    steps_per_beat: int = 4,
    beats_per_bar: int = 4,
    max_bars: int | None = None,
) -> Song:
    """Parse a MIDI file into a bar-aligned :class:`Song`.

    With ``beat_times``/``downbeat_flags`` (seconds, from annotations) notes are placed on the
    annotated beat grid and bar 0 starts at the first annotated downbeat (shifted back by whole
    bars if there is a pickup). Otherwise the MIDI tick grid is used with bar 0 at tick 0.
    """
    path = Path(path)
    mid = mido.MidiFile(path)
    tpb = max(1, mid.ticks_per_beat)
    raw = _read_raw_notes(mid)
    meta: dict[str, Any] = {"source": str(path.name), "aligned_to_annotations": beat_times is not None}

    if not raw:
        return Song(song_id or path.stem, [], 120.0, 0, steps_per_beat, beats_per_bar, meta)

    starts = np.array([n.start_tick for n in raw])
    ends = np.array([n.end_tick for n in raw])

    if beat_times is not None and len(beat_times) >= 2:
        bt = np.asarray(beat_times, dtype=np.float64)
        tmap = _tempo_map(mid)
        on_beats = seconds_to_beats(ticks_to_seconds(starts, tmap, tpb), bt)
        off_beats = seconds_to_beats(ticks_to_seconds(ends, tmap, tpb), bt)
        first_down = 0
        if downbeat_flags is not None:
            flagged = np.flatnonzero(np.asarray(downbeat_flags, dtype=bool))
            if len(flagged):
                first_down = int(flagged[0])
        on_beats = on_beats - first_down
        off_beats = off_beats - first_down
        tempo_bpm = float(60.0 / np.median(np.diff(bt)))
    else:
        on_beats = starts / tpb
        off_beats = ends / tpb
        tmap = _tempo_map(mid)
        first_tick = int(starts.min())
        tempo_us = [us for t, us in tmap if t <= first_tick][-1]  # tempo in effect at the first note
        tempo_bpm = float(mido.tempo2bpm(tempo_us))

    on_steps = np.rint(on_beats * steps_per_beat).astype(int)
    off_steps = np.rint(off_beats * steps_per_beat).astype(int)

    # Pickup handling: shift by whole bars so the earliest note is at step >= 0.
    steps_per_bar = steps_per_beat * beats_per_bar
    min_on = int(on_steps.min())
    shift_bars = int(np.ceil(-min_on / steps_per_bar)) if min_on < 0 else 0
    on_steps += shift_bars * steps_per_bar
    off_steps += shift_bars * steps_per_bar
    meta["pickup_bars"] = shift_bars
    meta["quantization_error_beats"] = float(np.mean(np.abs(on_beats * steps_per_beat - np.rint(on_beats * steps_per_beat))) / steps_per_beat)

    notes: list[Note] = []
    for n, on, off in zip(raw, on_steps, off_steps):
        if max_bars is not None and on >= max_bars * steps_per_bar:
            continue
        notes.append(
            Note(
                onset=int(on),
                duration=int(np.clip(off - on, 1, MAX_DURATION_STEPS)),
                pitch=int(np.clip(n.pitch, PITCH_MIN, PITCH_MAX)),
                velocity=int(np.clip(n.velocity, 1, 127)),
                track=n.track,
            )
        )

    # Drop exact duplicates created by quantization (same onset/pitch/track).
    seen: set[tuple[int, int, int]] = set()
    unique: list[Note] = []
    for n in sorted(notes, key=lambda x: (x.onset, x.track, x.pitch, -x.duration)):
        key = (n.onset, n.pitch, n.track)
        if key not in seen:
            seen.add(key)
            unique.append(n)
    meta["duplicates_removed"] = len(notes) - len(unique)

    last_step = max((n.onset + 1 for n in unique), default=1)
    n_bars = int(np.ceil(last_step / steps_per_bar))
    return Song(song_id or path.stem, unique, round(tempo_bpm, 2), n_bars, steps_per_beat, beats_per_bar, meta)


# --------------------------------------------------------------------------- write

def write_midi(
    notes: Sequence[Note],
    tempo_bpm: float,
    out_path: str | Path,
    ticks_per_beat: int = 480,
    steps_per_beat: int = 4,
    programs: Sequence[int] = (0, 0, 0),
) -> Path:
    """Write notes to a type-1 MIDI file: a tempo track plus MELODY/BRIDGE/PIANO tracks."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat, type=1)
    step_ticks = ticks_per_beat // steps_per_beat

    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(float(np.clip(tempo_bpm, 30, 240))), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)

    for track_id, name in enumerate(TRACK_NAMES):
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", program=programs[track_id], channel=track_id, time=0))
        events: list[tuple[int, int, mido.Message]] = []
        for n in notes:
            if n.track != track_id:
                continue
            on = n.onset * step_ticks
            off = (n.onset + max(1, n.duration)) * step_ticks
            events.append((on, 1, mido.Message("note_on", note=n.pitch, velocity=n.velocity, channel=track_id)))
            events.append((off, 0, mido.Message("note_off", note=n.pitch, velocity=0, channel=track_id)))
        events.sort(key=lambda e: (e[0], e[1]))  # note_off before note_on at the same tick
        prev = 0
        for tick, _, msg in events:
            tr.append(msg.copy(time=tick - prev))
            prev = tick
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    mid.save(out)
    return out
