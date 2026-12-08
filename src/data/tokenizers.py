"""Tokenizers for bar-aligned multi-track notes.

Three serializations of exactly the same quantized notes:

* ``CPREMITokenizer``  (M2-M5) - compound tokens, one row per event with 6 slots
  ``[family, metric, track, pitch, duration, velocity]``. ``metric`` is the 16th-note position for
  NOTE rows and the tempo bin for the TEMPO row. One NOTE row = one whole note.
* ``RemiFlatTokenizer`` (ablation) - the same events, one slot per token
  (Bar, Position, Track, Pitch, Duration, Velocity). Isolates the effect of compounding.
* ``MidiLikeTokenizer`` (M1) - classic performance-style events (NOTE_ON / NOTE_OFF / TIME_SHIFT /
  VELOCITY) with no explicit bar or position: the metric grid is implicit, which is the source of
  the "metric drift" problem studied in the paper.

All tokenizers share the same quantization (tempo, duration and velocity bins), so decoding any of
them returns identical notes. ``normalize_notes`` applies that quantization up front; round trips
are exact on normalized notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.data.midi_io import PITCH_MAX, PITCH_MIN, Note

STEPS_PER_BAR = 16
N_TRACKS = 3
N_PITCHES = PITCH_MAX - PITCH_MIN + 1                      # 88
TEMPO_BINS = np.arange(40, 205, 5, dtype=np.float64)      # 40..200 BPM, 33 bins
DURATION_BINS = np.array(list(range(1, 17)) + [20, 24, 28, 32, 40, 48, 56, 64])  # in 16th steps
N_VELOCITY_BINS = 16                                       # bins of width 8 over 1..127


# --------------------------------------------------------------------------- shared quantization

def tempo_to_bin(bpm: float) -> int:
    return int(np.argmin(np.abs(TEMPO_BINS - bpm)))


def bin_to_tempo(b: int) -> float:
    return float(TEMPO_BINS[int(np.clip(b, 0, len(TEMPO_BINS) - 1))])


def duration_to_bin(steps: int) -> int:
    return int(np.argmin(np.abs(DURATION_BINS - steps)))  # ties -> shorter bin


def bin_to_duration(b: int) -> int:
    return int(DURATION_BINS[int(np.clip(b, 0, len(DURATION_BINS) - 1))])


def velocity_to_bin(v: int) -> int:
    return int(np.clip((int(v) - 1) // 8, 0, N_VELOCITY_BINS - 1))


def bin_to_velocity(b: int) -> int:
    return int(np.clip(int(b) * 8 + 5, 1, 127))


def normalize_notes(notes: Sequence[Note]) -> list[Note]:
    """Quantize durations/velocities to the shared bins, sort, remove duplicates and make
    same-track same-pitch notes non-overlapping (an earlier note ends where the next one starts)."""
    out: list[Note] = []
    for n in notes:
        if not (PITCH_MIN <= n.pitch <= PITCH_MAX) or n.onset < 0:
            continue
        out.append(
            Note(
                onset=int(n.onset),
                duration=bin_to_duration(duration_to_bin(max(1, n.duration))),
                pitch=int(n.pitch),
                velocity=bin_to_velocity(velocity_to_bin(n.velocity)),
                track=int(n.track),
            )
        )
    out.sort(key=lambda n: (n.onset, n.track, n.pitch))
    dedup: list[Note] = []
    seen: set[tuple[int, int, int]] = set()
    for n in out:
        key = (n.onset, n.track, n.pitch)
        if key not in seen:
            seen.add(key)
            dedup.append(n)
    # Trim overlaps between consecutive notes of the same (track, pitch).
    last: dict[tuple[int, int], int] = {}
    for i, n in enumerate(dedup):
        key = (n.track, n.pitch)
        if key in last:
            prev = dedup[last[key]]
            if prev.onset + prev.duration > n.onset:
                gap = n.onset - prev.onset
                prev.duration = bin_to_duration(duration_to_bin(gap))
                if prev.onset + prev.duration > n.onset:  # bin rounded up past the next onset
                    smaller = DURATION_BINS[DURATION_BINS <= gap]
                    prev.duration = int(smaller[-1])
        last[key] = i
    return dedup


@dataclass
class Encoded:
    """Token array plus, for every token, the bar it belongs to (used for bar-aligned windows)."""

    tokens: np.ndarray        # (T, 6) int for CP-REMI+, (T,) int for flat tokenizers
    bar_index: np.ndarray     # (T,) int; -1 for BOS/TEMPO, n_bars for EOS


# --------------------------------------------------------------------------- CP-REMI+

class CPREMITokenizer:
    """Compound tokens: ``[family, metric, track, pitch, duration, velocity]``; 0 = unused slot."""

    PAD, BOS, EOS, TEMPO, BAR, NOTE = range(6)
    FAMILY_NAMES = ("PAD", "BOS", "EOS", "TEMPO", "BAR", "NOTE")
    SLOT_NAMES = ("family", "metric", "track", "pitch", "duration", "velocity")
    # Which slots carry information for each family (the loss ignores the others).
    ACTIVE_SLOTS = {
        PAD: (),
        BOS: (0,),
        EOS: (0,),
        TEMPO: (0, 1),
        BAR: (0,),
        NOTE: (0, 1, 2, 3, 4, 5),
    }

    def __init__(self) -> None:
        self.vocab_sizes = (
            6,
            max(STEPS_PER_BAR, len(TEMPO_BINS)) + 1,
            N_TRACKS + 1,
            N_PITCHES + 1,
            len(DURATION_BINS) + 1,
            N_VELOCITY_BINS + 1,
        )
        self.n_slots = 6

    def encode(self, notes: Sequence[Note], tempo_bpm: float, n_bars: int | None = None) -> Encoded:
        notes = normalize_notes(notes)
        last_bar = max((n.onset // STEPS_PER_BAR for n in notes), default=-1)
        n_bars = max(n_bars or 0, last_bar + 1)
        rows = [[self.BOS, 0, 0, 0, 0, 0], [self.TEMPO, tempo_to_bin(tempo_bpm) + 1, 0, 0, 0, 0]]
        bars = [-1, -1]
        i = 0
        for bar in range(n_bars):
            rows.append([self.BAR, 0, 0, 0, 0, 0])
            bars.append(bar)
            while i < len(notes) and notes[i].onset // STEPS_PER_BAR == bar:
                n = notes[i]
                rows.append(
                    [
                        self.NOTE,
                        n.onset % STEPS_PER_BAR + 1,
                        n.track + 1,
                        n.pitch - PITCH_MIN + 1,
                        duration_to_bin(n.duration) + 1,
                        velocity_to_bin(n.velocity) + 1,
                    ]
                )
                bars.append(bar)
                i += 1
        rows.append([self.EOS, 0, 0, 0, 0, 0])
        bars.append(n_bars)
        return Encoded(np.asarray(rows, dtype=np.int16), np.asarray(bars, dtype=np.int32))

    def decode(self, tokens: np.ndarray) -> tuple[list[Note], float]:
        """Lenient decoding: malformed rows are skipped, so partial generations still decode."""
        notes: list[Note] = []
        tempo = 120.0
        bar = -1
        for row in np.asarray(tokens):
            fam = int(row[0])
            if fam == self.TEMPO and row[1] > 0:
                tempo = bin_to_tempo(int(row[1]) - 1)
            elif fam == self.BAR:
                bar += 1
            elif fam == self.NOTE and bar >= 0 and min(row[1:]) > 0:
                pos = int(row[1]) - 1
                if pos >= STEPS_PER_BAR or row[2] > N_TRACKS:
                    continue
                notes.append(
                    Note(
                        onset=bar * STEPS_PER_BAR + pos,
                        duration=bin_to_duration(int(row[4]) - 1),
                        pitch=int(row[3]) - 1 + PITCH_MIN,
                        velocity=bin_to_velocity(int(row[5]) - 1),
                        track=int(row[2]) - 1,
                    )
                )
            elif fam == self.EOS:
                break
        return notes, tempo

    def pitch_range(self, tokens: np.ndarray) -> tuple[int, int] | None:
        """(min, max) MIDI pitch of NOTE rows, or None if there are no notes."""
        t = np.asarray(tokens)
        p = t[t[:, 0] == self.NOTE, 3]
        if len(p) == 0:
            return None
        return int(p.min()) - 1 + PITCH_MIN, int(p.max()) - 1 + PITCH_MIN

    def transpose(self, tokens: np.ndarray, semitones: int) -> np.ndarray:
        """Shift every NOTE pitch; caller must keep the result in range (see ``pitch_range``)."""
        out = np.array(tokens, copy=True)
        mask = out[:, 0] == self.NOTE
        out[mask, 3] = out[mask, 3] + semitones
        if mask.any() and (out[mask, 3].min() < 1 or out[mask, 3].max() > N_PITCHES):
            raise ValueError(f"Transposition by {semitones} leaves the piano range")
        return out


# --------------------------------------------------------------------------- flat REMI

class _FlatVocab:
    """Helper that lays out named token groups in one contiguous integer vocabulary."""

    def __init__(self, groups: Sequence[tuple[str, int]]) -> None:
        self.offsets: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        cursor = 0
        for name, size in groups:
            self.offsets[name] = cursor
            self.sizes[name] = size
            cursor += size
        self.size = cursor

    def tok(self, group: str, value: int = 0) -> int:
        if not 0 <= value < self.sizes[group]:
            raise ValueError(f"{group} value {value} out of range {self.sizes[group]}")
        return self.offsets[group] + value

    def group_of(self, token: int) -> tuple[str, int]:
        for name, off in self.offsets.items():
            if off <= token < off + self.sizes[name]:
                return name, token - off
        raise ValueError(f"Unknown token {token}")


class RemiFlatTokenizer:
    """REMI-style flat tokens: Bar, Position, Track, Pitch, Duration, Velocity (one per token)."""

    def __init__(self) -> None:
        self.vocab = _FlatVocab(
            [
                ("PAD", 1), ("BOS", 1), ("EOS", 1), ("TEMPO", len(TEMPO_BINS)), ("BAR", 1),
                ("POS", STEPS_PER_BAR), ("TRACK", N_TRACKS), ("PITCH", N_PITCHES),
                ("DUR", len(DURATION_BINS)), ("VEL", N_VELOCITY_BINS),
            ]
        )
        self.vocab_size = self.vocab.size
        self.pad_id = self.vocab.tok("PAD")

    def encode(self, notes: Sequence[Note], tempo_bpm: float, n_bars: int | None = None) -> Encoded:
        v = self.vocab
        notes = normalize_notes(notes)
        last_bar = max((n.onset // STEPS_PER_BAR for n in notes), default=-1)
        n_bars = max(n_bars or 0, last_bar + 1)
        toks = [v.tok("BOS"), v.tok("TEMPO", tempo_to_bin(tempo_bpm))]
        bars = [-1, -1]
        i = 0
        for bar in range(n_bars):
            toks.append(v.tok("BAR"))
            bars.append(bar)
            prev_pos = -1
            while i < len(notes) and notes[i].onset // STEPS_PER_BAR == bar:
                n = notes[i]
                pos = n.onset % STEPS_PER_BAR
                group = []
                if pos != prev_pos:  # REMI writes a Position only when it changes
                    group.append(v.tok("POS", pos))
                    prev_pos = pos
                group += [
                    v.tok("TRACK", n.track), v.tok("PITCH", n.pitch - PITCH_MIN),
                    v.tok("DUR", duration_to_bin(n.duration)), v.tok("VEL", velocity_to_bin(n.velocity)),
                ]
                toks += group
                bars += [bar] * len(group)
                i += 1
        toks.append(v.tok("EOS"))
        bars.append(n_bars)
        return Encoded(np.asarray(toks, dtype=np.int16), np.asarray(bars, dtype=np.int32))

    def decode(self, tokens: Sequence[int]) -> tuple[list[Note], float]:
        v = self.vocab
        notes: list[Note] = []
        tempo, bar, pos = 120.0, -1, 0
        pending: dict[str, int] = {}
        for t in tokens:
            name, val = v.group_of(int(t))
            if name == "EOS":
                break
            if name == "TEMPO":
                tempo = bin_to_tempo(val)
            elif name == "BAR":
                bar, pos, pending = bar + 1, 0, {}
            elif name == "POS":
                pos, pending = val, {}
            elif name in ("TRACK", "PITCH", "DUR", "VEL") and bar >= 0:
                if name == "TRACK":
                    pending = {}
                pending[name] = val
                if len(pending) == 4:
                    notes.append(
                        Note(bar * STEPS_PER_BAR + pos, bin_to_duration(pending["DUR"]),
                             pending["PITCH"] + PITCH_MIN, bin_to_velocity(pending["VEL"]), pending["TRACK"])
                    )
                    pending = {}
        return notes, tempo

    def transpose(self, tokens: np.ndarray, semitones: int) -> np.ndarray:
        out = np.array(tokens, copy=True).astype(np.int32)
        lo = self.vocab.offsets["PITCH"]
        mask = (out >= lo) & (out < lo + N_PITCHES)
        out[mask] += semitones
        if mask.any() and (out[mask].min() < lo or out[mask].max() >= lo + N_PITCHES):
            raise ValueError(f"Transposition by {semitones} leaves the piano range")
        return out.astype(np.int16)


# --------------------------------------------------------------------------- MIDI-like (M1)

class MidiLikeTokenizer:
    """Performance-style events: NOTE_ON(track,pitch), NOTE_OFF(track,pitch), TIME_SHIFT(1..16),
    VELOCITY (emitted when it changes). No bar or position tokens."""

    MAX_SHIFT = STEPS_PER_BAR

    def __init__(self) -> None:
        self.vocab = _FlatVocab(
            [
                ("PAD", 1), ("BOS", 1), ("EOS", 1), ("TEMPO", len(TEMPO_BINS)),
                ("SHIFT", self.MAX_SHIFT), ("VEL", N_VELOCITY_BINS),
                ("ON", N_TRACKS * N_PITCHES), ("OFF", N_TRACKS * N_PITCHES),
            ]
        )
        self.vocab_size = self.vocab.size
        self.pad_id = self.vocab.tok("PAD")

    def encode(self, notes: Sequence[Note], tempo_bpm: float, n_bars: int | None = None) -> Encoded:
        v = self.vocab
        notes = normalize_notes(notes)
        # (time, order, track*N_PITCHES+pitch, velocity_bin); order 0 = note-off, sorted before ons
        events: list[tuple[int, int, int, int]] = []
        for n in notes:
            tp = n.track * N_PITCHES + (n.pitch - PITCH_MIN)
            events.append((n.onset + n.duration, 0, tp, -1))
            events.append((n.onset, 1, tp, velocity_to_bin(n.velocity)))
        events.sort()
        toks = [v.tok("BOS"), v.tok("TEMPO", tempo_to_bin(tempo_bpm))]
        bars = [-1, -1]
        now, cur_vel = 0, -1
        for time, order, tp, vel in events:
            while time > now:
                step = min(self.MAX_SHIFT, time - now)
                toks.append(v.tok("SHIFT", step - 1))
                now += step
                bars.append((now - 1) // STEPS_PER_BAR)
            bar = now // STEPS_PER_BAR
            if order == 1:
                if vel != cur_vel:
                    toks.append(v.tok("VEL", vel))
                    bars.append(bar)
                    cur_vel = vel
                toks.append(v.tok("ON", tp))
            else:
                toks.append(v.tok("OFF", tp))
            bars.append(bar)
        toks.append(v.tok("EOS"))
        last_bar = max((n.onset // STEPS_PER_BAR for n in notes), default=-1)
        bars.append(max(n_bars or 0, last_bar + 1))
        return Encoded(np.asarray(toks, dtype=np.int16), np.asarray(bars, dtype=np.int32))

    def decode(self, tokens: Sequence[int]) -> tuple[list[Note], float]:
        v = self.vocab
        notes: list[Note] = []
        tempo, now, vel = 120.0, 0, bin_to_velocity(10)
        open_notes: dict[int, list[tuple[int, int]]] = {}
        for t in tokens:
            name, val = v.group_of(int(t))
            if name == "EOS":
                break
            if name == "TEMPO":
                tempo = bin_to_tempo(val)
            elif name == "SHIFT":
                now += val + 1
            elif name == "VEL":
                vel = bin_to_velocity(val)
            elif name == "ON":
                open_notes.setdefault(val, []).append((now, vel))
            elif name == "OFF" and open_notes.get(val):
                start, nv = open_notes[val].pop(0)
                if now > start:
                    track, p = divmod(val, N_PITCHES)
                    notes.append(Note(start, bin_to_duration(duration_to_bin(now - start)), p + PITCH_MIN, nv, track))
        # Notes never switched off get a default one-beat duration.
        for val, starts in open_notes.items():
            track, p = divmod(val, N_PITCHES)
            for start, nv in starts:
                notes.append(Note(start, 4, p + PITCH_MIN, nv, track))
        notes.sort(key=lambda n: (n.onset, n.track, n.pitch))
        return notes, tempo

    def transpose(self, tokens: np.ndarray, semitones: int) -> np.ndarray:
        out = np.array(tokens, copy=True).astype(np.int32)
        for group in ("ON", "OFF"):
            lo = self.vocab.offsets[group]
            mask = (out >= lo) & (out < lo + N_TRACKS * N_PITCHES)
            if not mask.any():
                continue
            track, p = np.divmod(out[mask] - lo, N_PITCHES)
            p = p + semitones
            if p.min() < 0 or p.max() >= N_PITCHES:
                raise ValueError(f"Transposition by {semitones} leaves the piano range")
            out[mask] = lo + track * N_PITCHES + p
        return out.astype(np.int16)


TOKENIZERS = {"cp_remi": CPREMITokenizer, "remi_flat": RemiFlatTokenizer, "midi_like": MidiLikeTokenizer}


def get_tokenizer(name: str):
    if name not in TOKENIZERS:
        raise KeyError(f"Unknown tokenizer {name!r}; choose from {sorted(TOKENIZERS)}")
    return TOKENIZERS[name]()
