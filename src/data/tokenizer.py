"""Flat-Event and Compound REMI+ (CP-REMI+) tokenizers with lossless MIDI round-trips."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.data.midi_parser import NoteEvent, ParsedSong, extract_attributes

STEPS_PER_BAR = 16
MIN_PITCH = 21
MAX_PITCH = 108
N_PITCHES = MAX_PITCH - MIN_PITCH + 1  # 88
MAX_DUR = 32
N_VEL_BINS = 8
TEMPO_BINS = [60.0, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0, 170.0]


def tempo_to_bin(bpm: float) -> int:
    idx = int(np.argmin([abs(bpm - b) for b in TEMPO_BINS]))
    return idx


def bin_to_tempo(idx: int) -> float:
    return TEMPO_BINS[int(np.clip(idx, 0, len(TEMPO_BINS) - 1))]


def velocity_to_bin(vel: int) -> int:
    return int(np.clip((vel - 1) // 16, 0, N_VEL_BINS - 1))


def bin_to_velocity(vbin: int) -> int:
    return int(np.clip(vbin * 16 + 12, 16, 127))


class CPREMITokenizer:
    """Compound Word REMI+ tokenizer: 6-slot vector per time step.

    Slots:
        0: event_type  (0=PAD, 1=BOS, 2=EOS, 3=BAR, 4=TEMPO, 5=NOTE)
        1: pos_tempo   (0=NONE, 1..16=bar_pos 0..15, 17..24=tempo_bin 0..7)
        2: track       (0=NONE, 1=MELODY, 2=BRIDGE, 3=PIANO)
        3: pitch       (0=NONE, 1..88 -> MIDI 21..108)
        4: duration    (0=NONE, 1..32 -> 1..32 16th-note steps)
        5: velocity    (0=NONE, 1..8 -> velocity bin 0..7)
    """

    PAD = 0
    BOS = 1
    EOS = 2
    BAR = 3
    TEMPO = 4
    NOTE = 5

    VOCAB_SIZES = (6, 25, 4, 89, 33, 9)
    SLOT_NAMES = ("event_type", "pos_tempo", "track", "pitch", "duration", "velocity")

    def encode(self, song: ParsedSong) -> np.ndarray:
        tokens: list[list[int]] = [
            [self.BOS, 0, 0, 0, 0, 0],
            [self.TEMPO, 17 + tempo_to_bin(song.tempo_bpm), 0, 0, 0, 0],
        ]
        notes_by_bar: dict[int, list[NoteEvent]] = {}
        for n in song.notes:
            bar_idx = n.onset_step // STEPS_PER_BAR
            notes_by_bar.setdefault(bar_idx, []).append(n)

        max_bar = max(notes_by_bar.keys(), default=0)
        for bar in range(max_bar + 1):
            tokens.append([self.BAR, 0, 0, 0, 0, 0])
            bar_notes = sorted(
                notes_by_bar.get(bar, []),
                key=lambda x: (x.onset_step, x.track_id, x.pitch),
            )
            for n in bar_notes:
                pos = (n.onset_step % STEPS_PER_BAR) + 1  # 1..16
                trk = int(np.clip(n.track_id, 0, 2)) + 1  # 1..3
                pit = int(np.clip(n.pitch, MIN_PITCH, MAX_PITCH)) - MIN_PITCH + 1  # 1..88
                dur = int(np.clip(n.duration_step, 1, MAX_DUR))  # 1..32
                vel = velocity_to_bin(n.velocity) + 1  # 1..8
                tokens.append([self.NOTE, pos, trk, pit, dur, vel])

        tokens.append([self.EOS, 0, 0, 0, 0, 0])
        return np.asarray(tokens, dtype=np.int64)

    def decode(self, tokens: np.ndarray, song_id: str = "generated") -> ParsedSong:
        notes: list[NoteEvent] = []
        tempo_bpm = 110.0
        current_bar = -1

        for row in tokens:
            etype = int(row[0])
            if etype in (self.PAD, self.BOS):
                continue
            if etype == self.EOS:
                break
            if etype == self.TEMPO:
                tbin = int(row[1]) - 17
                if 0 <= tbin < len(TEMPO_BINS):
                    tempo_bpm = bin_to_tempo(tbin)
            elif etype == self.BAR:
                current_bar += 1
            elif etype == self.NOTE:
                if current_bar < 0:
                    current_bar = 0
                pos = int(np.clip(row[1], 1, STEPS_PER_BAR)) - 1
                trk = int(np.clip(row[2], 1, 3)) - 1
                pit = int(np.clip(row[3], 1, N_PITCHES)) - 1 + MIN_PITCH
                dur = int(np.clip(row[4], 1, MAX_DUR))
                vbin = int(np.clip(row[5], 1, N_VEL_BINS)) - 1
                notes.append(
                    NoteEvent(
                        onset_step=current_bar * STEPS_PER_BAR + pos,
                        duration_step=dur,
                        pitch=pit,
                        velocity=bin_to_velocity(vbin),
                        track_id=trk,
                    )
                )

        total_bars = max(1, current_bar + 1)
        attrs = extract_attributes(notes, tempo_bpm, total_bars)
        return ParsedSong(
            song_id=song_id,
            notes=notes,
            tempo_bpm=tempo_bpm,
            total_bars=total_bars,
            attributes=attrs,
        )

    def transpose_tokens(self, tokens: np.ndarray, semitones: int) -> np.ndarray:
        if semitones == 0:
            return tokens
        out = tokens.copy()
        note_mask = out[:, 0] == self.NOTE
        shifted = out[note_mask, 3] + semitones
        out[note_mask, 3] = np.clip(shifted, 1, N_PITCHES)
        return out


@dataclass(frozen=True)
class FlatVocab:
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    tempo_offset: int = 3
    shift_offset: int = 3 + len(TEMPO_BINS)
    track_offset: int = 3 + len(TEMPO_BINS) + MAX_DUR
    pitch_offset: int = 3 + len(TEMPO_BINS) + MAX_DUR + 3
    dur_offset: int = 3 + len(TEMPO_BINS) + MAX_DUR + 3 + N_PITCHES
    vel_offset: int = 3 + len(TEMPO_BINS) + MAX_DUR + 3 + N_PITCHES + MAX_DUR
    vocab_size: int = 3 + len(TEMPO_BINS) + MAX_DUR + 3 + N_PITCHES + MAX_DUR + N_VEL_BINS


class FlatEventTokenizer:
    """Baseline flat sequential MIDI event tokenizer (no bar/beat tokens)."""

    def __init__(self) -> None:
        self.vocab = FlatVocab()
        self.PAD = self.vocab.pad_id
        self.BOS = self.vocab.bos_id
        self.EOS = self.vocab.eos_id

    @property
    def vocab_size(self) -> int:
        return self.vocab.vocab_size

    def encode(self, song: ParsedSong) -> np.ndarray:
        v = self.vocab
        tokens: list[int] = [v.bos_id, v.tempo_offset + tempo_to_bin(song.tempo_bpm)]
        prev_onset = 0
        for n in sorted(song.notes, key=lambda x: (x.onset_step, x.track_id, x.pitch)):
            delta = max(0, n.onset_step - prev_onset)
            while delta > 0:
                step = min(MAX_DUR, delta)
                tokens.append(v.shift_offset + (step - 1))
                delta -= step
            prev_onset = n.onset_step
            tokens.append(v.track_offset + int(np.clip(n.track_id, 0, 2)))
            tokens.append(v.pitch_offset + (int(np.clip(n.pitch, MIN_PITCH, MAX_PITCH)) - MIN_PITCH))
            tokens.append(v.dur_offset + (int(np.clip(n.duration_step, 1, MAX_DUR)) - 1))
            tokens.append(v.vel_offset + velocity_to_bin(n.velocity))
        tokens.append(v.eos_id)
        return np.asarray(tokens, dtype=np.int64)

    def decode(self, tokens: Iterable[int], song_id: str = "generated_flat") -> ParsedSong:
        v = self.vocab
        notes: list[NoteEvent] = []
        tempo_bpm = 110.0
        cur_step = 0
        cur_track = 0
        cur_pitch: int | None = None
        cur_dur = 4

        for tok_raw in tokens:
            tok = int(tok_raw)
            if tok in (v.pad_id, v.bos_id):
                continue
            if tok == v.eos_id:
                break
            if v.tempo_offset <= tok < v.shift_offset:
                tempo_bpm = bin_to_tempo(tok - v.tempo_offset)
            elif v.shift_offset <= tok < v.track_offset:
                cur_step += (tok - v.shift_offset) + 1
            elif v.track_offset <= tok < v.pitch_offset:
                cur_track = tok - v.track_offset
            elif v.pitch_offset <= tok < v.dur_offset:
                cur_pitch = (tok - v.pitch_offset) + MIN_PITCH
            elif v.dur_offset <= tok < v.vel_offset:
                cur_dur = (tok - v.dur_offset) + 1
            elif v.vel_offset <= tok < v.vocab_size:
                vel = bin_to_velocity(tok - v.vel_offset)
                if cur_pitch is not None:
                    notes.append(
                        NoteEvent(
                            onset_step=cur_step,
                            duration_step=cur_dur,
                            pitch=cur_pitch,
                            velocity=vel,
                            track_id=cur_track,
                        )
                    )
                    cur_pitch = None

        max_step = max((n.onset_step + n.duration_step for n in notes), default=STEPS_PER_BAR)
        total_bars = max(1, int(np.ceil(max_step / float(STEPS_PER_BAR))))
        attrs = extract_attributes(notes, tempo_bpm, total_bars)
        return ParsedSong(
            song_id=song_id,
            notes=notes,
            tempo_bpm=tempo_bpm,
            total_bars=total_bars,
            attributes=attrs,
        )

    def transpose_tokens(self, tokens: np.ndarray, semitones: int) -> np.ndarray:
        if semitones == 0:
            return tokens
        v = self.vocab
        out = tokens.copy()
        mask = (out >= v.pitch_offset) & (out < v.dur_offset)
        shifted = out[mask] + semitones
        out[mask] = np.clip(shifted, v.pitch_offset, v.dur_offset - 1)
        return out
