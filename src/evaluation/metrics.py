"""Objective musical metrics, text-to-music adherence, and prompt-forgetting curves."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.midi_parser import NoteEvent, ParsedSong, extract_attributes
from src.data.text_prompts import parse_prompt_expected_attributes
from src.data.tokenizer import STEPS_PER_BAR

MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10}
CONSONANT_INTERVALS = {0, 3, 4, 5, 7, 8, 9}


def pitch_class_histogram(notes: list[NoteEvent]) -> np.ndarray:
    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        hist[n.pitch % 12] += 1.0
    total = hist.sum()
    return (hist / total) if total > 0 else np.full(12, 1.0 / 12.0)


def compute_pitch_kl(gen_notes: list[NoteEvent], ref_notes: list[NoteEvent]) -> float:
    eps = 1e-6
    p = pitch_class_histogram(ref_notes) + eps
    q = pitch_class_histogram(gen_notes) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def _scale_consistency(notes: list[NoteEvent]) -> float:
    if not notes:
        return 0.0
    pcs = [n.pitch % 12 for n in notes]
    best = 0.0
    for root in range(12):
        maj = {(root + iv) % 12 for iv in MAJOR_SCALE}
        min_s = {(root + iv) % 12 for iv in MINOR_SCALE}
        best = max(
            best,
            sum(1 for pc in pcs if pc in maj) / len(pcs),
            sum(1 for pc in pcs if pc in min_s) / len(pcs),
        )
    return float(best)


def _harmonic_consonance(notes: list[NoteEvent]) -> float:
    melody = [n for n in notes if n.track_id == 0]
    accomp = [n for n in notes if n.track_id in (1, 2)]
    if not melody or not accomp:
        # Fall back to simultaneous pairs across any notes
        by_step: dict[int, list[int]] = {}
        for n in notes:
            by_step.setdefault(n.onset_step // 2, []).append(n.pitch)
        pairs = 0
        cons = 0
        for pitches in by_step.values():
            for i in range(len(pitches)):
                for j in range(i + 1, len(pitches)):
                    pairs += 1
                    if abs(pitches[i] - pitches[j]) % 12 in CONSONANT_INTERVALS:
                        cons += 1
        return float(cons / pairs) if pairs > 0 else 0.75

    pairs = 0
    cons = 0
    for m in melody:
        m_end = m.onset_step + m.duration_step
        for a in accomp:
            a_end = a.onset_step + a.duration_step
            if m.onset_step < a_end and a.onset_step < m_end:
                pairs += 1
                if abs(m.pitch - a.pitch) % 12 in CONSONANT_INTERVALS:
                    cons += 1
    return float(cons / pairs) if pairs > 0 else 0.75


def _self_similarity_4bar(notes: list[NoteEvent], total_bars: int) -> float:
    n_chunks = total_bars // 4
    if n_chunks < 2:
        return 0.0
    vecs = np.zeros((n_chunks, 12), dtype=np.float64)
    for n in notes:
        chunk = (n.onset_step // STEPS_PER_BAR) // 4
        if chunk < n_chunks:
            vecs[chunk, n.pitch % 12] += max(1, n.duration_step)
    sims = []
    for i in range(n_chunks - 1):
        a, b = vecs[i], vecs[i + 1]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 0 and nb > 0:
            sims.append(float(np.dot(a, b) / (na * nb)))
    return float(np.mean(sims)) if sims else 0.0


def ioi_histogram(notes: list[NoteEvent], max_ioi: int = 16) -> np.ndarray:
    if len(notes) < 2:
        out = np.zeros(max_ioi + 1, dtype=np.float64)
        out[0] = 1.0
        return out
    onsets = sorted(n.onset_step for n in notes)
    diffs = [min(max_ioi, max(0, onsets[i + 1] - onsets[i])) for i in range(len(onsets) - 1)]
    hist = np.bincount(diffs, minlength=max_ioi + 1).astype(np.float64)
    return hist / max(1.0, hist.sum())


def compute_groove_similarity(gen_notes: list[NoteEvent], ref_notes: list[NoteEvent]) -> float:
    h_gen = ioi_histogram(gen_notes)
    h_ref = ioi_histogram(ref_notes)
    return float(np.sum(np.minimum(h_gen, h_ref)))


def compute_song_musical_metrics(song: ParsedSong) -> dict[str, float]:
    """Compute intrinsic objective musical metrics for a single ParsedSong."""
    notes = song.notes
    if not notes:
        return {
            "pitch_class_entropy": 0.0,
            "scale_consistency": 0.0,
            "harmonic_consonance": 0.0,
            "self_similarity_4bar": 0.0,
            "empty_bar_rate": 1.0,
            "note_density": 0.0,
            "pitch_range": 0.0,
        }

    p = pitch_class_histogram(notes)
    p_nz = p[p > 0]
    pce = float(-np.sum(p_nz * np.log2(p_nz)))

    active_bars = {n.onset_step // STEPS_PER_BAR for n in notes}
    total_bars = max(1, song.total_bars)
    empty_bar_rate = max(0.0, (total_bars - len(active_bars)) / float(total_bars))
    pitches = [n.pitch for n in notes]

    return {
        "pitch_class_entropy": round(pce, 4),
        "scale_consistency": round(_scale_consistency(notes), 4),
        "harmonic_consonance": round(_harmonic_consonance(notes), 4),
        "self_similarity_4bar": round(_self_similarity_4bar(notes, total_bars), 4),
        "empty_bar_rate": round(empty_bar_rate, 4),
        "note_density": round(len(notes) / float(total_bars), 4),
        "pitch_range": float(max(pitches) - min(pitches)),
    }


def compute_prompt_adherence(song: ParsedSong, prompt: str) -> dict[str, float]:
    """Measure fraction of prompt-specified attributes matched by the generated MIDI."""
    expected = parse_prompt_expected_attributes(prompt)
    actual = song.attributes
    checked = 0
    matched = 0
    per_attr: dict[str, float] = {}
    for key, exp_val in expected.items():
        if exp_val is not None:
            checked += 1
            hit = 1.0 if actual.get(key) == exp_val else 0.0
            matched += int(hit)
            per_attr[f"adhere_{key}"] = hit
    overall = (matched / checked) if checked > 0 else 1.0
    per_attr["prompt_adherence"] = round(float(overall), 4)
    return per_attr


def compute_forgetting_curve(song: ParsedSong, prompt: str) -> dict[str, float]:
    """Evaluate prompt adherence across early (1-4), mid (5-8), and late (9-16) bars."""
    windows = [("bars_1_4", 0, 4), ("bars_5_8", 4, 8), ("bars_9_16", 8, 16)]
    out: dict[str, float] = {}
    for label, b_start, b_end in windows:
        sub_notes = [
            n
            for n in song.notes
            if b_start * STEPS_PER_BAR <= n.onset_step < b_end * STEPS_PER_BAR
        ]
        if not sub_notes:
            out[label] = 0.0
            continue
        sub_attrs = extract_attributes(sub_notes, song.tempo_bpm, b_end - b_start)
        sub_song = ParsedSong(
            song_id=f"{song.song_id}_{label}",
            notes=sub_notes,
            tempo_bpm=song.tempo_bpm,
            total_bars=b_end - b_start,
            attributes=sub_attrs,
        )
        out[label] = compute_prompt_adherence(sub_song, prompt)["prompt_adherence"]
    return out
