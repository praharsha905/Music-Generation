"""Fast symbolic musicality and prompt-adherence scorer for Best-of-N reranking."""

from __future__ import annotations

from src.data.midi_parser import ParsedSong
from src.data.text_prompts import parse_prompt_expected_attributes
from src.evaluation.metrics import compute_song_musical_metrics


def score_candidate_song(song: ParsedSong, prompt: str) -> float:
    """Compute composite reranking score combining musical quality and prompt match."""
    if len(song.notes) < 4:
        return -1e6

    m = compute_song_musical_metrics(song)
    expected = parse_prompt_expected_attributes(prompt)
    attrs = song.attributes

    match_hits = 0
    match_total = 0
    for key, exp_val in expected.items():
        if exp_val is not None:
            match_total += 1
            if attrs.get(key) == exp_val:
                match_hits += 1
    adherence = (match_hits / match_total) if match_total > 0 else 0.5

    # Penalize empty bars or extreme degeneracies
    empty_penalty = 0.5 * m["empty_bar_rate"]
    return (
        2.0 * adherence
        + 1.2 * m["scale_consistency"]
        + 1.0 * m["harmonic_consonance"]
        + 0.4 * m["self_similarity_4bar"]
        - empty_penalty
    )
