"""Best-of-N reranking score.

Default (``use_labels=False``): musicality only - identical for every model and blind to the
prompt's gold labels, so it cannot inflate the adherence metric:
    score = 0.5 * scale consistency - 1.0 * empty-bar rate - density penalty
With ``use_labels=True`` (e.g. the app with --attrs, or an "oracle" analysis) the prompt adherence
measured against the given attributes is added. Adherence is always *computed* for reporting.
Evaluation reports both the first candidate (no reranking) and the reranked pick.
"""

from __future__ import annotations

import math
from typing import Any

from src.data.attributes import Thresholds
from src.data.midi_io import Song
from src.evaluation.metrics import empty_bar_rate, notes_per_bar, prompt_adherence, scale_consistency


def score_candidate(song: Song, mentioned: dict[str, Any], thresholds: Thresholds,
                    use_labels: bool = False) -> dict[str, float]:
    adh = prompt_adherence(song, mentioned, thresholds)["score"] if mentioned else float("nan")
    sc = scale_consistency(song.notes)
    empty = empty_bar_rate(song.notes, song.n_bars)
    npb = notes_per_bar(song.notes, song.n_bars)
    density_penalty = 0.0 if 4 <= npb <= 40 else 0.5          # far outside POP909's range
    score = 0.5 * sc - 1.0 * empty - density_penalty
    if use_labels and not math.isnan(adh):
        score += adh
    return {"score": score, "adherence": adh, "scale_consistency": sc, "empty_bar_rate": empty,
            "notes_per_bar": npb}
