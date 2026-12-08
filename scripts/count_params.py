"""Print parameter counts for every model config (downloads DistilBERT once if needed).

Usage:  python scripts/count_params.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.text_to_music import TextToMusic, count_parameters  # noqa: E402
from src.utils import load_config  # noqa: E402

NAMES = ["m1_midilike_lstm", "m2_cp_lstm", "m3_cp_gru", "m4_text_ma_lstm", "m4a_attr_ma_lstm", "m5_transformer"]


def main() -> None:
    print(f"{'config':20s} {'core (matched)':>15s} {'trainable':>12s} {'text enc.':>12s} {'total':>12s}")
    for name in NAMES:
        c = count_parameters(TextToMusic(load_config(ROOT / "configs" / f"{name}.yaml")["model"]))
        print(f"{name:20s} {c['core'] / 1e6:14.2f}M {c['trainable'] / 1e6:11.2f}M "
              f"{c['text_encoder'] / 1e6:11.2f}M {c['total'] / 1e6:11.2f}M")


if __name__ == "__main__":
    main()
