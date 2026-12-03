"""User-facing CLI: generate a multi-track MIDI (and optional WAV) from a text prompt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.inference.generate import generate_music, save_generated_song
from src.models.factory import build_model
from src.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-to-Music Generator (NLP + LSTM).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--prompt", type=str, required=True, help="Natural language music prompt.")
    parser.add_argument("--out", type=Path, default=Path("outputs/generated.mid"), help="Output MIDI file path.")
    parser.add_argument("--wav", type=Path, default=None, help="Optional output WAV path (requires FluidSynth).")
    parser.add_argument("--bars", type=int, default=16, help="Target number of bars.")
    parser.add_argument("--cfg-scale", type=float, default=None, help="Classifier-Free Guidance scale.")
    parser.add_argument("--best-of-n", type=int, default=None, help="Number of candidates to rerank.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = build_model(cfg, allow_offline_nlp_fallback=True).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    song, stats = generate_music(
        model=model,
        cfg=cfg,
        prompt=args.prompt,
        device=device,
        max_bars=args.bars,
        cfg_scale=args.cfg_scale,
        best_of_n=args.best_of_n,
    )
    midi_path, wav_path = save_generated_song(song, midi_out=args.out, wav_out=args.wav)
    print(
        json.dumps(
            {
                "prompt": args.prompt,
                "midi_path": str(midi_path),
                "wav_path": str(wav_path) if wav_path else None,
                "detected_attributes": song.attributes,
                "generation_stats": stats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
