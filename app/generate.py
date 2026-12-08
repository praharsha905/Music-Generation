"""Generate music from a text prompt with a trained checkpoint.

Examples (PowerShell / bash):
    python app/generate.py --checkpoint outputs/runs/m4_text_ma_lstm_seed42/best.pt \
        --prompt "A slow, sad piano ballad in A minor" --out outputs/demo/ballad.mid
    python app/generate.py --checkpoint <m4a best.pt> --prompt "" --attrs "mood=sad,tempo=slow,key=A minor"
    add --wav --soundfont /usr/share/sounds/sf2/FluidR3_GM.sf2 to also render audio (Colab)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pop909 import PITCH_CLASSES  # noqa: E402
from src.inference.generate import GenerationConfig, Generator, load_model, render_wav, save_candidate  # noqa: E402
from src.utils import get_device  # noqa: E402


def parse_attrs(text: str | None) -> dict | None:
    """'mood=sad,tempo=slow,key=A minor' -> {'mood': 'sad', 'tempo': 'slow', 'key': 9, 'mode': 'minor'}."""
    if not text:
        return None
    out: dict = {}
    for part in text.split(","):
        k, v = (x.strip() for x in part.split("=", 1))
        if k == "key":
            root, *mode = v.split()
            out["key"] = PITCH_CLASSES[root[0].upper() + root[1:]]
            if mode:
                out["mode"] = mode[0].lower()
        else:
            out[k] = v.lower()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--attrs", default=None, help="mentioned attributes, needed for M4-A; optional for reranking")
    ap.add_argument("--out", default="outputs/demo/generated.mid")
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--best-of", type=int, default=4)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wav", action="store_true")
    ap.add_argument("--soundfont", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    model, thresholds, _ = load_model(args.checkpoint, device)
    gen = Generator(model, thresholds, device)
    attrs = parse_attrs(args.attrs)
    cfg = GenerationConfig(max_bars=args.bars, temperature=args.temperature, top_p=args.top_p,
                           cfg_scale=args.cfg_scale, best_of_n=args.best_of, rerank=not args.no_rerank,
                           rerank_with_labels=attrs is not None, seed=args.seed)
    result = gen.generate(args.prompt, attrs, cfg)
    best = result["best"]
    out = save_candidate(best, args.out)
    print(f"saved {out} | {len(best.notes)} notes, {best.n_bars} bars, {best.tempo_bpm:.0f} BPM")
    print("scores:", json.dumps({k: round(v, 3) for k, v in best.scores.items()}))
    if args.wav:
        wav = render_wav(out, Path(args.out).with_suffix(".wav"), args.soundfont)
        print(f"rendered {wav}")


if __name__ == "__main__":
    main()
