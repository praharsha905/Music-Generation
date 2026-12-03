"""Evaluate trained checkpoints on held-out test prompts and export IEEE artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import MusicTextDataset
from src.data.tokenizer import CPREMITokenizer, FlatEventTokenizer
from src.evaluation.export_paper import (
    export_latex_table,
    plot_forgetting_curve,
    plot_piano_roll,
)
from src.evaluation.metrics import (
    compute_forgetting_curve,
    compute_groove_similarity,
    compute_pitch_kl,
    compute_prompt_adherence,
    compute_song_musical_metrics,
)
from src.evaluation.stats import bootstrap_ci
from src.inference.generate import generate_music, save_generated_song
from src.models.factory import build_model
from src.utils import get_device, set_seed


def evaluate_checkpoint(
    ckpt_path: Path,
    n_samples: int = 30,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, float], Any]:
    set_seed(seed)
    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg, allow_offline_nlp_fallback=True).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    rep = str(cfg["model"]["representation"])
    test_ds = MusicTextDataset(
        processed_dir=cfg["data"]["processed_dir"],
        split="test",
        representation=rep,
        max_seq_len=int(cfg["data"]["max_seq_len"]),
        stride=int(cfg["data"]["stride"]),
        transpose_augment=False,
    )

    tok = CPREMITokenizer() if rep == "cp_remi" else FlatEventTokenizer()
    ref_notes = []
    prompts = []
    for i in range(min(n_samples, len(test_ds.meta))):
        ref_song = tok.decode(test_ds.sequences[i], song_id=test_ds.meta[i]["song_id"])
        ref_notes.extend(ref_song.notes)
        prompts.append(test_ds.meta[i]["prompt_default"])

    per_song_scores: dict[str, list[float]] = {
        "prompt_adherence": [],
        "scale_consistency": [],
        "harmonic_consonance": [],
        "self_similarity_4bar": [],
        "groove_similarity": [],
        "pitch_kl": [],
        "latency_sec": [],
    }
    forgetting_acc: dict[str, list[float]] = {"bars_1_4": [], "bars_5_8": [], "bars_9_16": []}
    sample_song = None

    for idx, prompt in enumerate(prompts):
        gen_song, gen_stats = generate_music(model, cfg, prompt=prompt, device=device)
        if idx == 0:
            sample_song = gen_song
        m = compute_song_musical_metrics(gen_song)
        adh = compute_prompt_adherence(gen_song, prompt)
        forg = compute_forgetting_curve(gen_song, prompt)

        per_song_scores["prompt_adherence"].append(adh["prompt_adherence"])
        per_song_scores["scale_consistency"].append(m["scale_consistency"])
        per_song_scores["harmonic_consonance"].append(m["harmonic_consonance"])
        per_song_scores["self_similarity_4bar"].append(m["self_similarity_4bar"])
        per_song_scores["groove_similarity"].append(compute_groove_similarity(gen_song.notes, ref_notes))
        per_song_scores["pitch_kl"].append(compute_pitch_kl(gen_song.notes, ref_notes))
        per_song_scores["latency_sec"].append(gen_stats["latency_sec"])
        for k in forgetting_acc:
            forgetting_acc[k].append(forg[k])

    agg: dict[str, Any] = {
        "params_millions": round(ckpt["param_info"]["total"] / 1e6, 3),
    }
    for key, vals in per_song_scores.items():
        mean_v, ci_lo, ci_hi = bootstrap_ci(vals)
        agg[key] = {"mean": round(mean_v, 4), "ci_low": round(ci_lo, 4), "ci_high": round(ci_hi, 4)}

    forgetting_mean = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in forgetting_acc.items()}
    return agg, forgetting_mean, sample_song


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoints and export IEEE paper artifacts.")
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True, help="List of best.pt checkpoints.")
    parser.add_argument("--n-samples", type=int, default=20, help="Number of test prompts to evaluate.")
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"), help="Paper directory for tables/figures.")
    parser.add_argument("--out-json", type=Path, default=Path("outputs/eval_results.json"))
    args = parser.parse_args()

    all_results: dict[str, dict[str, Any]] = {}
    all_forgetting: dict[str, dict[str, float]] = {}

    for ckpt_path in args.checkpoints:
        name = ckpt_path.parent.name
        agg, forg, sample_song = evaluate_checkpoint(ckpt_path, n_samples=args.n_samples)
        all_results[name] = agg
        all_forgetting[name] = forg
        if sample_song is not None:
            plot_piano_roll(
                sample_song,
                args.paper_dir / "figures" / f"piano_roll_{name}.pdf",
                title=f"Generated Sample ({name})",
            )
            save_generated_song(sample_song, Path("outputs") / f"sample_{name}.mid")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump({"results": all_results, "forgetting": all_forgetting}, f, indent=2)

    export_latex_table(all_results, args.paper_dir / "tables" / "main_results.tex")
    plot_forgetting_curve(all_forgetting, args.paper_dir / "figures" / "forgetting_curve.pdf")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
