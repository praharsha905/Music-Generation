"""Evaluation suite: identical conditions for every model, per-sample records, run summaries.

Condition sets
* ``templated``   one 16-bar segment per test song, described with held-out *test* wording.
* ``freeform``    the human-style prompts (author + independent writers).

For every condition the generator makes ``best_of_n`` candidates once; two picks are scored:
``first`` (no reranking) and ``rerank`` (musicality reranker, blind to gold labels).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.data.attributes import Thresholds, compute_attributes
from src.data.dataset import MusicTextDataset, _array_to_notes
from src.data.midi_io import Song
from src.data.prompts import build_prompt, load_freeform_prompts
from src.evaluation.metrics import (
    MemorizationIndex, forgetting_curve, overlapped_area, prompt_adherence, song_features, song_from_notes,
)
from src.evaluation.stats import bootstrap_ci
from src.utils import load_json, save_json, stable_seed


# --------------------------------------------------------------------------- data

def load_split_songs(processed_dir: str | Path, split: str) -> list[Song]:
    pdir = Path(processed_dir)
    meta = load_json(pdir / f"{split}_meta.json")
    notes = np.load(pdir / f"{split}_notes.npz")
    return [Song(m["song_id"], _array_to_notes(notes[m["song_id"]]), m["tempo_bpm"], m["n_bars"],
                 meta={"annotated_keys": m["annotated_keys"], "main_key": m["main_key"]}) for m in meta]


def build_conditions(processed_dir: str | Path, seed: int = 42, bars: int = 16,
                     sets: tuple[str, ...] = ("templated", "freeform"), split: str = "test") -> list[dict[str, Any]]:
    """``split='val'`` for tuning decisions (CFG scale, temperature...); ``'test'`` only for final numbers."""
    th = Thresholds.from_dict(load_json(Path(processed_dir) / "thresholds.json"))
    conds: list[dict[str, Any]] = []
    if "templated" in sets:
        for song in load_split_songs(processed_dir, split):
            if song.n_bars < bars:
                continue
            attrs = compute_attributes(song, 0, bars, thresholds=th)
            p = build_prompt(attrs, random.Random(stable_seed(seed, "eval", song.song_id)), "test")
            conds.append({"id": f"tpl_{song.song_id}", "set": "templated", "source": "template",
                          "prompt": p.text, "mentioned": p.mentioned, "ref_song": song.song_id})
    if "freeform" in sets:
        for i, p in enumerate(load_freeform_prompts()):
            conds.append({"id": f"ff_{i:03d}", "set": "freeform", "source": p.source,
                          "prompt": p.text, "mentioned": p.mentioned, "ref_song": None})
    return conds


def reference_segments(processed_dir: str | Path, bars: int = 16, split: str = "test") -> list[Song]:
    """Real 16-bar openings of the split's songs, the reference distribution for overlapped area."""
    out = []
    for s in load_split_songs(processed_dir, split):
        if s.n_bars >= bars:
            out.append(Song(s.song_id, s.notes_in_bars(0, bars), s.tempo_bpm, bars))
    return out


# --------------------------------------------------------------------------- per-sample scoring

def score_song(song: Song, mentioned: dict, th: Thresholds, memo: MemorizationIndex | None) -> dict[str, Any]:
    adh = prompt_adherence(song, mentioned, th)
    rec: dict[str, Any] = {"adherence": adh["score"], **{f"hit_{k}": v for k, v in adh["hits"].items()},
                           **{f"measured_{k}": v for k, v in adh["measured"].items()},
                           **forgetting_curve(song, mentioned, th), **song_features(song),
                           "n_notes": len(song.notes), "n_bars": song.n_bars, "tempo_bpm": song.tempo_bpm}
    if memo is not None:
        rec.update(memo.score(song))
    return rec


# --------------------------------------------------------------------------- run one checkpoint

def evaluate_checkpoint(checkpoint: str | Path, processed_dir: str | Path, out_dir: str | Path,
                        gen_overrides: dict | None = None, sets: tuple[str, ...] = ("templated", "freeform"),
                        limit: int | None = None, device: str = "cpu", save_midi: int = 10,
                        memo: MemorizationIndex | None = None, compute_nll: bool = True, log=print,
                        split: str = "test") -> dict:
    import torch

    from src.inference.generate import GenerationConfig, Generator, load_model, save_candidate
    from src.training.trainer import evaluate, make_loader

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, th, cfg = load_model(checkpoint, device)
    gen_cfg = GenerationConfig(**{**{"max_bars": 16, "best_of_n": 4, "cfg_scale": 2.0, "seed": 0}, **(gen_overrides or {})})
    gen_cfg.rerank_with_labels = False                      # evaluation never lets the reranker see gold labels
    generator = Generator(model, th, device)
    conds = build_conditions(processed_dir, cfg.get("seed", 42), gen_cfg.max_bars, sets, split)[:limit]
    run_name = f"{cfg.get('name')}_seed{cfg.get('seed')}"

    records, t0 = [], time.time()
    for ci, c in enumerate(conds):
        gc = GenerationConfig(**{**gen_cfg.__dict__, "seed": stable_seed(gen_cfg.seed, c["id"]) % 2**31})
        res = generator.generate(c["prompt"], c["mentioned"], gc)
        cands = res["candidates"]
        picks = {"first": 0, "rerank": max(range(len(cands)), key=lambda i: cands[i].scores["score"])}
        for pick, idx in picks.items():
            cand = cands[idx]
            song = song_from_notes(cand.notes, cand.tempo_bpm, cand.n_bars, c["id"])
            records.append({"run": run_name, "model": cfg.get("name"), "seed": cfg.get("seed"), "cond": c["id"],
                            "set": c["set"], "source": c["source"], "pick": pick, "prompt": c["prompt"],
                            **score_song(song, c["mentioned"], th, memo)})
            if ci < save_midi:
                save_candidate(cand, out_dir / "midi" / f"{c['id']}_{pick}.mid")
        if (ci + 1) % 20 == 0:
            log(f"  {run_name}: {ci + 1}/{len(conds)} conditions ({time.time() - t0:.0f}s)")

    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {"run": run_name, "model": cfg.get("name"), "seed": cfg.get("seed"),
                               "checkpoint": str(checkpoint), "generation": gen_cfg.__dict__, "split": split,
                               "n_conditions": len(conds), "seconds": round(time.time() - t0, 1)}
    if compute_nll:
        rep = cfg["model"]["representation"]
        dcfg = cfg["dataset"]
        test_ds = MusicTextDataset(processed_dir, split, rep, max_seq_len=dcfg["max_seq_len"],
                                   max_window_bars=dcfg["max_window_bars"], seed=cfg["seed"])
        loader = make_loader(test_ds, cfg["train"]["batch_size"], False, 0, cfg["seed"])
        tm = evaluate(model, loader, cfg["train"], device, amp=device == "cuda")
        summary["test_nll_per_note"], summary["test_bits_per_note"] = tm["nll_per_note"], tm["bits_per_note"]
        summary["test_attr_acc"] = {k: v for k, v in tm.items() if k.startswith("attr_acc")}

    refs = reference_segments(processed_dir, gen_cfg.max_bars, split)
    ref_feats = [song_features(s) for s in refs]
    for pick in ("first", "rerank"):
        rows = [r for r in records if r["pick"] == pick]
        summary[pick] = summarize_records(rows)
        summary[pick]["overlapped_area"] = {
            k: overlapped_area([r[k] for r in rows if r["set"] == "templated"], [f[k] for f in ref_feats])
            for k in ref_feats[0]} if refs and rows else {}
    save_json(summary, out_dir / "summary.json")
    return summary


METRIC_KEYS = ("adherence", "bars_1_4", "bars_5_8", "bars_9_12", "bars_13_16", "pitch_class_entropy",
               "scale_consistency", "groove_consistency", "notes_per_bar", "empty_bar_rate",
               "copied_exact", "copied_transposed")


def summarize_records(rows: list[dict]) -> dict[str, Any]:
    """Mean and 95% bootstrap CI per metric, per condition subset."""
    subsets = {
        "templated": [r for r in rows if r["set"] == "templated"],
        "freeform_all": [r for r in rows if r["set"] == "freeform"],
        "freeform_author": [r for r in rows if r["set"] == "freeform" and r["source"] == "author"],
        "freeform_independent": [r for r in rows if r["set"] == "freeform" and r["source"] not in ("author", "template")],
    }
    out: dict[str, Any] = {}
    for name, sub in subsets.items():
        if not sub:
            continue
        out[name] = {"n": len(sub)}
        for k in METRIC_KEYS:
            vals = [r[k] for r in sub if k in r and r[k] is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
            if vals:
                m, lo, hi = bootstrap_ci(vals)
                out[name][k] = {"mean": m, "ci": [lo, hi], "n": len(vals)}
    return out
