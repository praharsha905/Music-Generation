"""Evaluation suite tests. Condition building is pure Python; the end-to-end test needs PyTorch
and matplotlib (runs on Windows/Colab)."""

import json
import subprocess
import sys
from pathlib import Path

from src.data.dataset import build_dataset
from src.data.pop909 import is_available
from src.evaluation.suite import build_conditions

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _proc(tmp_path: Path) -> Path:
    proc = tmp_path / "proc"
    build_dataset(RAW, proc, seed=42, workers=1, limit=24, log=lambda *a: None)
    return proc


def test_conditions_are_deterministic_and_use_test_wording(tmp_path: Path):
    if not is_available(RAW):
        print("  (POP909 not downloaded; skipped)")
        return
    proc = _proc(tmp_path)
    a = build_conditions(proc, seed=42, bars=8)
    b = build_conditions(proc, seed=42, bars=8)
    assert a == b
    tpl = [c for c in a if c["set"] == "templated"]
    ff = [c for c in a if c["set"] == "freeform"]
    assert tpl and len(ff) >= 100 and all(c["mentioned"] for c in a)
    from src.data.prompts import WORDS
    train_only = {w for d in WORDS["train"].values() for ws in d.values() for w in ws} - \
                 {w for d in WORDS["test"].values() for ws in d.values() for w in ws}
    for c in tpl:   # templated eval prompts never use training-only synonyms
        assert not any(f" {w} " in f" {c['prompt'].lower().replace(',', ' ').replace('.', ' ')} " for w in train_only), c["prompt"]


def test_end_to_end_evaluation_and_paper_assets(tmp_path: Path):
    if not is_available(RAW):
        print("  (POP909 not downloaded; skipped)")
        return
    try:
        import matplotlib  # noqa: F401
        import torch
    except ImportError:
        print("  (torch/matplotlib missing; skipped)")
        return
    from src.evaluation.metrics import MemorizationIndex
    from src.evaluation.suite import evaluate_checkpoint, load_split_songs
    from src.models.text_to_music import TextToMusic
    from src.utils import load_config

    proc = _proc(tmp_path)
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["paths"]["processed_dir"] = str(proc)
    torch.manual_seed(0)
    model = TextToMusic(cfg["model"])
    run = tmp_path / "runs" / "smoke_seed42"
    run.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": cfg}, run / "best.pt")

    memo = MemorizationIndex(load_split_songs(proc, "train"))
    eval_root = tmp_path / "eval"
    s = evaluate_checkpoint(run / "best.pt", proc, eval_root / "smoke_seed42",
                            {"max_bars": 4, "best_of_n": 2, "max_tokens": 200}, limit=4, device="cpu",
                            memo=memo, save_midi=2, log=lambda *a: None)
    assert s["n_conditions"] == 4 and "test_bits_per_note" in s
    lines = (eval_root / "smoke_seed42" / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8                                   # 4 conditions x 2 picks
    rec = json.loads(lines[0])
    assert {"adherence", "bars_1_4", "pitch_class_entropy", "copied_transposed", "pick"} <= set(rec)
    assert len(list((eval_root / "smoke_seed42" / "midi").glob("*.mid"))) == 4

    paper = tmp_path / "paper"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_paper_assets.py"), "--eval-root", str(eval_root),
                    "--paper-dir", str(paper), "--include-other"], check=True, capture_output=True)
    tex = (paper / "tables" / "main_results.tex").read_text(encoding="utf-8")
    assert r"\begin{table*}" in tex and "smoke" in tex
    assert (paper / "figures" / "forgetting_curve.pdf").exists()
