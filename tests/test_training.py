"""Loss and trainer tests (need PyTorch)."""

import json
import math
from pathlib import Path

import torch

from src.data.dataset import build_dataset
from src.data.pop909 import is_available
from src.data.tokenizers import CPREMITokenizer
from src.training.losses import attribute_loss, contrastive_loss, count_notes, music_loss
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def _cp_target():
    # rows: TEMPO, BAR, NOTE, NOTE, EOS  (B=1)
    t = torch.tensor([[[3, 5, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0], [5, 1, 1, 40, 4, 9],
                       [5, 3, 2, 44, 2, 9], [2, 0, 0, 0, 0, 0]]])
    return t, torch.ones(1, 5, dtype=torch.bool)


def _uniform_logits(target):
    return [torch.zeros(*target.shape[:2], v) for v in CPREMITokenizer().vocab_sizes]


def test_cp_loss_scores_only_active_slots():
    target, mask = _cp_target()
    sizes = CPREMITokenizer().vocab_sizes
    out = music_loss(_uniform_logits(target), target, mask, "cp_remi")
    # uniform logits: each active slot costs log(vocab). Active slots: TEMPO(fam,metric) BAR(fam)
    # NOTE x2 (all six) EOS(fam)
    expected = (math.log(sizes[0]) + math.log(sizes[1])) + math.log(sizes[0]) \
        + 2 * sum(math.log(v) for v in sizes) + math.log(sizes[0])
    assert math.isclose(float(out["nll_sum"]), expected, rel_tol=1e-5)
    assert math.isclose(float(out["loss"]), expected / 5, rel_tol=1e-5)
    assert int(out["n_notes"]) == 2 and int(out["n_tokens"]) == 5


def test_label_smoothing_changes_loss_not_nll():
    target, mask = _cp_target()
    torch.manual_seed(0)
    logits = [torch.randn(1, 5, v) for v in CPREMITokenizer().vocab_sizes]
    a = music_loss(logits, target, mask, "cp_remi", 0.0)
    b = music_loss(logits, target, mask, "cp_remi", 0.1)
    assert torch.isclose(a["nll_sum"], b["nll_sum"]) and not torch.isclose(a["loss"], b["loss"])


def test_masked_positions_are_ignored():
    target, mask = _cp_target()
    mask[0, 3:] = False
    out = music_loss(_uniform_logits(target), target, mask, "cp_remi")
    assert int(out["n_notes"]) == 1 and int(out["n_tokens"]) == 3


def test_note_counting_for_flat_tokenizers():
    from src.data.midi_io import Note
    from src.data.tokenizers import get_tokenizer

    notes = [Note(0, 4, 60, 80, 0), Note(4, 4, 62, 80, 1), Note(8, 4, 64, 80, 2)]
    for rep in ("midi_like", "remi_flat"):
        toks = torch.from_numpy(get_tokenizer(rep).encode(notes, 100.0).tokens.astype("int64"))[None]
        assert int(count_notes(toks, torch.ones_like(toks, dtype=torch.bool), rep)) == 3, rep


def test_attribute_loss_ignores_unmentioned():
    logits = {"tempo": torch.tensor([[5.0, 0, 0], [0, 0, 5.0]]), "mode": torch.zeros(2, 2)}
    targets = {"tempo": torch.tensor([0, -1]), "mode": torch.tensor([-1, -1])}
    out = attribute_loss(logits, targets)
    assert float(out["acc_tempo"]) == 1.0 and "acc_mode" not in out
    assert float(out["loss"]) < 0.02


def test_contrastive_masks_identical_attribute_negatives():
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    attrs = {"tempo": torch.tensor([0, 0, 1, 2]), "mode": torch.tensor([1, 1, 0, 0])}
    masked = contrastive_loss(z, z, attrs)
    unmasked = contrastive_loss(z, z, None)
    assert torch.isfinite(masked) and masked <= unmasked + 1e-6


def test_smoke_training_and_resume(tmp_path: Path):
    if not is_available(RAW):
        print("  (POP909 not downloaded; skipped)")
        return
    from src.training.trainer import train

    proc = tmp_path / "proc"
    build_dataset(RAW, proc, seed=42, workers=1, limit=16, log=lambda *a: None)
    cfg = load_config(ROOT / "configs" / "smoke.yaml",
                      ["train.epochs=1", "train.limit_train_batches=4", "train.limit_val_batches=2",
                       "train.keep_last=true"])
    cfg["paths"]["processed_dir"] = str(proc)
    run = tmp_path / "run"
    s1 = train(cfg, run, device="cpu")
    assert (run / "last.pt").exists() and (run / "best.pt").exists() and s1["epochs_run"] == 1
    h = json.loads((run / "history.json").read_text())
    assert math.isfinite(h[0]["val_nll_per_note"]) and h[0]["val_bits_per_note"] > 0

    cfg["train"]["epochs"] = 2                       # resume: continues at epoch 1, keeps history
    s2 = train(cfg, run, device="cpu")
    h2 = json.loads((run / "history.json").read_text())
    assert [r["epoch"] for r in h2] == [0, 1] and s2["epochs_run"] == 2
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert "model" in ck and "config" in ck


def test_compact_checkpoints_drop_only_frozen_weights(tmp_path: Path):
    from src.models.text_to_music import TextToMusic, compact_state_dict, load_compact_state_dict
    from tests.test_text_encoders import _tiny_hf_model

    hf = _tiny_hf_model(tmp_path / "hf")
    cfg = {"representation": "cp_remi", "d_model": 32,
           "text_encoder": {"type": "pretrained", "model_name": hf, "unfreeze_last_n": 1},
           "decoder": {"type": "lstm", "n_layers": 1, "conditioning": "concat"}}
    torch.manual_seed(0)
    a = TextToMusic(cfg)
    full, compact = a.state_dict(), compact_state_dict(a)
    dropped = set(full) - set(compact)
    assert dropped and all(k.startswith("text_encoder.backbone.") for k in dropped)
    assert any(k.startswith("text_encoder.backbone.") for k in compact)        # unfrozen layer kept
    torch.manual_seed(1)
    b = TextToMusic(cfg)                                                       # different random init
    load_compact_state_dict(b, compact)
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k                            # frozen = pretrained in both
    bad = dict(compact)
    bad.pop(next(k for k in compact if k.startswith("decoder.")))
    try:
        load_compact_state_dict(b, bad)
    except RuntimeError:
        return
    raise AssertionError("missing trainable weights were not detected")
