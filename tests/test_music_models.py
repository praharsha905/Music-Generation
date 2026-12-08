"""Music model tests (need PyTorch). Text encoders are swapped for the small Bi-LSTM so nothing
is downloaded; parameter matching is checked on the real configs."""

import random
from pathlib import Path

import numpy as np
import torch

from src.data.midi_io import Note
from src.data.tokenizers import get_tokenizer
from src.models.music_decoders import MALSTMDecoder, RNNDecoder, TransformerDecoder
from src.models.text_encoders import ATTRIBUTE_CLASSES, BiLSTMTextEncoder
from src.models.text_to_music import TextToMusic, count_parameters
from src.utils import deep_merge, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODEL_CONFIGS = ["m1_midilike_lstm", "m2_cp_lstm", "m3_cp_gru", "m4_text_ma_lstm", "m4a_attr_ma_lstm", "m5_transformer"]
SMALL_TEXT = {"type": "bilstm", "n_buckets": 256, "emb_dim": 32}


def _model_cfg(name: str, **override) -> dict:
    cfg = load_config(CONFIGS / f"{name}.yaml")["model"]
    if cfg["text_encoder"]["type"] == "pretrained":
        cfg = {**cfg, "text_encoder": SMALL_TEXT}
    return deep_merge(cfg, override)


def _batch(representation: str, b: int = 2, n_bars: int = 3, seed: int = 0) -> dict:
    rng = random.Random(seed)
    tok = get_tokenizer(representation)
    seqs = []
    for _ in range(b):
        notes = [Note(rng.randrange(n_bars * 16), rng.choice([1, 2, 4, 8]), rng.randrange(48, 84),
                      rng.randrange(40, 120), rng.randrange(3)) for _ in range(12)]
        seqs.append(tok.encode(notes, 96.0, n_bars).tokens.astype(np.int64))
    t = min(len(s) for s in seqs)
    arr = torch.from_numpy(np.stack([s[:t] for s in seqs]))
    attr = {k: torch.full((b,), -1, dtype=torch.long) for k in ATTRIBUTE_CLASSES}
    attr["mood"][0], attr["tempo"][1] = 2, 0
    return {
        "input": arr[:, :-1], "target": arr[:, 1:],
        "mask": torch.ones(b, t - 1, dtype=torch.bool),
        "prompts": ["a slow sad song", "fast and happy"][:b] + ["calm"] * max(0, b - 2),
        "attr_targets": attr,
    }


def _ce(model: TextToMusic, out: dict, batch: dict) -> torch.Tensor:
    tgt = batch["target"]
    if model.is_compound:
        return sum(torch.nn.functional.cross_entropy(lg.flatten(0, 1), tgt[..., i].flatten())
                   for i, lg in enumerate(out["logits"]))
    return torch.nn.functional.cross_entropy(out["logits"][0].flatten(0, 1), tgt.flatten())


def test_every_config_forward_backward():
    for name in MODEL_CONFIGS:
        torch.manual_seed(0)
        cfg = _model_cfg(name)
        model = TextToMusic(cfg)
        batch = _batch(cfg["representation"])
        out = model(batch)
        n_slots = 6 if model.is_compound else 1
        assert len(out["logits"]) == n_slots, name
        for i, lg in enumerate(out["logits"]):
            assert lg.shape[:2] == batch["input"].shape[:2] and lg.shape[-1] == model.vocab_sizes[i], name
        loss = _ce(model, out, batch)
        assert torch.isfinite(loss), name
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder.parameters()), name
        if cfg.get("attribute_heads"):
            assert set(out["attr_logits"]) == set(ATTRIBUTE_CLASSES)
        if cfg.get("contrastive_dim"):
            assert out["z_text"].shape == out["z_music"].shape == (2, cfg["contrastive_dim"])


def test_parameter_counts_are_matched():
    counts = {}
    for name in MODEL_CONFIGS:
        counts[name] = count_parameters(TextToMusic(_model_cfg(name)))["core"]
    print("  core params:", {k: f"{v / 1e6:.2f}M" for k, v in counts.items()})
    ref = counts["m2_cp_lstm"]
    for name, n in counts.items():
        assert abs(n - ref) / ref < 0.10, f"{name}: {n / 1e6:.2f}M vs M2 {ref / 1e6:.2f}M"
    assert counts["m4_text_ma_lstm"] == counts["m4a_attr_ma_lstm"]


def _tiny_decoders():
    return {
        "lstm_init": RNNDecoder(32, 2, "lstm", "init", dropout=0.0),
        "gru_concat": RNNDecoder(32, 2, "gru", "concat", dropout=0.0),
        "ma_lstm": MALSTMDecoder(32, 2, 4, self_attn_layers=[1], dropout=0.0),
        "transformer": TransformerDecoder(32, 2, 4, dropout=0.0, max_len=128),
    }


def test_incremental_decoding_matches_full_pass():
    torch.manual_seed(0)
    text = BiLSTMTextEncoder(32, n_buckets=64, emb_dim=16).eval()(["a slow song", "fast"])
    x = torch.randn(2, 12, 32)
    for name, dec in _tiny_decoders().items():
        dec.eval()
        for blk in getattr(dec, "blocks", []):  # make attention gates non-zero so they are exercised
            for g in ("gate_self", "gate_cross"):
                if hasattr(blk, g):
                    getattr(blk, g).data.fill_(0.5)
        with torch.no_grad():
            full, _ = dec(x, text)
            state = dec.init_state(text)
            first, state = dec(x[:, :5], text, state)              # prefix in one chunk...
            steps = [first]
            for t in range(5, 12):                                   # ...then one step at a time
                h, state = dec(x[:, t : t + 1], text, state)
                steps.append(h)
            inc = torch.cat(steps, dim=1)
        assert torch.allclose(full, inc, atol=1e-5), f"{name}: max diff {(full - inc).abs().max():.2e}"


def test_decoders_are_causal():
    torch.manual_seed(0)
    text = BiLSTMTextEncoder(32, n_buckets=64, emb_dim=16).eval()(["x", "y"])
    x = torch.randn(2, 10, 32)
    x2 = x.clone()
    # Random change (a constant shift would be removed by LayerNorm and could leave outputs equal).
    x2[:, 7:] += torch.randn_like(x2[:, 7:])
    for name, dec in _tiny_decoders().items():
        dec.eval()
        with torch.no_grad():
            a, _ = dec(x, text)
            b, _ = dec(x2, text)
        assert torch.allclose(a[:, :7], b[:, :7], atol=1e-6), name
        assert not torch.allclose(a[:, 7:], b[:, 7:]), name


def test_model_step_matches_forward_for_compound_model():
    torch.manual_seed(0)
    cfg = _model_cfg("m4_text_ma_lstm", d_model=64, decoder={"n_heads": 4}, cfg_dropout=0.0)
    model = TextToMusic(cfg).eval()
    batch = _batch("cp_remi")
    with torch.no_grad():
        full = model(batch)["hidden"]
        text = model.encode_text(batch["prompts"], batch["attr_targets"])
        state = model.init_state(text)
        outs = []
        for t in range(batch["input"].shape[1]):
            h, state = model.step(batch["input"][:, t : t + 1], text, state)
            outs.append(h)
    assert torch.allclose(full, torch.cat(outs, 1), atol=1e-5)


def test_cfg_dropout_replaces_prompts_during_training_only():
    cfg = _model_cfg("m4_text_ma_lstm", d_model=64, decoder={"n_heads": 4}, cfg_dropout=1.0)
    model = TextToMusic(cfg)
    batch = _batch("cp_remi")
    model.train()
    assert not model(batch)["cfg_keep"].any()
    model.eval()
    assert "cfg_keep" not in model(batch)
