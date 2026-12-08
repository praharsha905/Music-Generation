"""Generation tests on small untrained models (need PyTorch). Grammar masks must make even a
random model produce well-formed music."""

from pathlib import Path

import numpy as np
import torch

from src.data.midi_io import parse_midi
from src.data.tokenizers import CPREMITokenizer, get_tokenizer
from src.inference.generate import GenerationConfig, Generator, load_model, save_candidate
from src.models.text_to_music import TextToMusic

TEXT = {"type": "bilstm", "n_buckets": 128, "emb_dim": 16}


def _model(rep: str, decoder: dict, **kw) -> TextToMusic:
    torch.manual_seed(0)
    cfg = {"representation": rep, "d_model": 32, "text_encoder": TEXT, "decoder": decoder, **kw}
    return TextToMusic(cfg).eval()


CP_MODEL = dict(rep="cp_remi", decoder={"type": "ma_lstm", "n_layers": 2, "n_heads": 4, "self_attn_layers": [1]},
                cfg_dropout=0.15, attribute_heads=True, contrastive_dim=16)
GEN = GenerationConfig(max_bars=4, max_tokens=300, best_of_n=3, max_notes_per_bar=6, seed=1)


def _check_cp_grammar(seq: np.ndarray, max_bars: int, max_notes: int) -> None:
    T = CPREMITokenizer
    fam = seq[:, 0]
    assert fam[0] == T.BOS and fam[1] == T.TEMPO and fam[2] == T.BAR
    assert (fam == T.BAR).sum() <= max_bars
    assert not np.isin(fam[1:], [T.PAD, T.BOS]).any()
    last_pos, count = 0, 0
    for row in seq[3:]:
        if row[0] == T.BAR:
            last_pos, count = 0, 0
        elif row[0] == T.NOTE:
            assert row[1:].min() >= 1 and row[1] >= last_pos
            last_pos, count = row[1], count + 1
            assert count <= max_notes


def test_cp_generation_is_well_formed_and_uses_cfg():
    model = _model(**CP_MODEL)
    res = Generator(model).generate("a slow sad song", {"mood": "sad", "tempo": "slow"}, GEN)
    assert len(res["candidates"]) == 3
    for c in res["candidates"]:
        _check_cp_grammar(c.tokens, GEN.max_bars, GEN.max_notes_per_bar)
        assert all(n.onset < GEN.max_bars * 16 for n in c.notes)
        assert set(c.scores) >= {"score", "adherence", "scale_consistency", "empty_bar_rate"}
    best = max(range(3), key=lambda i: res["candidates"][i].scores["score"])
    assert res["best_index"] == best


def test_generation_is_deterministic_and_rerank_can_be_disabled():
    model = _model(**CP_MODEL)
    g = Generator(model)
    a = g.generate("fast happy", None, GEN)
    b = g.generate("fast happy", None, GEN)
    assert all(np.array_equal(x.tokens, y.tokens) for x, y in zip(a["candidates"], b["candidates"]))
    cfg = GenerationConfig(**{**GEN.__dict__, "rerank": False})
    assert g.generate("fast happy", None, cfg)["best_index"] == 0


def test_flat_generation_midi_like_and_remi_flat():
    for rep, dec in (("midi_like", {"type": "lstm", "n_layers": 2, "conditioning": "init"}),
                     ("remi_flat", {"type": "lstm", "n_layers": 2, "conditioning": "concat"})):
        model = _model(rep, dec)
        res = Generator(model).generate("calm", None, GenerationConfig(max_bars=3, max_tokens=300, best_of_n=2, seed=2))
        tok = get_tokenizer(rep)
        for c in res["candidates"]:
            assert c.tokens[0] == tok.vocab.tok("BOS")
            assert tok.vocab.group_of(int(c.tokens[1]))[0] == "TEMPO"
            notes, _ = tok.decode(c.tokens)              # decodes without errors
            assert all(n.onset < 3 * 16 for n in notes), rep


def test_attribute_only_model_generates():
    model = _model("cp_remi", {"type": "ma_lstm", "n_layers": 2, "n_heads": 4},
                   text_encoder={"type": "attributes"}, cfg_dropout=0.15)
    res = Generator(model).generate("", {"mood": "happy", "key": 7, "mode": "major"}, GEN)
    _check_cp_grammar(res["best"].tokens, GEN.max_bars, GEN.max_notes_per_bar)


def test_checkpoint_roundtrip_and_midi_export(tmp_path: Path):
    model = _model(**CP_MODEL)
    cfg = {"model": dict(model.cfg)}
    torch.save({"model": model.state_dict(), "config": cfg,
                "thresholds": {"tempo_bpm": [60, 90], "onsets_per_bar": [10, 15],
                               "mean_velocity": [70, 90], "melody_pitch": [65, 72]}}, tmp_path / "best.pt")
    loaded, th, _ = load_model(tmp_path / "best.pt")
    assert th.tempo_bpm == (60.0, 90.0)
    res = Generator(loaded).generate("x", None, GenerationConfig(max_bars=2, max_tokens=150, best_of_n=1, seed=3))
    path = save_candidate(res["best"], tmp_path / "out.mid")
    song = parse_midi(path)
    assert len(song.notes) == len({(n.onset, n.pitch, n.track) for n in res["best"].notes})
