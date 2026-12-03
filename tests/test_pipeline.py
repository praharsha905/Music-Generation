"""Automated unit and integration tests for tokenization, splits, models, and generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.smoke_test import create_synthetic_pop_midis
from src.data.dataset import build_processed_dataset
from src.data.midi_parser import NoteEvent, ParsedSong, extract_attributes, write_notes_to_midi
from src.data.text_prompts import TEST_SYNONYMS, TRAIN_SYNONYMS
from src.data.tokenizer import CPREMITokenizer, FlatEventTokenizer
from src.inference.generate import generate_music
from src.models.factory import build_model
from src.utils import load_config


def test_disjoint_train_test_synonyms() -> None:
    for attr_key in TRAIN_SYNONYMS:
        for label in TRAIN_SYNONYMS[attr_key]:
            train_words = set(TRAIN_SYNONYMS[attr_key][label])
            test_words = set(TEST_SYNONYMS[attr_key][label])
            assert train_words.isdisjoint(test_words), f"Overlap in {attr_key}.{label}"


def test_tokenizer_roundtrip_and_compression() -> None:
    notes = [
        NoteEvent(onset_step=0, duration_step=4, pitch=60, velocity=80, track_id=0),
        NoteEvent(onset_step=0, duration_step=8, pitch=48, velocity=70, track_id=2),
        NoteEvent(onset_step=4, duration_step=4, pitch=64, velocity=85, track_id=0),
        NoteEvent(onset_step=16, duration_step=4, pitch=67, velocity=90, track_id=1),
    ]
    attrs = extract_attributes(notes, tempo_bpm=105.0, total_bars=2)
    song = ParsedSong(song_id="test_song", notes=notes, tempo_bpm=105.0, total_bars=2, attributes=attrs)

    cp = CPREMITokenizer()
    flat = FlatEventTokenizer()

    cp_tokens = cp.encode(song)
    flat_tokens = flat.encode(song)
    assert len(cp_tokens) < len(flat_tokens), "CP-REMI+ must be more compact than flat events"

    decoded_cp = cp.decode(cp_tokens)
    decoded_flat = flat.decode(flat_tokens)
    assert [n.pitch for n in decoded_cp.notes] == [n.pitch for n in song.notes]
    assert [n.pitch for n in decoded_flat.notes] == [n.pitch for n in song.notes]


def test_leak_free_splits(tmp_path: Path) -> None:
    midis = create_synthetic_pop_midis(tmp_path / "raw", n_songs=15)
    proc = tmp_path / "proc"
    counts = build_processed_dataset(midis, proc, seed=42)
    assert sum(counts.values()) == 15

    ids_by_split = {}
    for sp in ("train", "val", "test"):
        with (proc / f"{sp}_meta.json").open("r", encoding="utf-8") as f:
            ids_by_split[sp] = {row["song_id"] for row in json.load(f)}

    assert ids_by_split["train"].isdisjoint(ids_by_split["val"])
    assert ids_by_split["train"].isdisjoint(ids_by_split["test"])
    assert ids_by_split["val"].isdisjoint(ids_by_split["test"])


def test_all_five_models_forward_and_generate(tmp_path: Path) -> None:
    cfg_names = (
        "m1_flat_lstm.yaml",
        "m2_remi_lstm.yaml",
        "m3_remi_gru.yaml",
        "m4_text_ma_lstm.yaml",
        "m5_transformer.yaml",
    )
    device = torch.device("cpu")
    prompts = ["A calm slow pop ballad in A minor", "An energetic fast upbeat song in C major"]

    for name in cfg_names:
        cfg = load_config(ROOT / "configs" / name)
        cfg["nlp"]["encoder_type"] = "bilstm"
        cfg["nlp"]["text_dim"] = 32
        cfg["model"]["d_model"] = 64
        cfg["model"]["n_layers"] = 2
        cfg["model"]["n_heads"] = 4
        cfg["data"]["max_seq_len"] = 64

        model = build_model(cfg, allow_offline_nlp_fallback=True).to(device)
        if cfg["model"]["representation"] == "flat":
            inp = torch.randint(1, 20, (2, 16))
        else:
            inp = torch.zeros((2, 16, 6), dtype=torch.long)
            inp[:, :, 0] = CPREMITokenizer.NOTE
            inp[:, :, 1] = 1
            inp[:, :, 2] = 1
            inp[:, :, 3] = 40
            inp[:, :, 4] = 4
            inp[:, :, 5] = 4

        mask = torch.ones((2, 16), dtype=torch.bool)
        drop_mask = torch.tensor([False, True])
        logits, text_out, music_proj = model(inp, prompts, attention_mask=mask, drop_mask=drop_mask)
        loss = sum(v.sum() for v in logits.values()) + music_proj.sum() + text_out.contrastive_proj.sum()
        loss.backward()

        song, stats = generate_music(
            model,
            cfg,
            prompt=prompts[0],
            device=device,
            max_bars=4,
            best_of_n=2,
            max_steps=40,
        )
        assert stats["tokens_generated"] > 1
        out_mid = write_notes_to_midi(song.notes, song.tempo_bpm, tmp_path / f"{name}.mid")
        assert out_mid.exists() and out_mid.stat().st_size > 0
