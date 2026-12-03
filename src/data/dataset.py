"""Leak-free song-level dataset builder, shard caching, and PyTorch Dataset."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.midi_parser import ParsedSong, parse_midi_file
from src.data.text_prompts import attributes_to_targets, build_prompt, transpose_attributes
from src.data.tokenizer import CPREMITokenizer, FlatEventTokenizer


def build_processed_dataset(
    midi_paths: list[Path],
    out_dir: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    max_bars: int | None = None,
) -> dict[str, int]:
    """Parse MIDI files once, perform leak-free song-level splits, and cache shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    paths = sorted(midi_paths)
    rng.shuffle(paths)

    n_total = len(paths)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 3 else 0
    if n_train + n_val >= n_total and n_total >= 3:
        n_train = max(1, n_total - 2)
        n_val = 1

    split_map = {
        "train": paths[:n_train],
        "val": paths[n_train : n_train + n_val],
        "test": paths[n_train + n_val :],
    }

    cp_tok = CPREMITokenizer()
    flat_tok = FlatEventTokenizer()
    counts: dict[str, int] = {}

    for split_name, split_paths in split_map.items():
        records: list[dict[str, Any]] = []
        cp_arrays: list[np.ndarray] = []
        flat_arrays: list[np.ndarray] = []

        for p in split_paths:
            try:
                song: ParsedSong = parse_midi_file(p, song_id=p.stem, max_bars=max_bars)
                if len(song.notes) < 8:
                    continue
                cp_seq = cp_tok.encode(song)
                flat_seq = flat_tok.encode(song)
                idx = len(records)
                cp_arrays.append(cp_seq)
                flat_arrays.append(flat_seq)
                records.append(
                    {
                        "idx": idx,
                        "song_id": song.song_id,
                        "tempo_bpm": song.tempo_bpm,
                        "total_bars": song.total_bars,
                        "attributes": song.attributes,
                        "prompt_default": build_prompt(song.attributes, split=split_name, rng=rng),
                    }
                )
            except Exception:
                continue

        np.savez_compressed(
            out / f"{split_name}_cp_remi.npz",
            **{f"arr_{i}": arr for i, arr in enumerate(cp_arrays)},
        )
        np.savez_compressed(
            out / f"{split_name}_flat.npz",
            **{f"arr_{i}": arr for i, arr in enumerate(flat_arrays)},
        )
        with (out / f"{split_name}_meta.json").open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        counts[split_name] = len(records)

    return counts


class MusicTextDataset(Dataset):
    """Windowed multi-track symbolic music + natural-language prompt dataset."""

    def __init__(
        self,
        processed_dir: str | Path,
        split: str = "train",
        representation: str = "cp_remi",
        max_seq_len: int = 512,
        stride: int = 256,
        transpose_augment: bool = True,
        transpose_range: tuple[int, int] = (-5, 6),
        seed: int = 42,
    ) -> None:
        self.split = split
        self.representation = representation
        self.max_seq_len = max_seq_len
        self.transpose_augment = transpose_augment and split == "train"
        self.transpose_range = transpose_range
        self.rng = random.Random(seed + hash(split) % 1000)

        pdir = Path(processed_dir)
        with (pdir / f"{split}_meta.json").open("r", encoding="utf-8") as f:
            self.meta: list[dict[str, Any]] = json.load(f)

        npz_name = f"{split}_cp_remi.npz" if representation == "cp_remi" else f"{split}_flat.npz"
        archive = np.load(pdir / npz_name)
        self.sequences = [archive[f"arr_{i}"] for i in range(len(self.meta))]

        self.cp_tok = CPREMITokenizer()
        self.flat_tok = FlatEventTokenizer()

        # Build sliding windows over songs (input[:-1] -> target[1:])
        self.windows: list[tuple[int, int, int]] = []
        for song_idx, seq in enumerate(self.sequences):
            seq_len = len(seq)
            if seq_len <= 2:
                continue
            if seq_len <= max_seq_len + 1:
                self.windows.append((song_idx, 0, seq_len))
            else:
                for start in range(0, seq_len - 1, stride):
                    end = min(seq_len, start + max_seq_len + 1)
                    if end - start >= 16:
                        self.windows.append((song_idx, start, end))
                    if end == seq_len:
                        break

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        song_idx, start, end = self.windows[index]
        seq = self.sequences[song_idx][start:end]
        attrs = self.meta[song_idx]["attributes"]

        if self.transpose_augment:
            shift = self.rng.randint(self.transpose_range[0], self.transpose_range[1])
            if self.representation == "cp_remi":
                seq = self.cp_tok.transpose_tokens(seq, shift)
            else:
                seq = self.flat_tok.transpose_tokens(seq, shift)
            attrs = transpose_attributes(attrs, shift)
            prompt = build_prompt(attrs, split="train", rng=self.rng)
        else:
            prompt = (
                build_prompt(attrs, split="train", rng=self.rng)
                if self.split == "train"
                else self.meta[song_idx]["prompt_default"]
            )

        targets_dict = attributes_to_targets(attrs)
        inp = torch.from_numpy(seq[:-1].copy()).long()
        tgt = torch.from_numpy(seq[1:].copy()).long()

        return {
            "input_ids": inp,
            "target_ids": tgt,
            "prompt": prompt,
            "attr_targets": targets_dict,
            "song_id": self.meta[song_idx]["song_id"],
        }


def collate_music_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length music sequences (1D flat or 2D compound) in a batch."""
    max_len = max(item["input_ids"].shape[0] for item in batch)
    bsz = len(batch)
    sample_shape = batch[0]["input_ids"].shape

    if len(sample_shape) == 2:
        n_slots = sample_shape[1]
        inputs = torch.zeros((bsz, max_len, n_slots), dtype=torch.long)
        targets = torch.zeros((bsz, max_len, n_slots), dtype=torch.long)
    else:
        inputs = torch.zeros((bsz, max_len), dtype=torch.long)
        targets = torch.zeros((bsz, max_len), dtype=torch.long)

    attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    prompts: list[str] = []
    attr_targets: dict[str, list[int]] = {k: [] for k in batch[0]["attr_targets"]}

    for i, item in enumerate(batch):
        length = item["input_ids"].shape[0]
        inputs[i, :length] = item["input_ids"]
        targets[i, :length] = item["target_ids"]
        attn_mask[i, :length] = True
        prompts.append(item["prompt"])
        for k, v in item["attr_targets"].items():
            attr_targets[k].append(v)

    attr_tensors = {k: torch.tensor(v, dtype=torch.long) for k, v in attr_targets.items()}
    return {
        "input_ids": inputs,
        "target_ids": targets,
        "attention_mask": attn_mask,
        "prompts": prompts,
        "attr_targets": attr_tensors,
    }
