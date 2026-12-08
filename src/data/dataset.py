"""Dataset building (offline) and bar-aligned windowed examples (online).

Offline - ``build_dataset``:
  1. keep 4/4 songs, split *whole songs* 80/10/10 (seeded; before anything else);
  2. parse each song on its annotated beat grid;
  3. fit attribute thresholds on TRAINING songs only;
  4. encode every song with every tokenizer; save tokens, per-token bar index and the notes.

Online - ``MusicTextDataset``:
  * windows are whole bars ``[b0, b1)`` that fit in ``max_seq_len`` tokens (prefixed by BOS+TEMPO);
  * labels are computed for exactly the window's bars;
  * train: random prompt + random transposition per (epoch, index) - reproducible, worker-safe;
  * val/test: one fixed prompt per window, in held-out test wording.

The dataset class is plain Python/NumPy (a valid map-style dataset for torch's DataLoader);
``to_torch`` converts a collated batch.
"""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data.attributes import Thresholds, compute_attributes, fit_thresholds, measure, segment_bars, transpose_attributes
from src.data.midi_io import Note, Song
from src.data.prompts import build_prompt, mentioned_targets
from src.data.tokenizers import CPREMITokenizer, get_tokenizer
from src.utils import load_json, save_json, stable_seed

TOKENIZER_NAMES = ("cp_remi", "remi_flat", "midi_like")
SPLITS = ("train", "val", "test")


# =========================================================================== offline build

def split_song_ids(song_ids: Sequence[str], ratios: Sequence[float] = (0.8, 0.1, 0.1), seed: int = 42) -> dict[str, list[str]]:
    """Seeded whole-song split. Every song lands in exactly one split."""
    ids = sorted(song_ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    return {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def _notes_to_array(notes: Sequence[Note]) -> np.ndarray:
    return np.asarray([[n.onset, n.duration, n.pitch, n.velocity, n.track] for n in notes], dtype=np.int32).reshape(-1, 5)


def _array_to_notes(arr: np.ndarray) -> list[Note]:
    return [Note(int(a), int(b), int(c), int(d), int(e)) for a, b, c, d, e in arr]


def _process_song(args: tuple[str, str, int | None]) -> dict[str, Any]:
    """Worker: parse + encode one song (top-level so it can run in a process pool)."""
    songs_dir, song_id, max_bars = args
    from src.data.pop909 import load_song

    try:
        song = load_song(songs_dir, song_id, max_bars=max_bars)
    except Exception as exc:  # reported by the caller, never silently dropped
        return {"song_id": song_id, "error": repr(exc)}
    if len(song.notes) < 16 or song.n_bars < 4:
        return {"song_id": song_id, "error": f"too short ({len(song.notes)} notes, {song.n_bars} bars)"}
    encoded = {}
    for name in TOKENIZER_NAMES:
        enc = get_tokenizer(name).encode(song.notes, song.tempo_bpm, song.n_bars)
        encoded[name] = (enc.tokens, enc.bar_index)
    meta = {
        "song_id": song.song_id,
        "n_bars": song.n_bars,
        "tempo_bpm": song.tempo_bpm,
        "n_notes": len(song.notes),
        "pickup_bars": song.meta.get("pickup_bars", 0),
        "main_key": song.meta.get("main_key"),
        "annotated_keys": song.meta.get("annotated_keys", []),
        "quantization_error_beats": song.meta.get("quantization_error_beats"),
    }
    return {"song_id": song_id, "meta": meta, "notes": _notes_to_array(song.notes), "encoded": encoded}


def build_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    max_bars: int | None = None,
    segment_len: int = 8,
    workers: int = 4,
    limit: int | None = None,
    log=print,
) -> dict[str, Any]:
    """Parse, split, fit thresholds (train only), encode and save POP909. Returns a summary."""
    from src.data.pop909 import list_song_ids, read_index, resolve_songs_dir

    songs_dir = resolve_songs_dir(raw_dir)
    index = read_index(songs_dir)
    all_ids = list_song_ids(songs_dir)
    ids = [s for s in all_ids if s not in index or index[s].is_simple_duple]
    excluded_meter = sorted(set(all_ids) - set(ids))
    if limit:
        ids = ids[:limit]
    split = split_song_ids(ids, ratios, seed)
    log(f"songs: {len(all_ids)} found, {len(excluded_meter)} excluded (meter), split sizes "
        f"{ {k: len(v) for k, v in split.items()} }")

    # Per-song cache: an interrupted build (e.g. a Colab disconnect) resumes where it stopped.
    import pickle

    out = Path(out_dir)
    cache = out / ".cache" / f"max_bars_{max_bars}"
    cache.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for sid in ids:
        f = cache / f"{sid}.pkl"
        if f.exists():
            with f.open("rb") as fh:
                results[sid] = pickle.load(fh)
    jobs = [(str(songs_dir), sid, max_bars) for sid in ids if sid not in results]
    if results:
        log(f"resuming: {len(results)} songs cached, {len(jobs)} to process")

    def _store(res: dict) -> None:
        results[res["song_id"]] = res
        tmp = cache / f"{res['song_id']}.tmp"
        with tmp.open("wb") as fh:
            pickle.dump(res, fh)
        tmp.replace(cache / f"{res['song_id']}.pkl")

    if workers > 1 and jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(_process_song, jobs, chunksize=4):
                _store(res)
    else:
        for job in jobs:
            _store(_process_song(job))
    failures = {sid: r["error"] for sid, r in results.items() if "error" in r}
    for sid, err in failures.items():
        log(f"  skipped {sid}: {err}")

    # ---- thresholds from TRAINING songs only
    values: dict[str, list[float]] = {"tempo_bpm": [], "onsets_per_bar": [], "mean_velocity": [], "melody_pitch": []}
    for sid in split["train"]:
        r = results.get(sid)
        if r is None or "error" in r:
            continue
        values["tempo_bpm"].append(r["meta"]["tempo_bpm"])
        notes = _array_to_notes(r["notes"])
        song = Song(sid, notes, r["meta"]["tempo_bpm"], r["meta"]["n_bars"])
        for s, e in segment_bars(song.n_bars, segment_len):
            seg = song.notes_in_bars(s, e)
            if len(seg) >= 4:
                m = measure(seg, e - s)
                for k in ("onsets_per_bar", "mean_velocity", "melody_pitch"):
                    values[k].append(m[k])
    thresholds = fit_thresholds(values)
    log(f"thresholds (train only): {thresholds.to_dict()}")

    # ---- save
    summary: dict[str, Any] = {
        "seed": seed, "ratios": list(ratios), "segment_len": segment_len, "max_bars": max_bars,
        "excluded_meter": excluded_meter, "failures": failures, "splits": {},
    }
    for split_name in SPLITS:
        kept = [sid for sid in split[split_name] if sid in results and "error" not in results[sid]]
        np.savez_compressed(out / f"{split_name}_notes.npz", **{sid: results[sid]["notes"] for sid in kept})
        for name in TOKENIZER_NAMES:
            arrays = {}
            for sid in kept:
                toks, bars = results[sid]["encoded"][name]
                arrays[f"{sid}_tokens"] = toks
                arrays[f"{sid}_bars"] = bars
            np.savez_compressed(out / f"{split_name}_{name}.npz", **arrays)
        save_json([results[sid]["meta"] for sid in kept], out / f"{split_name}_meta.json")
        summary["splits"][split_name] = {
            "songs": len(kept),
            "bars": int(sum(results[s]["meta"]["n_bars"] for s in kept)),
            "notes": int(sum(results[s]["meta"]["n_notes"] for s in kept)),
            "tokens": {name: int(sum(len(results[s]["encoded"][name][0]) for s in kept)) for name in TOKENIZER_NAMES},
        }
    save_json(thresholds.to_dict(), out / "thresholds.json")
    save_json({k: [s for s in v if s not in failures] for k, v in split.items()}, out / "split.json")
    save_json(summary, out / "summary.json")
    return summary


# =========================================================================== online dataset

@dataclass
class Window:
    song: int        # index into the split's song list
    start_bar: int
    end_bar: int     # exclusive


class MusicTextDataset:
    """Bar-aligned (music window, prompt, labels) examples for one split and one tokenizer."""

    def __init__(
        self,
        processed_dir: str | Path,
        split: str = "train",
        tokenizer: str = "cp_remi",
        max_seq_len: int = 512,
        max_window_bars: int = 32,
        hop_bars: int | None = None,
        transpose_range: tuple[int, int] = (-5, 6),
        augment: bool | None = None,
        seed: int = 42,
        p_mention: float = 0.7,
    ) -> None:
        self.dir = Path(processed_dir)
        self.split = split
        self.tokenizer_name = tokenizer
        self.tokenizer = get_tokenizer(tokenizer)
        self.is_compound = isinstance(self.tokenizer, CPREMITokenizer)
        self.max_seq_len = max_seq_len
        self.augment = (split == "train") if augment is None else augment
        self.transpose_range = transpose_range
        self.seed = seed
        self.p_mention = p_mention
        self.epoch = 0
        self.thresholds = Thresholds.from_dict(load_json(self.dir / "thresholds.json"))

        self.meta: list[dict] = load_json(self.dir / f"{split}_meta.json")
        tok_npz = np.load(self.dir / f"{split}_{tokenizer}.npz")
        notes_npz = np.load(self.dir / f"{split}_notes.npz")
        self.tokens = [tok_npz[f"{m['song_id']}_tokens"] for m in self.meta]
        self.bar_index = [tok_npz[f"{m['song_id']}_bars"] for m in self.meta]
        self.songs = [
            Song(m["song_id"], _array_to_notes(notes_npz[m["song_id"]]), m["tempo_bpm"], m["n_bars"],
                 meta={"annotated_keys": m["annotated_keys"], "main_key": m["main_key"]})
            for m in self.meta
        ]
        self.prefix = [self.tokens[i][:2] for i in range(len(self.meta))]   # BOS, TEMPO
        # token span of each bar: bar_starts[b] .. bar_starts[b+1]
        self.bar_starts = []
        for toks, bars in zip(self.tokens, self.bar_index):
            n_bars = int(bars.max())  # EOS carries n_bars
            starts = np.searchsorted(bars, np.arange(n_bars + 1), side="left")
            self.bar_starts.append(starts)

        hop = hop_bars if hop_bars is not None else (8 if split == "train" else None)
        self.windows = self._make_windows(max_window_bars, hop)

    # ------------------------------------------------------------------ windows
    def _window_end(self, song: int, start: int, max_bars: int) -> int:
        """Largest end bar so that prefix + bars [start, end) (+ EOS if song ends) fit max_seq_len."""
        starts = self.bar_starts[song]
        n_bars = len(starts) - 1
        budget = self.max_seq_len - 2  # BOS + TEMPO
        end = start
        while end < min(n_bars, start + max_bars):
            length = starts[end + 1] - starts[start] + (1 if end + 1 == n_bars else 0)
            if length > budget:
                break
            end += 1
        return max(end, start + 1)  # always at least one bar (truncated later if a bar is huge)

    def _make_windows(self, max_bars: int, hop: int | None) -> list[Window]:
        windows = []
        for s, starts in enumerate(self.bar_starts):
            n_bars = len(starts) - 1
            b = 0
            while b < n_bars:
                e = self._window_end(s, b, max_bars)
                windows.append(Window(s, b, e))  # kept even if short: every bar must be covered
                if e >= n_bars:
                    break
                b = b + min(hop, e - b) if hop else e  # never skip bars, even when windows are short
        return windows

    def set_epoch(self, epoch: int) -> None:
        """Changes the random prompt/transposition stream for training (call once per epoch)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.windows)

    # ------------------------------------------------------------------ examples
    def window_tokens(self, w: Window) -> np.ndarray:
        starts = self.bar_starts[w.song]
        body = self.tokens[w.song][starts[w.start_bar] : starts[w.end_bar]]
        n_bars = len(starts) - 1
        seq = np.concatenate([self.prefix[w.song], body])
        if w.end_bar == n_bars:
            seq = np.concatenate([seq, self.tokens[w.song][-1:]])  # EOS
        return seq[: self.max_seq_len + 1]

    def __getitem__(self, i: int) -> dict[str, Any]:
        w = self.windows[i]
        song = self.songs[w.song]
        rng = random.Random(stable_seed(self.seed, self.split, self.epoch if self.augment else 0, i))
        seq = self.window_tokens(w)
        attrs = compute_attributes(song, w.start_bar, w.end_bar, thresholds=self.thresholds)

        shift = 0
        if self.augment:
            lo_pitch, hi_pitch = self._pitch_range(w)
            lo = max(self.transpose_range[0], 21 - lo_pitch)
            hi = min(self.transpose_range[1], 108 - hi_pitch)
            shift = rng.randint(lo, hi) if lo <= hi else 0
            if shift:
                seq = self.tokenizer.transpose(seq, shift)
                attrs = transpose_attributes(attrs, shift, self.thresholds)

        prompt = build_prompt(attrs, rng, "train" if self.split == "train" else "test", self.p_mention)
        return {
            "input": seq[:-1],
            "target": seq[1:],
            "prompt": prompt.text,
            "mentioned": prompt.mentioned,
            "attr_targets": mentioned_targets(prompt),      # -1 = not mentioned
            "window_attrs": attrs.targets(),                # all attributes of the window
            "song_id": song.song_id,
            "start_bar": w.start_bar,
            "end_bar": w.end_bar,
            "shift": shift,
        }

    def _pitch_range(self, w: Window) -> tuple[int, int]:
        notes = self.songs[w.song].notes_in_bars(w.start_bar, w.end_bar)
        if not notes:
            return 60, 60
        pitches = [n.pitch for n in notes]
        return min(pitches), max(pitches)


# =========================================================================== batching

def collate(batch: list[dict[str, Any]], pad_value: int = 0) -> dict[str, Any]:
    """Pad to the longest sequence. Compound tokens -> (B, T, 6); flat -> (B, T). NumPy only."""
    lengths = [len(b["input"]) for b in batch]
    t_max = max(lengths)
    shape = (len(batch), t_max) + tuple(batch[0]["input"].shape[1:])
    inputs = np.full(shape, pad_value, dtype=np.int64)
    targets = np.full(shape, pad_value, dtype=np.int64)
    mask = np.zeros((len(batch), t_max), dtype=bool)
    for i, b in enumerate(batch):
        n = lengths[i]
        inputs[i, :n] = b["input"]
        targets[i, :n] = b["target"]
        mask[i, :n] = True
    attr_names = list(batch[0]["attr_targets"])
    return {
        "input": inputs,
        "target": targets,
        "mask": mask,
        "prompts": [b["prompt"] for b in batch],
        "attr_targets": {k: np.array([b["attr_targets"][k] for b in batch], dtype=np.int64) for k in attr_names},
        "window_attrs": {k: np.array([b["window_attrs"][k] for b in batch], dtype=np.int64) for k in batch[0]["window_attrs"]},
        "song_ids": [b["song_id"] for b in batch],
    }


def to_torch(batch: dict[str, Any], device: str = "cpu") -> dict[str, Any]:
    """Convert a collated NumPy batch to torch tensors on ``device``."""
    import torch

    def conv(x):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).to(device)
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        return x

    return {k: conv(v) for k, v in batch.items()}
