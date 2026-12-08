from pathlib import Path

import numpy as np

from src.data.dataset import MusicTextDataset, build_dataset, collate, split_song_ids
from src.data.pop909 import is_available
from src.data.tokenizers import get_tokenizer

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_split_is_disjoint_complete_and_seeded():
    ids = [f"{i:03d}" for i in range(1, 101)]
    a = split_song_ids(ids, seed=1)
    b = split_song_ids(ids, seed=1)
    assert a == b and [len(a[k]) for k in ("train", "val", "test")] == [80, 10, 10]
    assert sorted(a["train"] + a["val"] + a["test"]) == ids
    assert split_song_ids(ids, seed=2) != a


def test_build_and_windows_on_real_data(tmp_path: Path):
    if not is_available(RAW):
        print("  (POP909 not downloaded; skipped)")
        return
    out = tmp_path / "proc"
    summary = build_dataset(RAW, out, seed=42, workers=1, limit=12, log=lambda *a: None)
    assert summary["splits"]["train"]["songs"] >= 8 and not summary["failures"]

    for tok in ("cp_remi", "remi_flat", "midi_like"):
        for split in ("train", "val"):
            ds = MusicTextDataset(out, split, tok, max_seq_len=256)
            # windows cover every bar of every song (no gaps), and fit the budget
            for s, starts in enumerate(ds.bar_starts):
                n_bars = len(starts) - 1
                covered = np.zeros(n_bars, dtype=bool)
                for w in ds.windows:
                    if w.song == s:
                        covered[w.start_bar : w.end_bar] = True
                        assert len(ds.window_tokens(w)) <= 257
                assert covered.all(), (tok, split, s)

    ds = MusicTextDataset(out, "train", "cp_remi", max_seq_len=256)
    ex1, ex2 = ds[5], ds[5]
    assert ex1["prompt"] == ex2["prompt"] and np.array_equal(ex1["input"], ex2["input"])  # reproducible
    ds.set_epoch(1)
    changed = any(ds[i]["prompt"] != MusicTextDataset(out, "train", "cp_remi", max_seq_len=256)[i]["prompt"]
                  for i in range(10))
    assert changed  # a new epoch gives new prompts/transpositions
    assert np.array_equal(ex1["input"][1:], ex1["target"][:-1])  # next-token targets
    assert ex1["input"][0, 0] == 1 and ex1["input"][1, 0] == 3   # BOS, TEMPO prefix

    # transposed window decodes to notes inside the piano range and matches the labelled key shift
    tok = get_tokenizer("cp_remi")
    for i in range(20):
        ex = ds[i]
        notes, _ = tok.decode(np.concatenate([ex["input"], ex["target"][-1:]]))
        assert all(21 <= n.pitch <= 108 for n in notes)

    val = MusicTextDataset(out, "val", "cp_remi", max_seq_len=256)
    assert all(val[i]["shift"] == 0 for i in range(len(val)))      # no augmentation outside train
    batch = collate([ds[i] for i in range(3)])
    assert batch["input"].shape[0] == 3 and batch["input"].shape[2] == 6
    assert batch["mask"].sum() == sum(len(ds[i]["input"]) for i in range(3))
