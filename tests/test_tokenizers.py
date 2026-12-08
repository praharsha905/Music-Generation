import numpy as np

from src.data.midi_io import Note
from src.data.tokenizers import (
    CPREMITokenizer,
    get_tokenizer,
    normalize_notes,
    tempo_to_bin,
    bin_to_tempo,
)

NAMES = ("cp_remi", "remi_flat", "midi_like")


def _notes():
    return [
        Note(0, 4, 60, 80, 0), Note(0, 16, 48, 70, 2), Note(0, 16, 55, 70, 2),
        Note(4, 2, 62, 81, 0), Note(6, 10, 64, 100, 1), Note(20, 3, 67, 50, 0),   # bar 1
        Note(48, 40, 36, 90, 2),                                                    # bar 3, long note
    ]


def _key(notes):
    return sorted((n.onset, n.duration, n.pitch, n.velocity, n.track) for n in notes)


def test_round_trip_all_tokenizers():
    ref = _key(normalize_notes(_notes()))
    for name in NAMES:
        tok = get_tokenizer(name)
        enc = tok.encode(_notes(), 92.0, n_bars=5)
        notes, tempo = tok.decode(enc.tokens)
        assert _key(notes) == ref, name
        assert tempo == bin_to_tempo(tempo_to_bin(92.0)) == 90.0
        assert len(enc.tokens) == len(enc.bar_index)


def test_cp_structure_and_bar_index():
    tok = CPREMITokenizer()
    enc = tok.encode(_notes(), 100.0, n_bars=5)
    fam = enc.tokens[:, 0]
    assert fam[0] == tok.BOS and fam[1] == tok.TEMPO and fam[-1] == tok.EOS
    assert (fam == tok.BAR).sum() == 5                     # empty bars 2 and 4 still get a BAR
    assert list(enc.bar_index[fam == tok.BAR]) == [0, 1, 2, 3, 4]
    note_rows = enc.tokens[fam == tok.NOTE]
    assert len(note_rows) == 7 and note_rows[:, 1:].min() >= 1
    for slot, size in enumerate(tok.vocab_sizes):
        assert enc.tokens[:, slot].max() < size


def test_sequence_lengths_ordering():
    lens = {n: len(get_tokenizer(n).encode(_notes(), 100.0).tokens) for n in NAMES}
    assert lens["cp_remi"] < lens["midi_like"] and lens["cp_remi"] < lens["remi_flat"]


def test_transpose_tokens_equals_transposed_notes():
    for name in NAMES:
        tok = get_tokenizer(name)
        enc = tok.encode(_notes(), 100.0)
        shifted = [Note(n.onset, n.duration, n.pitch + 5, n.velocity, n.track) for n in _notes()]
        want = tok.encode(shifted, 100.0).tokens
        assert np.array_equal(tok.transpose(enc.tokens, 5), want), name


def test_transpose_out_of_range_raises():
    for name in NAMES:
        tok = get_tokenizer(name)
        enc = tok.encode([Note(0, 4, 106, 80, 0)], 100.0)
        try:
            tok.transpose(enc.tokens, 5)
        except ValueError:
            continue
        raise AssertionError(f"{name} accepted an out-of-range transposition")


def test_overlap_trimming():
    notes = normalize_notes([Note(0, 8, 60, 80, 0), Note(4, 4, 60, 80, 0)])
    assert notes[0].duration == 4 and notes[1].onset == 4


def test_lenient_decode_of_malformed_cp():
    tok = CPREMITokenizer()
    junk = np.array([[1, 0, 0, 0, 0, 0], [5, 3, 1, 40, 2, 5], [4, 0, 0, 0, 0, 0],
                     [5, 0, 1, 40, 2, 5], [5, 3, 1, 40, 2, 5]])
    notes, _ = tok.decode(junk)   # NOTE before any BAR and NOTE with empty position are skipped
    assert len(notes) == 1 and notes[0].onset == 2
