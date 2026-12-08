from pathlib import Path

from src.data.pop909 import is_available, list_song_ids, load_song, parse_key_label, read_index, resolve_songs_dir

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "POP909"


def test_parse_key_label():
    assert parse_key_label("Gb:maj") == (6, "major")
    assert parse_key_label("A:min") == (9, "minor")
    assert parse_key_label("N") is None


def test_real_song_001_if_available():
    if not is_available(RAW):
        print("  (POP909 not downloaded; skipped)")
        return
    songs = resolve_songs_dir(RAW)
    assert len(list_song_ids(songs)) == 909
    index = read_index(songs)
    assert sum(m.is_simple_duple for m in index.values()) == 857
    song = load_song(songs, "001")
    assert song.notes and song.n_bars > 16
    assert song.meta["quantization_error_beats"] < 0.02
    assert song.meta["main_key"] is not None and song.meta["chords"]
    assert {n.track for n in song.notes} == {0, 1, 2}
