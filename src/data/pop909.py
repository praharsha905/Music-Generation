"""POP909-specific helpers: download, song discovery, metadata and annotation readers.

POP909 folder layout (per song ``NNN/``): ``NNN.mid`` (MELODY/BRIDGE/PIANO tracks),
``beat_midi.txt`` (time_sec, 2-beat flag, downbeat flag), ``chord_midi.txt`` (start, end, label),
``key_audio.txt`` (start, end, key; audio time base), ``versions/`` (alternate arrangements).
``index.xlsx`` lists num_beats_per_measure / num_quavers_per_beat per song.
"""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

POP909_URL = "https://github.com/music-x-lab/POP909-Dataset.git"
PITCH_CLASSES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
                 "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}


def download_pop909(dest: str | Path) -> Path:
    """Shallow-clone the POP909 repository into ``dest`` (skips if already present).

    Returns the folder that contains the numbered song folders.
    """
    dest = Path(dest)
    songs_dir = dest / "POP909"
    if songs_dir.is_dir() and any(songs_dir.glob("[0-9][0-9][0-9]")):
        return songs_dir
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", POP909_URL, str(dest / "_repo")], check=True)
    (dest / "_repo" / "POP909").rename(songs_dir)
    return songs_dir


def is_available(raw_dir: str | Path) -> bool:
    try:
        resolve_songs_dir(raw_dir)
        return True
    except FileNotFoundError:
        return False


def resolve_songs_dir(raw_dir: str | Path) -> Path:
    """Accept either the folder holding ``001/..`` or a parent that contains ``POP909/``."""
    raw_dir = Path(raw_dir)
    for cand in (raw_dir, raw_dir / "POP909", raw_dir / "POP909" / "POP909"):
        if cand.is_dir() and any(cand.glob("[0-9][0-9][0-9]")):
            return cand
    raise FileNotFoundError(f"No POP909 song folders (001, 002, ...) found under {raw_dir}")


@dataclass
class SongMeta:
    song_id: str
    name: str = ""
    artist: str = ""
    beats_per_measure: int = 2     # POP909 counts 4/4 as 2 "beats" of 2 quavers
    quavers_per_beat: int = 2

    @property
    def is_simple_duple(self) -> bool:
        """True for songs on a straight 4/4 (simple duple) grid — the ones we keep."""
        return self.beats_per_measure == 2 and self.quavers_per_beat == 2


def read_index(songs_dir: str | Path) -> dict[str, SongMeta]:
    """Read ``index.xlsx`` with the standard library (no openpyxl needed)."""
    path = Path(songs_dir) / "index.xlsx"
    if not path.exists():
        return {}
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str]] = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        vals = []
        for c in row.findall("m:c", ns):
            inline = c.find("m:is", ns)
            v = c.find("m:v", ns)
            if inline is not None:
                vals.append("".join(t.text or "" for t in inline.iter(f"{{{ns['m']}}}t")))
            elif v is not None and c.get("t") == "s":
                vals.append(shared[int(v.text)])
            else:
                vals.append(v.text if v is not None else "")
        rows.append(vals)
    header = rows[0]
    col = {name: i for i, name in enumerate(header)}
    out: dict[str, SongMeta] = {}
    for r in rows[1:]:
        sid = str(r[col["song_id"]]).zfill(3)
        out[sid] = SongMeta(
            song_id=sid,
            name=r[col.get("name", 1)],
            artist=r[col.get("artist", 2)],
            beats_per_measure=int(float(r[col["num_beats_per_measure"]])),
            quavers_per_beat=int(float(r[col["num_quavers_per_beat"]])),
        )
    return out


def list_song_ids(songs_dir: str | Path) -> list[str]:
    """Numbered song folders that contain a primary MIDI (``versions/`` are ignored)."""
    songs_dir = Path(songs_dir)
    return sorted(p.name for p in songs_dir.glob("[0-9][0-9][0-9]") if (p / f"{p.name}.mid").exists())


@dataclass
class BeatAnnotation:
    times: list[float]
    downbeats: list[bool]


def read_beats(song_dir: str | Path) -> BeatAnnotation:
    """``beat_midi.txt``: columns = time (s), 2-beat flag, downbeat flag (1.0 on bar starts)."""
    times, downs = [], []
    with (Path(song_dir) / "beat_midi.txt").open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                times.append(float(parts[0]))
                downs.append(float(parts[2]) == 1.0)
    return BeatAnnotation(times, downs)


@dataclass
class ChordSpan:
    start: float
    end: float
    label: str   # e.g. "B:maj", "N" for no chord


def read_chords(song_dir: str | Path) -> list[ChordSpan]:
    """``chord_midi.txt`` (MIDI time base, seconds)."""
    spans = []
    with (Path(song_dir) / "chord_midi.txt").open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                spans.append(ChordSpan(float(parts[0]), float(parts[1]), parts[2]))
    return spans


@dataclass
class KeyAnnotation:
    """Annotated keys for a song as (root pitch class, mode) with their total durations (s).

    ``key_audio.txt`` uses the *audio* time base, which is not aligned with the MIDI, so we
    keep only *which* keys occur and how long; segment keys are then chosen among these.
    """

    keys: list[tuple[int, str]] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)

    @property
    def main_key(self) -> tuple[int, str] | None:
        if not self.keys:
            return None
        return self.keys[max(range(len(self.keys)), key=lambda i: self.durations[i])]


def parse_key_label(label: str) -> tuple[int, str] | None:
    """'Gb:maj' -> (6, 'major'); returns None if unparseable."""
    if ":" not in label:
        return None
    root, quality = label.split(":", 1)
    if root not in PITCH_CLASSES:
        return None
    mode = "minor" if quality.lower().startswith("min") else "major"
    return PITCH_CLASSES[root], mode


def read_keys(song_dir: str | Path) -> KeyAnnotation:
    totals: dict[tuple[int, str], float] = {}
    path = Path(song_dir) / "key_audio.txt"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    key = parse_key_label(parts[2])
                    if key is not None:
                        totals[key] = totals.get(key, 0.0) + max(0.0, float(parts[1]) - float(parts[0]))
    keys = list(totals)
    return KeyAnnotation(keys, [totals[k] for k in keys])


def load_song(songs_dir: str | Path, song_id: str, max_bars: int | None = None):
    """Parse one POP909 song aligned to its annotated downbeats, with chords and keys attached.

    ``song.meta`` gains: ``chords`` [(start_step, end_step, label)], ``annotated_keys``
    [(root, mode, seconds)], ``main_key`` (root, mode) and ``first_downbeat_index``.
    """
    import numpy as np

    from src.data.midi_io import parse_midi, seconds_to_beats

    song_dir = Path(songs_dir) / song_id
    beats = read_beats(song_dir)
    song = parse_midi(
        song_dir / f"{song_id}.mid",
        song_id=song_id,
        beat_times=beats.times,
        downbeat_flags=beats.downbeats,
        max_bars=max_bars,
    )
    first_down = next((i for i, d in enumerate(beats.downbeats) if d), 0)
    offset = song.meta.get("pickup_bars", 0) * song.steps_per_bar

    chords = []
    spans = read_chords(song_dir) if (song_dir / "chord_midi.txt").exists() else []
    if spans:
        bt = np.asarray(beats.times)
        st = seconds_to_beats(np.array([c.start for c in spans]), bt) - first_down
        en = seconds_to_beats(np.array([c.end for c in spans]), bt) - first_down
        for c, s, e in zip(spans, st, en):
            s_step = int(round(s * song.steps_per_beat)) + offset
            e_step = int(round(e * song.steps_per_beat)) + offset
            if e_step > s_step and e_step > 0:
                chords.append((max(0, s_step), e_step, c.label))

    keys = read_keys(song_dir)
    song.meta.update(
        {
            "first_downbeat_index": first_down,
            "chords": chords,
            "annotated_keys": [(r, m, round(d, 2)) for (r, m), d in zip(keys.keys, keys.durations)],
            "main_key": keys.main_key,
        }
    )
    return song
