"""Import independently written prompts from assets/freeform_raw/*.txt into the free-form test set.

Each raw file is one writer (file stem = anonymous source id, e.g. friend_1). Accepted line format:
    Prompt: "<text>"  Speed: slow | Mood: sad | Busy: sparse | Loudness: soft | Pitch: - | Key: A minor
(the label part may be on the same line or the next line).

One objective rule is applied to every writer: a key ROOT is kept only if the prompt text itself
names that key (no model can infer "C" from "cheerful"); major/minor is kept as labelled, since
mood words can imply it. The writer's full answers are stored under ``intended`` for reference.
Author-written prompts (source "author") are kept unchanged. Safe to re-run.

Usage:  python scripts/import_freeform.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pop909 import PITCH_CLASSES  # noqa: E402

RAW_DIR = ROOT / "assets" / "freeform_raw"
OUT = ROOT / "assets" / "prompts_freeform_test.json"

FIELD_MAP = {
    "speed": ("tempo", {"slow": "slow", "medium": "medium", "fast": "fast"}),
    "mood": ("mood", {"happy": "happy", "calm": "calm", "sad": "sad", "tense": "tense"}),
    "busy": ("density", {"sparse": "sparse", "medium": "moderate", "busy": "dense"}),
    "loudness": ("dynamics", {"soft": "soft", "medium": "moderate", "loud": "loud"}),
    "pitch": ("register", {"low": "low", "mid": "mid", "high": "high"}),
}
ENTRY_RE = re.compile(r'Prompt:\s*"(?P<text>[^"]+)"\s*(?P<labels>Speed:.*?Key:[^\n]*)', re.S)
KEY_RE = re.compile(r"^(?P<root>[A-G](?:[#b]|-sharp|-flat| sharp| flat)?)?\s*(?P<mode>major|minor)?$", re.I)


def parse_key(value: str) -> tuple[int | None, str | None]:
    value = value.strip()
    if value in ("", "-"):
        return None, None
    m = KEY_RE.match(value)
    if not m:
        raise ValueError(f"Cannot parse key {value!r}")
    root, mode = m.group("root"), m.group("mode")
    pc = None
    if root:
        name = root[0].upper() + root[1:].lower().replace("-sharp", "#").replace(" sharp", "#")
        name = name.replace("-flat", "b").replace(" flat", "b")
        pc = PITCH_CLASSES[name]
    return pc, (mode.lower() if mode else None)


def key_named_in_text(text: str, pc: int) -> bool:
    names = [n for n, v in PITCH_CLASSES.items() if v == pc]
    spelled = {n: [n] for n in names}
    for n in names:
        if n.endswith("#"):
            spelled[n] += [n[0] + "-sharp", n[0] + " sharp"]
        if len(n) == 2 and n.endswith("b"):
            spelled[n] += [n[0] + "-flat", n[0] + " flat"]
    pattern = "|".join(re.escape(s) for v in spelled.values() for s in v)
    return re.search(rf"(?<![A-Za-z])({pattern})\s+(major|minor)\b", text, re.I) is not None


def parse_file(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    items = []
    for m in ENTRY_RE.finditer(raw):
        text = " ".join(m.group("text").split())
        intended: dict = {}
        mentioned: dict = {}
        for part in m.group("labels").split("|"):
            if ":" not in part:
                continue
            field, value = (x.strip() for x in part.split(":", 1))
            field, value = field.lower(), value.strip().lower() if field.lower() != "key" else value.strip()
            if field == "key":
                pc, mode = parse_key(value)
                if mode:
                    intended["mode"] = mentioned["mode"] = mode
                if pc is not None:
                    intended["key"] = pc
                    if key_named_in_text(text, pc):
                        mentioned["key"] = pc
            elif field in FIELD_MAP and value not in ("", "-"):
                attr, mapping = FIELD_MAP[field]
                if value not in mapping:
                    raise ValueError(f"{path.name}: unknown {field} value {value!r} in {text!r}")
                intended[attr] = mentioned[attr] = mapping[value]
        items.append({"text": text, "mentioned": mentioned, "intended": intended})
    return items


def main() -> None:
    data = json.loads(OUT.read_text(encoding="utf-8"))
    kept = [p for p in data["prompts"] if p.get("source", "author") == "author"]
    for p in kept:
        p["source"] = "author"
    added = []
    for path in sorted(RAW_DIR.glob("*.txt")):
        items = parse_file(path)
        for i, item in enumerate(items):
            added.append({"id": f"{path.stem}_{i:03d}", "source": path.stem, **item})
        dropped = sum("key" in it["intended"] and "key" not in it["mentioned"] for it in items)
        print(f"{path.name}: {len(items)} prompts ({dropped} key roots dropped: not named in the text)")
    data["prompts"] = kept + added
    data["version"] = int(data.get("version", 1)) + (0 if not added else 1)
    data["description"] = (
        "Human-style test prompts not produced by the templates. source='author': written by the "
        "authors; other sources: written independently by volunteers who labelled their own intent. "
        "A key root counts only if named in the text; 'intended' keeps the writer's full answers. "
        "Key roots: 0=C ... 11=B."
    )
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"total prompts: {len(data['prompts'])} (author {len(kept)}, independent {len(added)})")


if __name__ == "__main__":
    main()
