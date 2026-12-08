"""Text prompts built from attributes, with disjoint train/test wording and partial specification.

* Every prompt records exactly which attributes it mentions (``Prompt.mentioned``). Training heads
  and adherence metrics use only those, so nothing is ever scored against an attribute the prompt
  did not ask for, and no text parser is needed at evaluation time.
* Train and test use disjoint synonyms *and* disjoint sentence frames.
* Prompts mention a random subset of attributes, as real users do.
* A separate author-written free-form test set lives in ``assets/prompts_freeform_test.json``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.attributes import PITCH_NAMES, Attributes

ATTRIBUTE_NAMES = ("tempo", "key", "mode", "density", "dynamics", "register", "mood")
FREEFORM_PATH = Path(__file__).resolve().parents[2] / "assets" / "prompts_freeform_test.json"

WORDS: dict[str, dict[str, dict[str, list[str]]]] = {
    "train": {
        "tempo": {
            "slow": ["slow", "relaxed", "gentle-paced", "laid-back"],
            "medium": ["mid-tempo", "steady", "moderately paced"],
            "fast": ["fast", "upbeat", "driving", "quick"],
        },
        "mood": {
            "happy": ["happy", "cheerful", "bright", "joyful"],
            "calm": ["calm", "peaceful", "serene", "gentle"],
            "sad": ["sad", "sorrowful", "melancholy", "tearful"],
            "tense": ["tense", "dramatic", "intense", "anxious"],
        },
        "density": {
            "sparse": ["sparse", "minimal", "open", "light"],
            "moderate": ["balanced", "moderately busy", "flowing"],
            "dense": ["dense", "busy", "rich", "intricate"],
        },
        "dynamics": {
            "soft": ["soft", "quiet", "tender"],
            "moderate": ["medium-volume", "even", "natural"],
            "loud": ["loud", "powerful", "forceful"],
        },
        "register": {
            "low": ["low", "deep"],
            "mid": ["mid-range", "middle-register"],
            "high": ["high", "high-pitched"],
        },
    },
    "test": {
        "tempo": {
            "slow": ["unhurried", "leisurely", "ballad-like"],
            "medium": ["walking-pace", "cruising", "measured"],
            "fast": ["brisk", "lively", "racing"],
        },
        "mood": {
            "happy": ["uplifting", "sunny", "playful"],
            "calm": ["tranquil", "soothing", "dreamy"],
            "sad": ["heartbroken", "wistful", "mournful"],
            "tense": ["restless", "urgent", "suspenseful"],
        },
        "density": {
            "sparse": ["airy", "bare", "spacious"],
            "moderate": ["average-density", "normal-texture", "comfortable"],
            "dense": ["crowded", "ornate", "full-textured"],
        },
        "dynamics": {
            "soft": ["hushed", "whispered", "delicate"],
            "moderate": ["mezzo-forte", "restrained", "controlled"],
            "loud": ["punchy", "booming", "strong"],
        },
        "register": {
            "low": ["bass-heavy", "baritone"],
            "mid": ["centered", "alto"],
            "high": ["soaring", "lofty"],
        },
    },
}

# Sentence frames. {desc} = adjective list, {key} = key phrase, {mel} = melody phrase.
FRAMES = {
    "train": [
        "Compose {a} {desc} pop song{key}{mel}.",
        "{A} {desc} pop arrangement{key}{mel}.",
        "Generate {desc} piano pop music{key}{mel}.",
        "Make {a} {desc} instrumental pop track{key}{mel}.",
        "{Desc} pop piece{key}{mel}.",
    ],
    "test": [
        "Write me something {desc}{key}{mel}.",
        "I'd like {a} {desc} tune{key}{mel}, please.",
        "Could you play {a} {desc} melody with accompaniment{key}{mel}?",
        "Need {a} {desc} backing track{key}{mel}.",
    ],
}
KEY_PHRASES = {
    "train": [" in {k} {m}", " in the key of {k} {m}"],
    "test": [", key {k} {m}", ", set in {k} {m}"],
}
MODE_ONLY_PHRASES = {"train": [" in a {m} key"], "test": [", {m} tonality"]}
MELODY_PHRASES = {"train": [" with a {r} melody"], "test": [", lead line {r}"]}


@dataclass
class Prompt:
    text: str
    mentioned: dict[str, Any] = field(default_factory=dict)   # attribute -> class label (or key root)
    split: str = "train"
    source: str = "template"                                   # template / author / friend_N

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "mentioned": self.mentioned, "split": self.split, "source": self.source}


def build_prompt(
    attrs: Attributes,
    rng: random.Random,
    split: str = "train",
    p_mention: float = 0.7,
) -> Prompt:
    """Describe ``attrs`` in words, mentioning a random (non-empty) subset of attributes."""
    if split not in WORDS:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    words = WORDS[split]
    labels = {
        "tempo": attrs.tempo, "mood": attrs.mood, "density": attrs.density,
        "dynamics": attrs.dynamics, "register": attrs.register,
    }

    mentioned: dict[str, Any] = {}
    adjectives: list[str] = []
    for attr in ("mood", "tempo", "density", "dynamics"):
        if rng.random() < p_mention:
            adjectives.append(rng.choice(words[attr][labels[attr]]))
            mentioned[attr] = labels[attr]

    key_mode = rng.random()
    key_phrase = ""
    if key_mode < 0.5:
        key_phrase = rng.choice(KEY_PHRASES[split]).format(k=PITCH_NAMES[attrs.key_root], m=attrs.mode)
        mentioned["key"], mentioned["mode"] = attrs.key_root, attrs.mode
    elif key_mode < 0.8:
        key_phrase = rng.choice(MODE_ONLY_PHRASES[split]).format(m=attrs.mode)
        mentioned["mode"] = attrs.mode

    mel_phrase = ""
    if rng.random() < p_mention * 0.6:
        mel_phrase = rng.choice(MELODY_PHRASES[split]).format(r=rng.choice(words["register"][labels["register"]]))
        mentioned["register"] = labels["register"]

    if not adjectives:  # always say at least one descriptive word
        attr = rng.choice(("mood", "tempo"))
        adjectives.append(rng.choice(words[attr][labels[attr]]))
        mentioned[attr] = labels[attr]

    rng.shuffle(adjectives)
    desc = adjectives[0] if len(adjectives) == 1 else ", ".join(adjectives[:-1]) + " and " + adjectives[-1]
    frame = rng.choice(FRAMES[split])
    article = "an" if desc[:1].lower() in "aeiou" else "a"
    text = frame.format(
        desc=desc, Desc=desc[:1].upper() + desc[1:], a=article, A=article.capitalize(),
        key=key_phrase, mel=mel_phrase,
    )
    return Prompt(" ".join(text.split()), mentioned, split)


def load_freeform_prompts(path: str | Path = FREEFORM_PATH, sources: set[str] | None = None) -> list[Prompt]:
    """Human-style test prompts with gold labels for the attributes they state or imply.

    ``sources`` filters by writer: {"author"} for author-written, or e.g. {"friend_1", "friend_2"}
    for independently written prompts (see scripts/import_freeform.py).
    """
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    prompts = [
        Prompt(item["text"], item["mentioned"], "freeform", item.get("source", "author"))
        for item in data["prompts"]
    ]
    return [p for p in prompts if sources is None or p.source in sources]


def mentioned_targets(prompt: Prompt) -> dict[str, int]:
    """Class ids for mentioned attributes; -1 marks 'not mentioned' (ignored by the loss)."""
    from src.data.attributes import (
        DENSITY_CLASSES, DYNAMICS_CLASSES, MODE_CLASSES, MOOD_CLASSES, REGISTER_CLASSES, TEMPO_CLASSES,
    )

    classes = {
        "tempo": TEMPO_CLASSES, "mode": MODE_CLASSES, "density": DENSITY_CLASSES,
        "dynamics": DYNAMICS_CLASSES, "register": REGISTER_CLASSES, "mood": MOOD_CLASSES,
    }
    out = {}
    for attr in ATTRIBUTE_NAMES:
        value = prompt.mentioned.get(attr)
        if value is None:
            out[attr] = -1
        elif attr == "key":
            out[attr] = int(value)
        else:
            out[attr] = classes[attr].index(value)
    return out
