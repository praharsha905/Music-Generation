"""Attribute-grounded natural language prompt builder with disjoint train/test synonyms."""

from __future__ import annotations

import random
from typing import Any

from src.data.midi_parser import PITCH_NAMES

# Attribute class vocabularies for multi-task NLP supervision
TEMPO_CLASSES = ("slow", "medium", "fast")
MODE_CLASSES = ("major", "minor")
DENSITY_CLASSES = ("sparse", "moderate", "dense")
MOOD_CLASSES = ("happy", "calm", "sad", "tense")
VELOCITY_CLASSES = ("soft", "moderate", "energetic")

TRAIN_SYNONYMS: dict[str, dict[str, list[str]]] = {
    "tempo_bucket": {
        "slow": ["slow", "relaxed", "gentle-paced"],
        "medium": ["moderate-tempo", "steady", "mid-paced"],
        "fast": ["fast", "upbeat", "driving"],
    },
    "mood": {
        "happy": ["happy", "cheerful", "bright"],
        "calm": ["calm", "peaceful", "serene"],
        "sad": ["sad", "sorrowful", "emotional"],
        "tense": ["tense", "dramatic", "intense"],
    },
    "density_bucket": {
        "sparse": ["sparse", "open", "light"],
        "moderate": ["balanced", "flowing", "moderate"],
        "dense": ["dense", "rich", "intricate"],
    },
    "velocity_bucket": {
        "soft": ["soft", "quiet", "tender"],
        "moderate": ["warm", "expressive", "natural"],
        "energetic": ["energetic", "powerful", "bold"],
    },
    "register_bucket": {
        "low": ["deep", "low-register"],
        "mid": ["mid-range", "warm-register"],
        "high": ["bright-register", "high"],
    },
}

# Strictly held-out phrasing/synonym set used only for val/test evaluation
TEST_SYNONYMS: dict[str, dict[str, list[str]]] = {
    "tempo_bucket": {
        "slow": ["unhurried", "leisurely", "ballad-tempo"],
        "medium": ["walking-pace", "groove-paced", "measured"],
        "fast": ["brisk", "lively", "energetic-tempo"],
    },
    "mood": {
        "happy": ["joyful", "uplifting", "sunny"],
        "calm": ["tranquil", "soothing", "dreamy"],
        "sad": ["melancholic", "heartbroken", "wistful"],
        "tense": ["restless", "urgent", "moody"],
    },
    "density_bucket": {
        "sparse": ["minimalist", "airy", "delicate"],
        "moderate": ["well-paced", "structured", "layered"],
        "dense": ["busy", "ornate", "full-textured"],
    },
    "velocity_bucket": {
        "soft": ["gentle", "hushed", "delicate-touch"],
        "moderate": ["smooth", "clear", "even"],
        "energetic": ["punchy", "forceful", "vibrant"],
    },
    "register_bucket": {
        "low": ["bass-heavy", "low-pitched"],
        "mid": ["centered", "comfortable-range"],
        "high": ["soaring", "upper-register"],
    },
}

TRAIN_TEMPLATES = [
    "Compose a {mood}, {tempo} pop arrangement in {key} {mode} with {density} notes and {velocity} piano accompaniment.",
    "A {tempo} {mood} pop song in {key} {mode}, featuring a {register} melody and {density} texture.",
    "Generate {velocity}, {mood} multi-track pop piano music at a {tempo} pace in {key} {mode}.",
    "{mood} pop instrumental in {key} {mode} with {density} phrasing and a {tempo} groove.",
]

TEST_TEMPLATES = [
    "Write a {tempo} pop piece with a {mood} atmosphere in {key} {mode}, using {velocity} dynamics and {density} accompaniment.",
    "Create an instrumental pop track feeling {mood} and {tempo} in {key} {mode}, with a {register} lead line.",
    "Play something {mood} and {velocity} in {key} {mode} at a {tempo} speed with {density} arrangement.",
]


def transpose_attributes(attrs: dict[str, Any], semitones: int) -> dict[str, Any]:
    """Update key attributes consistently when transposing a song by semitones."""
    if semitones == 0:
        return dict(attrs)
    out = dict(attrs)
    new_root = (int(attrs.get("key_root", 0)) + semitones) % 12
    out["key_root"] = new_root
    out["key_name"] = PITCH_NAMES[new_root]
    return out


def build_prompt(
    attrs: dict[str, Any],
    split: str = "train",
    rng: random.Random | None = None,
) -> str:
    """Create a natural language prompt using train-only or unseen test-only synonyms."""
    r = rng or random
    syn_bank = TRAIN_SYNONYMS if split == "train" else TEST_SYNONYMS
    templates = TRAIN_TEMPLATES if split == "train" else TEST_TEMPLATES

    mood = r.choice(syn_bank["mood"][attrs.get("mood", "calm")])
    tempo = r.choice(syn_bank["tempo_bucket"][attrs.get("tempo_bucket", "medium")])
    density = r.choice(syn_bank["density_bucket"][attrs.get("density_bucket", "moderate")])
    velocity = r.choice(syn_bank["velocity_bucket"][attrs.get("velocity_bucket", "moderate")])
    register = r.choice(syn_bank["register_bucket"][attrs.get("register_bucket", "mid")])
    key = attrs.get("key_name", "C")
    mode = attrs.get("mode", "major")

    template = r.choice(templates)
    return template.format(
        mood=mood,
        tempo=tempo,
        density=density,
        velocity=velocity,
        register=register,
        key=key,
        mode=mode,
    )


def attributes_to_targets(attrs: dict[str, Any]) -> dict[str, int]:
    """Map string attributes to integer class IDs for auxiliary multi-task supervision."""
    return {
        "tempo": TEMPO_CLASSES.index(attrs.get("tempo_bucket", "medium")),
        "mode": MODE_CLASSES.index(attrs.get("mode", "major")),
        "density": DENSITY_CLASSES.index(attrs.get("density_bucket", "moderate")),
        "mood": MOOD_CLASSES.index(attrs.get("mood", "calm")),
        "velocity": VELOCITY_CLASSES.index(attrs.get("velocity_bucket", "moderate")),
    }


def parse_prompt_expected_attributes(prompt: str) -> dict[str, str | None]:
    """Extract explicitly requested attributes from free-form text for evaluation."""
    low = prompt.lower()
    expected: dict[str, str | None] = {
        "tempo_bucket": None,
        "mode": None,
        "density_bucket": None,
        "mood": None,
        "velocity_bucket": None,
    }
    for bank in (TRAIN_SYNONYMS, TEST_SYNONYMS):
        for attr_key, mapping in bank.items():
            if attr_key not in expected or expected[attr_key] is not None:
                continue
            for label, words in mapping.items():
                if any(w in low for w in words):
                    expected[attr_key] = label
                    break
    if expected["mode"] is None:
        if "minor" in low:
            expected["mode"] = "minor"
        elif "major" in low:
            expected["mode"] = "major"
    return expected
