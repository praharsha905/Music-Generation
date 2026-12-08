import random
import re

from src.data.attributes import Attributes
from src.data.prompts import (
    FRAMES,
    KEY_PHRASES,
    MELODY_PHRASES,
    MODE_ONLY_PHRASES,
    WORDS,
    build_prompt,
    load_freeform_prompts,
    mentioned_targets,
)


def _attrs(**kw):
    base = dict(tempo_bpm=70.0, key_root=9, mode="minor", onsets_per_bar=10.0, mean_velocity=70.0,
                melody_pitch=66.0, tempo="slow", density="sparse", dynamics="soft", register="low",
                mood="sad", n_bars=8, n_notes=80)
    base.update(kw)
    return Attributes(**base)


def _tokens(texts):
    return {t for x in texts for t in re.split(r"[\s\-,.{}]+", x.lower()) if t}


def _bank_tokens(split):
    return _tokens(w for d in WORDS[split].values() for ws in d.values() for w in ws)


def test_train_and_test_vocabularies_share_no_words():
    assert not (_bank_tokens("train") & _bank_tokens("test"))


def test_frames_are_disjoint():
    for table in (FRAMES, KEY_PHRASES, MODE_ONLY_PHRASES, MELODY_PHRASES):
        assert not set(table["train"]) & set(table["test"])


def test_mentioned_labels_match_words_used():
    rng = random.Random(0)
    a = _attrs()
    inverse = {split: {w.lower(): (attr, cls) for attr, d in WORDS[split].items()
                       for cls, ws in d.items() for w in ws} for split in WORDS}
    for split in ("train", "test"):
        for _ in range(300):
            p = build_prompt(a, rng, split)
            assert p.mentioned, "a prompt must mention at least one attribute"
            for word, (attr, cls) in inverse[split].items():
                if re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", p.text.lower()):
                    assert p.mentioned.get(attr) == cls, (p.text, word)
            if "key" in p.mentioned:
                assert "A minor" in p.text
            # nothing from the other split's vocabulary leaks in
            other = "test" if split == "train" else "train"
            assert not (_tokens([p.text]) & (_bank_tokens(other) - _bank_tokens(split)))


def test_prompts_are_deterministic_and_varied():
    a = _attrs()
    texts1 = [build_prompt(a, random.Random(i)).text for i in range(50)]
    texts2 = [build_prompt(a, random.Random(i)).text for i in range(50)]
    assert texts1 == texts2 and len(set(texts1)) > 30


def test_mentioned_targets_masks_unmentioned():
    rng = random.Random(3)
    p = build_prompt(_attrs(), rng)
    t = mentioned_targets(p)
    for attr, cid in t.items():
        assert (cid == -1) == (attr not in p.mentioned)


def test_freeform_prompts_load_and_are_valid():
    prompts = load_freeform_prompts()
    assert len(prompts) >= 50
    for p in prompts:
        t = mentioned_targets(p)          # raises if a label is not a valid class
        assert any(v >= 0 for v in t.values()), p.text


def test_freeform_sources_and_key_rule():
    from scripts.import_freeform import key_named_in_text, parse_key

    authors = load_freeform_prompts(sources={"author"})
    independent = [p for p in load_freeform_prompts() if p.source != "author"]
    assert len(authors) == 60 and len(independent) >= 40
    assert parse_key("B-flat major") == (10, "major") and parse_key("F-sharp minor") == (6, "minor")
    assert parse_key("minor") == (None, "minor") and parse_key("-") == (None, None)
    assert key_named_in_text("a tune in F# minor", 6) and key_named_in_text("in B-flat major", 10)
    assert not key_named_in_text("cheerful and bouncy", 0)
    for p in independent:  # a key root only counts when the text names it
        if "key" in p.mentioned:
            assert key_named_in_text(p.text, p.mentioned["key"]), p.text
