# Data notes (for the paper's dataset section)

## POP909 annotation formats (verified against the repo, commit d83e6ed)
- `beat_midi.txt`: `time_sec  flag_2beat  flag_downbeat` (MIDI time base). Downbeat flag = 1.0 every
  4 beats for 4/4 songs (every 6 for the triple-meter ones).
- `chord_midi.txt`: `start_sec  end_sec  label` (MIDI time base), e.g. `B:maj`, `N` = no chord.
- `key_audio.txt`: `start_sec  end_sec  key` in the **audio** time base (not aligned to MIDI;
  beat counts differ between `beat_audio` and `beat_midi`). We use which keys occur and their
  durations; 152 songs have more than one key.
- `index.xlsx`: `num_beats_per_measure`, `num_quavers_per_beat`. 857 songs are (2, 2) = straight
  4/4; 52 are other meters (triple or compound) and are excluded.
- MIDI files: 480 ticks/beat, tracks MELODY / BRIDGE / PIANO, often many tempo events;
  time-signature meta events are unreliable (2/4, 1/4) and are ignored.

## Parsing results, full dataset (scripts/inspect_pop909.py)
| Statistic | Value |
|---|---|
| Songs kept (4/4) / found | 857 / 909, 0 parse failures |
| Bars per song | mean 82.9, median 78, range 13–197 |
| Songs longer than 64 bars | 699 (82%) — v1's 64-bar cut discarded most choruses/endings |
| Notes per song | mean 1691 (melody 20%, bridge 16%, piano 64%) |
| Tempo | median 74 BPM, range 42–197 |
| Songs with a pickup (anacrusis) | 278 |
| Mean onset quantization error | **0.0048 beats** (annotated beat grid) vs 0.0637 beats (tick grid from tick 0) |
| First-note bar position differs between annotated and naive tick grid | **817 / 857 songs** |

Takeaway: bar lines must come from the annotated downbeats. A naive tick grid misplaces the
bar position in 95% of songs, which corrupts every bar/position token.

## Attributes (Step 2, scripts/attribute_stats.py → docs/attribute_stats.json)
Labels are computed for the exact bar range of each example (8-bar segments for statistics),
using `src/data/attributes.py` — the same code later measures generated music.

| Attribute | Measure | Classes (tertile boundaries, full dataset) |
|---|---|---|
| Tempo | song BPM from annotated beats | slow < 68 ≤ medium < 84.9 ≤ fast |
| Key / mode | best of the song's annotated keys (K-S correlation picks per segment) | 12 roots × major/minor |
| Density | note onsets per bar, all tracks | sparse < 12.5 ≤ moderate < 16.5 ≤ dense |
| Dynamics | mean velocity | soft < 80 ≤ moderate < 89.4 ≤ loud |
| Register | mean melody pitch (MIDI) | low < 67.8 ≤ mid < 73.4 ≤ high |
| Mood (derived, prompt wording only) | mode × arousal(tempo, density, dynamics) | happy / calm / sad / tense |

- 8,939 non-empty 8-bar segments from 857 songs. Density/dynamics/register are balanced by
  construction (~33% each); tempo per segment is 24/34/42% (slow/medium/fast) because tertiles
  are fit per song and faster songs contain more bars; mode 56% major.
- **Segment label ≠ whole-song label** in 35% (density), 28% (register), 20% (dynamics),
  21% (mood) of segments → v1's song-level labels mislabelled a large share of training windows.
- Unconstrained Krumhansl–Schmuckler matches the annotated main key in 82% of songs, so annotated
  keys are used as candidates for training labels. For evaluating generated music (no annotation)
  the unconstrained estimate is used; its ~82% accuracy is an upper bound worth reporting.
- Thresholds are refit on the **training split only** when the dataset is built (Step 5);
  the defaults above are for reference.
- Mood is not an independent target (it is a function of the other labels); it is reported as such.

## Tokenization (Step 3, src/data/tokenizers.py)
Three serializations of the same quantized notes (shared bins: tempo 40–200 BPM in 5-BPM steps,
24 duration bins = 1–16 sixteenths exactly then 20…64, 16 velocity bins of width 8).

| Tokenizer | Used by | Vocabulary | Tokens per bar (120 songs) | Relative length |
|---|---|---|---|---|
| CP-REMI+ (6-slot compound) | M2–M5 | (6, 34, 4, 89, 25, 17) per slot | 22.1 | 1.0× |
| MIDI-like (on/off/shift/velocity) | M1 | 596 | 71.3 | 3.2× |
| REMI flat (same events as CP, one slot per token) | ablation | 184 | 94.7 | 4.3× |

- Round trip notes → tokens → notes is exact for all three on 120 real songs (0 mismatches).
- Information lost by the shared bins: 0.5% of note durations change (mean 1.5 sixteenths; mostly
  trimming of overlapping same-pitch notes and notes > 1 bar), mean |velocity error| 2.0.
- CP-REMI+ rows: `[family, metric, track, pitch, duration, velocity]`; families PAD, BOS, EOS, TEMPO,
  BAR, NOTE. `metric` = position (NOTE) or tempo bin (TEMPO). Empty bars still emit a BAR row.
- The model generates the TEMPO token itself, so tempo adherence of generated music is measurable
  (not copied from the prompt).
- A 512-token window covers ~23 bars in CP-REMI+ but only ~7 bars in MIDI-like: the context
  advantage of compound tokens is part of the representation effect M1 vs M2 measures.

## Text prompts (Step 4, src/data/prompts.py)
- Prompts are generated from each example's attributes. Each prompt **mentions a random subset**
  of attributes (each adjective p=0.7; key+mode 50%, mode only 30%, neither 20%; melody register
  p=0.42), always at least one. `Prompt.mentioned` stores exactly what was asked for.
- Training heads and adherence metrics use only mentioned attributes (unmentioned = -1, ignored),
  so evaluation needs **no text parser** (v1 re-parsed prompts with the same synonym lists).
- Train and test use **disjoint synonyms** (checked at word level — no shared word, including
  hyphenated parts) and **disjoint sentence frames**.
- **Free-form test set** (`assets/prompts_freeform_test.json`, 100 prompts), two parts:
  - **author** (60): written by the authors, gold labels only for attributes each prompt clearly
    implies (mood 42, tempo 31, mode 26, key 23, dynamics 20, density 13, register 8).
  - **independent** (40): written by two volunteers (`friend_1`, `friend_2`, 20 each) who were given
    no example wording beyond two short examples, wrote alone, and labelled their own intent.
    Raw answers are kept verbatim in `assets/freeform_raw/`; `scripts/import_freeform.py` converts them.
  - One objective rule for all writers: a **key root counts only if the text names it**
    (13 of friend_1's key roots were dropped, e.g. "cheerful and bouncy" labelled C major);
    major/minor is kept as labelled. Writers' full answers are stored under `intended`.
  - Report adherence separately for author vs independent prompts; the independent subset is the
    stronger evidence. Many prompts use everyday words that also occur in training synonyms
    ("slow", "sad"), which is realistic and should be stated.

## Processed dataset (Step 5, scripts/prepare_data.py → data/processed/pop909, 17 MB)
- Whole-song split with seed 42 over the 857 4/4 songs: **686 train / 86 val / 85 test**
  (`split.json`). Split happens before parsing-derived decisions; 0 songs failed.
- Attribute thresholds refit on the **training songs only** (`thresholds.json`):
  tempo 68 / 85 BPM, onsets per bar 12.5 / 16.38, velocity 80.17 / 89.64, melody pitch 67.9 / 73.23.

| Split | Songs | Bars | Notes | CP-REMI+ tokens | MIDI-like | REMI-flat |
|---|---|---|---|---|---|---|
| train | 686 | 56,908 | 1,161,829 | 1.22 M | 3.90 M | 5.25 M |
| val | 86 | 6,866 | 140,111 | 0.15 M | 0.47 M | 0.63 M |
| test | 85 | 7,261 | 147,254 | 0.15 M | 0.49 M | 0.66 M |

- Windows are whole bars that fit 512 tokens (BOS + TEMPO prefix on every window). Train windows
  start every 8 bars (or sooner when windows are short, so no bar is ever skipped); val/test
  windows do not overlap. Every bar of every song is covered (tested).

| Tokenizer | Train windows | Val | Test | Bars per window (median) |
|---|---|---|---|---|
| CP-REMI+ | 6,149 | 341 | 354 | 22 |
| MIDI-like | 8,939 | 1,032 | 1,090 | 6 |
| REMI-flat | 11,858 | 1,429 | 1,495 | 4–5 |

- Each example: labels computed for exactly its bars; train prompts and transpositions are random
  but reproducible per (seed, epoch, index), independent of DataLoader workers (fixes v1's
  `hash()` and duplicated-worker-RNG bugs); val/test use one fixed prompt per window in test wording.
- Building is resumable (per-song cache), which matters on Colab.

## Model sizes (Step 7, scripts/count_params.py, verified on Windows)
| Model | Core params (embedding + decoder + head, matched) | Trainable | Text encoder | Total |
|---|---|---|---|---|
| M1 MIDI-like LSTM (d=480) | 7.50 M | 7.87 M | 66.73 M (frozen DistilBERT) | 74.23 M |
| M2 CP-REMI+ LSTM (d=512) | 7.28 M | 7.67 M | 66.76 M (frozen) | 74.04 M |
| M3 CP-REMI+ GRU (d=576) | 7.19 M | 7.64 M | 66.81 M (frozen) | 74.00 M |
| M4 Text-MA-LSTM (d=384) | 7.09 M | 22.66 M | 66.66 M (last 2 layers tuned) | 74.85 M |
| M4-A attributes only | 7.09 M | 7.51 M | 0.02 M | 7.51 M |
| M5 Transformer (d=256, 6 layers) | 7.53 M | 22.57 M | 66.56 M (last 2 layers tuned) | 74.76 M |

Core sizes are within 3.5% of each other. M4/M5 have ~15 M more *trainable* parameters because the
last two DistilBERT layers are fine-tuned; the frozen-encoder ablation of M4 controls for this.
