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
