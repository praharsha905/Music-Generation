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
