# Text-MA-LSTM (v2)

Natural-language prompt → multi-track symbolic music (MIDI), using an LSTM-based decoder
with persistent text conditioning. Trained on POP909 (melody / bridge / piano tracks).

> **v2 is a from-scratch rebuild** on branch `v2`. The original v1 code stays on `main`.
> Workflow: **build → tune for the best real results → write the IEEE paper.**

## Methodology (v2)

**Data (POP909, Phase 1)**
- Whole-song 80/10/10 split *before* windowing (no leakage); full songs kept (no 64-bar cut).
- Bars aligned to POP909's annotated downbeats; key/mode from POP909's human key annotations.
- Attributes (tempo, key/mode, density, dynamics, register, mood) labelled **per 8-bar segment**,
  so every training window gets labels that describe *that* window.
- Reproducible train-only augmentation (pitch transposition −5…+6) with per-worker RNG streams.

**Representation** — CP-REMI+ compound tokens `(event, position/tempo, track, pitch, duration, velocity)`;
flat event tokens for the M1 baseline.

**Text** — templated prompts with disjoint train/test wording, plus a separate free-form
(human-style) test prompt set.

**Models** (identical splits, comparable parameter counts)

| ID | Representation | Decoder | Conditioning | Purpose |
|----|----------------|---------|--------------|---------|
| M1 | MIDI-like events (no bar/position tokens) | LSTM | initial state | classic baseline |
| M2 | CP-REMI+ | LSTM | concat | representation gain (vs M1) |
| M3 | CP-REMI+ | GRU | concat | LSTM vs GRU |
| M4 | CP-REMI+ | **MA-LSTM** | FiLM + cross-attention + CFG | proposed Text-MA-LSTM |
| M4-A | CP-REMI+ | MA-LSTM | attribute embeddings (no text encoder) | does language matter? |
| M5 | CP-REMI+ | Transformer | FiLM + cross-attention + CFG | matched Transformer benchmark |

Plus one-at-a-time ablations of M4 (no FiLM, no cross-attn, no CFG, no aux losses, frozen encoder).

**Fair inference** — the same decoding settings (temperature, top-p, grammar masks, CFG where
supported, Best-of-N) for every model; results reported with and without the reranker.

**Evaluation** — NLL per note (comparable across representations), musical metrics, prompt adherence,
forgetting curve over bars, memorization/overlap vs training set, 3 seeds with bootstrap CIs,
listening test.

**Phase 2** — pretrain on a filtered Lakh MIDI subset, fine-tune on POP909.

## Build roadmap

- [x] 0. Repository skeleton, config system, utilities
- [x] 1. POP909 download + annotation-aware MIDI parsing
- [x] 2. Segment-level attribute extraction
- [x] 3. Tokenizers (CP-REMI+, REMI-flat, MIDI-like)
- [x] 4. Text prompts (templated + free-form test set)
- [x] 5. Dataset building, windowing, augmentation
- [x] 6. Text encoders + attribute-only encoder
- [x] 7. Music decoders M1–M5
- [x] 8. Losses + resumable trainer
- [x] 9. Unified inference (CFG, masks, Best-of-N)
- [x] 10. Evaluation, statistics, paper exports
- [x] 11. Colab notebook (`notebooks/colab_pipeline.ipynb`)
- [ ] Phase 2: Lakh pretraining

## Quick start

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --download   # POP909 -> data/processed/pop909 (~2 min, resumable)
pytest                                   # or: python tests/run_without_pytest.py
```

Config overrides use dotted keys, e.g. `seed=43 train.lr=3e-4`.
In YAML, write floats with a dot (`1.0e-3`, not `1e-3`) so they parse as numbers.

## Running on Google Colab (T4)

1. Push this branch: `git push -u origin v2`
2. Open `notebooks/colab_pipeline.ipynb` in Colab (File → Open notebook → GitHub → this repo, branch `v2`),
   choose `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
3. After any disconnect, `Run all` again: data is cached on Drive, finished runs are skipped and
   unfinished runs resume from `last.pt`.

Order inside the notebook: data → tests → T4 timing check → M1–M5 + M4-A × 3 seeds → CFG tuning on the
**validation** split → ablations → final **test** evaluation → LaTeX tables / PDF figures → audio demos.
