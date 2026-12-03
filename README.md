# Text-MA-LSTM: Natural Language to Multi-Track Pop Music Generation

An end-to-end **Text-to-Symbolic-Music** research codebase and IEEE conference paper pipeline combining **grounded NLP prompt encoding** with a **Metric- & Track-Aware Attention-LSTM (`Text-MA-LSTM`)** using **Compound REMI+ (`CP-REMI+`)** tokenization, **FiLM + Cross-Attention conditioning**, **Classifier-Free Guidance (CFG)**, and **Best-of-$N$ reranking**.

## Project Structure

- `configs/` — YAML experiment definitions for all 5 models (`M1`–`M5`) and ablations
- `src/data/` — POP909/EMOPIA downloaders, pure-Python `mido` parser, Flat-Event & `CP-REMI+` tokenizers, leak-free song splits, and paraphrase-safe prompt generation
- `src/models/` — NLP encoders (`Bi-LSTM`, `DistilBERT/MiniLM` + multi-task attribute head) and music decoders (`M1`–`M5`)
- `src/training/` — Mixed-precision `fp16` trainer with CFG dropout, InfoNCE contrastive alignment, scheduled sampling, and early stopping
- `src/inference/` — Grammar-constrained Top-$p$ + CFG generator, Best-of-$N$ musicality reranker, and FluidSynth `.wav` renderer
- `src/evaluation/` — Objective musical metrics, prompt adherence & forgetting curves, 95% bootstrap CIs, and automated IEEE `.pdf`/`.tex` artifact generators
- `scripts/` — CLI entrypoints (`prepare_data.py`, `train_experiment.py`, `evaluate_suite.py`, `smoke_test.py`)
- `app/` — User-facing `text -> .mid / .wav` generation CLI
- `notebooks/` — Google Colab / Kaggle GPU master notebook
- `paper/` — IEEEtran two-column conference paper (`main.tex`, `references.bib`)

## Quick Start

1. **Create virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Run end-to-end smoke test (no external dataset download needed):**
   ```bash
   python scripts/smoke_test.py
   ```
3. **Prepare POP909 / EMOPIA dataset (on Colab/Kaggle or local):**
   ```bash
   python scripts/prepare_data.py --download --data-dir data/raw --out-dir data/processed
   ```
4. **Train proposed model (`M4`):**
   ```bash
   python scripts/train_experiment.py --config configs/m4_text_ma_lstm.yaml
   ```
5. **Generate music from natural language:**
   ```bash
   python app/generate_cli.py --checkpoint outputs/m4/best.pt --prompt "A slow melancholic pop ballad in A minor with gentle piano chords" --out outputs/sample.mid
   ```
