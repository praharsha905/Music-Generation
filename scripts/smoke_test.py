"""End-to-end 30-song synthetic smoke test verifying data, training, generation, and IEEE export."""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_suite import evaluate_checkpoint
from src.data.dataset import build_processed_dataset
from src.data.midi_parser import NoteEvent, write_notes_to_midi
from src.evaluation.export_paper import export_latex_table, plot_forgetting_curve, plot_piano_roll
from src.inference.generate import generate_music, save_generated_song
from src.training.trainer import train_experiment
from src.utils import get_device, load_config, set_seed


def create_synthetic_pop_midis(raw_dir: Path, n_songs: int = 30) -> list[Path]:
    """Generate clean multi-track pop MIDI songs spanning major/minor keys and slow/fast tempos."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    paths: list[Path] = []
    major_scale = [0, 2, 4, 5, 7, 9, 11]
    minor_scale = [0, 2, 3, 5, 7, 8, 10]

    for i in range(n_songs):
        is_minor = (i % 2 == 1)
        scale = minor_scale if is_minor else major_scale
        root = 60 + (i % 7)
        bpm = rng.choice([70.0, 95.0, 128.0])
        vel_base = 52 if bpm < 80 else (76 if bpm < 110 else 98)
        notes: list[NoteEvent] = []

        for bar in range(8):
            chord_deg = [0, 4, 5, 3][bar % 4]
            chord_root = root - 12 + scale[chord_deg % 7]
            for beat in range(4):
                step = bar * 16 + beat * 4
                # Piano accompaniment triad
                for interval in (0, 4 if not is_minor else 3, 7):
                    notes.append(
                        NoteEvent(
                            onset_step=step,
                            duration_step=4,
                            pitch=chord_root + interval,
                            velocity=vel_base - 8,
                            track_id=2,
                        )
                    )
                # Bridge counter-note
                if beat % 2 == 0:
                    notes.append(
                        NoteEvent(
                            onset_step=step,
                            duration_step=6,
                            pitch=chord_root + 12,
                            velocity=vel_base - 4,
                            track_id=1,
                        )
                    )
                # Melody line
                mel_step = step if bpm < 100 else step + (2 if beat % 2 else 0)
                mel_pitch = root + 12 + scale[rng.randint(0, 6)]
                notes.append(
                    NoteEvent(
                        onset_step=mel_step,
                        duration_step=2 if bpm > 110 else 4,
                        pitch=mel_pitch,
                        velocity=vel_base + 6,
                        track_id=0,
                    )
                )

        out = raw_dir / f"pop_synth_{i:03d}.mid"
        write_notes_to_midi(notes, tempo_bpm=bpm, out_path=out)
        paths.append(out)
    return paths


def main() -> None:
    set_seed(42)
    smoke_root = ROOT / "outputs" / "smoke_test"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    raw_dir = smoke_root / "raw"
    proc_dir = smoke_root / "processed"

    midis = create_synthetic_pop_midis(raw_dir, n_songs=30)
    counts = build_processed_dataset(midis, proc_dir, seed=42)
    print("Dataset splits:", counts)

    ckpts: list[Path] = []
    for cfg_file in ("m1_flat_lstm.yaml", "m4_text_ma_lstm.yaml"):
        cfg = load_config(ROOT / "configs" / cfg_file)
        cfg["data"]["processed_dir"] = str(proc_dir)
        cfg["data"]["max_seq_len"] = 128
        cfg["data"]["stride"] = 64
        cfg["nlp"]["encoder_type"] = "bilstm"  # fast offline check
        cfg["model"]["d_model"] = 128
        cfg["model"]["n_layers"] = 2
        cfg["model"]["n_heads"] = 4
        cfg["nlp"]["text_dim"] = 64
        cfg["training"]["batch_size"] = 8
        cfg["training"]["epochs"] = 2
        cfg["training"]["amp"] = False

        exp_out = smoke_root / cfg["experiment_name"]
        summary = train_experiment(cfg, out_dir=exp_out, allow_offline_nlp_fallback=True)
        print(f"Trained {cfg['experiment_name']}: val_loss={summary['best_val_loss']:.4f}, params={summary['param_info']['total']}")
        ckpts.append(exp_out / "best.pt")

    results = {}
    forgetting = {}
    for ckpt_path in ckpts:
        name = ckpt_path.parent.name
        agg, forg, sample_song = evaluate_checkpoint(ckpt_path, n_samples=2)
        results[name] = agg
        forgetting[name] = forg
        if sample_song is not None:
            plot_piano_roll(sample_song, smoke_root / "figures" / f"piano_roll_{name}.pdf")
            save_generated_song(sample_song, smoke_root / f"sample_{name}.mid")

    export_latex_table(results, smoke_root / "tables" / "main_results.tex")
    plot_forgetting_curve(forgetting, smoke_root / "figures" / "forgetting_curve.pdf")
    print("Smoke test passed! Results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
