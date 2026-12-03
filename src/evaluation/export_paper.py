"""Export 300-DPI IEEE vector PDF figures and LaTeX result tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.data.midi_parser import ParsedSong


def export_latex_table(
    results: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Write a publication-ready booktabs LaTeX table from aggregated evaluation results."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("prompt_adherence", "Adherence $\\uparrow$", True),
        ("scale_consistency", "Scale Cons. $\\uparrow$", True),
        ("harmonic_consonance", "Harmonic Cons. $\\uparrow$", True),
        ("self_similarity_4bar", "4-Bar Sim. $\\uparrow$", True),
        ("groove_similarity", "Groove Sim. $\\uparrow$", True),
        ("pitch_kl", "Pitch KL $\\downarrow$", False),
    ]

    best_vals: dict[str, float] = {}
    for key, _, higher_better in metrics:
        vals = [m[key]["mean"] for m in results.values() if key in m]
        if vals:
            best_vals[key] = max(vals) if higher_better else min(vals)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Objective Musical Quality and Text-to-Music Adherence Across Models (Mean $\pm$ 95\% Bootstrap CI).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & Params & " + " & ".join(lbl for _, lbl, _ in metrics) + r" \\",
        r"\midrule",
    ]

    for model_name, m in results.items():
        params_m = m.get("params_millions", 0.0)
        cells = [f"{model_name.replace('_', r'\_')}", f"{params_m:.2f}M"]
        for key, _, _ in metrics:
            entry = m.get(key, {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0})
            mean_v = entry["mean"]
            half_ci = 0.5 * (entry["ci_high"] - entry["ci_low"])
            cell_str = f"{mean_v:.3f} $\\pm$ {half_ci:.3f}"
            if key in best_vals and abs(mean_v - best_vals[key]) < 1e-6:
                cell_str = r"\textbf{" + cell_str + "}"
            cells.append(cell_str)
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def plot_forgetting_curve(
    forgetting_by_model: dict[str, dict[str, float]],
    out_path: str | Path,
) -> Path:
    """Plot prompt adherence across Bars 1-4, 5-8, and 9-16 (IEEE single-column size)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(3.5, 2.5))
    x_labels = ["Bars 1-4", "Bars 5-8", "Bars 9-16"]
    keys = ["bars_1_4", "bars_5_8", "bars_9_16"]
    x = np.arange(len(keys))

    for model_name, vals in forgetting_by_model.items():
        y = [vals.get(k, 0.0) for k in keys]
        plt.plot(x, y, marker="o", linewidth=1.8, label=model_name)

    plt.xticks(x, x_labels, fontsize=8)
    plt.yticks(fontsize=8)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Prompt Adherence", fontsize=9)
    plt.title("Long-Horizon Prompt Adherence Curve", fontsize=9.5)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    return out


def plot_piano_roll(song: ParsedSong, out_path: str | Path, title: str = "Generated Multi-Track Piano Roll") -> Path:
    """Save an IEEE-formatted multi-track piano-roll visualization."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7.0, 2.6))
    colors = {0: "#d62728", 1: "#2ca02c", 2: "#1f77b4"}
    labels = {0: "Melody", 1: "Bridge", 2: "Piano"}
    plotted = set()

    for n in song.notes:
        lbl = labels[n.track_id] if n.track_id not in plotted else None
        plotted.add(n.track_id)
        plt.barh(
            y=n.pitch,
            width=max(0.8, n.duration_step),
            left=n.onset_step,
            height=0.8,
            color=colors.get(n.track_id, "#555555"),
            alpha=0.85,
            label=lbl,
        )

    for step in range(0, max(16, song.total_bars * 16 + 1), 16):
        plt.axvline(step, color="gray", linestyle=":", linewidth=0.6, alpha=0.6)

    plt.xlabel("16th-Note Time Step", fontsize=9)
    plt.ylabel("MIDI Pitch", fontsize=9)
    plt.title(title, fontsize=9.5)
    if plotted:
        plt.legend(fontsize=7.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    return out
