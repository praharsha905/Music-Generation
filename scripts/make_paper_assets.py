"""Aggregate evaluation runs into IEEE-ready tables and figures.

Usage:  python scripts/make_paper_assets.py [--eval-root outputs/eval] [--paper-dir paper] [--pick rerank]
Outputs: paper/tables/main_results.tex + .csv, paper/tables/significance.tex,
         paper/figures/forgetting_curve.pdf, paper/figures/piano_roll_<model>.pdf,
         outputs/eval/aggregate.json
Seeds of the same config are pooled; CIs are 95% bootstrap over pooled samples; the spread across
seeds is reported too. Significance: Mann-Whitney U (per-sample adherence) vs the proposed model,
Holm-corrected.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.stats import bootstrap_ci, holm, mann_whitney_u  # noqa: E402
from src.utils import save_json  # noqa: E402

DISPLAY = {
    "m1_midilike_lstm": "M1 MIDI-like LSTM",
    "m2_cp_lstm": "M2 CP-REMI+ LSTM",
    "m3_cp_gru": "M3 CP-REMI+ GRU",
    "m4_text_ma_lstm": "M4 Text-MA-LSTM (ours)",
    "m4a_attr_ma_lstm": "M4-A attributes only",
    "m5_transformer": "M5 Transformer",
}
ORDER = list(DISPLAY)
PROPOSED = "m4_text_ma_lstm"
ABLATIONS = {  # run names used by the Colab notebook's ablation cell (name=... override)
    "m4_ablate_no_film": "w/o FiLM",
    "m4_ablate_no_cross_attn": "w/o cross-attention",
    "m4_ablate_no_self_attn": "w/o self-attention",
    "m4_ablate_no_cfg": "w/o classifier-free guidance training",
    "m4_ablate_no_aux": "w/o attribute + contrastive losses",
    "m4_ablate_frozen_text": "frozen DistilBERT",
    "m4_ablate_bilstm_text": "Bi-LSTM text encoder (no pretraining)",
    "m2_remi_flat": "M2 with REMI-flat tokens",
}


def load_runs(eval_root: Path):
    summaries, samples = defaultdict(list), defaultdict(list)
    for d in sorted(p for p in eval_root.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        summaries[s["model"]].append(s)
        with (d / "samples.jsonl").open(encoding="utf-8") as f:
            samples[s["model"]] += [json.loads(line) for line in f]
    return summaries, samples


def _vals(rows, key, subset):
    sel = {"templated": lambda r: r["set"] == "templated",
           "freeform_all": lambda r: r["set"] == "freeform",
           "freeform_independent": lambda r: r["set"] == "freeform" and r["source"] not in ("author", "template")}[subset]
    return [r[key] for r in rows if sel(r) and key in r and r[key] is not None and not (isinstance(r[key], float) and math.isnan(r[key]))]


def fmt(m, lo=None, hi=None, digits=3, pct=False):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "--"
    k = 100 if pct else 1
    s = f"{m * k:.{1 if pct else digits}f}"
    return s if lo is None else s + f" {{\\scriptsize[{lo * k:.{1 if pct else digits}f}, {hi * k:.{1 if pct else digits}f}]}}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default=str(ROOT / "outputs" / "eval"))
    ap.add_argument("--paper-dir", default=str(ROOT / "paper"))
    ap.add_argument("--pick", default="rerank", choices=["rerank", "first"])
    ap.add_argument("--include-other", action="store_true",
                    help="also include runs whose config is not one of M1-M5/M4-A (e.g. smoke tests)")
    args = ap.parse_args()
    eval_root, paper = Path(args.eval_root), Path(args.paper_dir)
    (paper / "tables").mkdir(parents=True, exist_ok=True)
    (paper / "figures").mkdir(parents=True, exist_ok=True)

    summaries, samples = load_runs(eval_root)
    models = [m for m in ORDER if m in summaries]
    ablation_models = [m for m in ABLATIONS if m in summaries]
    if args.include_other:
        models += [m for m in summaries if m not in ORDER and m not in ABLATIONS]
    for m in ablation_models:
        DISPLAY.setdefault(m, ABLATIONS[m])
    if not models:
        raise SystemExit(f"no evaluated runs under {eval_root}")
    all_models = models + ablation_models
    rows_by_model = {m: [r for r in samples[m] if r["pick"] == args.pick] for m in all_models}

    agg: dict = {}
    columns = [("bits", "Bits/note $\\downarrow$"), ("adh_tpl", "Adh. templ. $\\uparrow$"),
               ("adh_ff", "Adh. free-form $\\uparrow$"), ("adh_ind", "Adh. indep. $\\uparrow$"),
               ("scale", "Scale cons."), ("groove", "Groove"), ("oa", "OA $\\uparrow$"), ("copy", "Copied \\%")]
    table_rows, ablation_rows = [], []
    for m in all_models:
        rows, sums = rows_by_model[m], summaries[m]
        bits = [s["test_bits_per_note"] for s in sums if "test_bits_per_note" in s]
        oa = [np.nanmean(list(s[args.pick]["overlapped_area"].values())) for s in sums if s[args.pick].get("overlapped_area")]
        stats = {
            "seeds": len(sums),
            "bits": (float(np.mean(bits)), float(np.std(bits))) if bits else (float("nan"), 0.0),
            "adh_tpl": bootstrap_ci(_vals(rows, "adherence", "templated")),
            "adh_ff": bootstrap_ci(_vals(rows, "adherence", "freeform_all")),
            "adh_ind": bootstrap_ci(_vals(rows, "adherence", "freeform_independent")),
            "scale": bootstrap_ci(_vals(rows, "scale_consistency", "templated")),
            "groove": bootstrap_ci(_vals(rows, "groove_consistency", "templated")),
            "oa": (float(np.mean(oa)), float(np.std(oa))) if oa else (float("nan"), 0.0),
            "copy": bootstrap_ci(_vals(rows, "copied_transposed", "templated")),
            "forgetting": {b: bootstrap_ci(_vals(rows, b, "templated"))[0]
                           for b in ("bars_1_4", "bars_5_8", "bars_9_12", "bars_13_16")},
        }
        agg[m] = stats
        cells = [f"{stats['bits'][0]:.3f}" + (f" $\\pm$ {stats['bits'][1]:.3f}" if stats["seeds"] > 1 else "")
                 if not math.isnan(stats["bits"][0]) else "--"]
        for key in ("adh_tpl", "adh_ff", "adh_ind", "scale", "groove"):
            cells.append(fmt(*stats[key]))
        cells.append(fmt(stats["oa"][0]))
        cells.append(fmt(*stats["copy"], pct=True))
        (ablation_rows if m in ablation_models else table_rows).append((DISPLAY.get(m, m), stats["seeds"], cells))

    # ---- significance: proposed vs every other model on per-sample adherence (templated + free-form)
    sig = {}
    if PROPOSED in rows_by_model:
        for subset in ("templated", "freeform_all"):
            ref = _vals(rows_by_model[PROPOSED], "adherence", subset)
            raw = {m: mann_whitney_u(ref, _vals(rows_by_model[m], "adherence", subset))[1] for m in models if m != PROPOSED}
            adj = holm(raw)
            sig[subset] = {m: {"p": raw[m], "p_holm": adj[m]} for m in raw}

    # ---- LaTeX main table
    header = " & ".join(["Model", "Seeds"] + [c[1] for c in columns]) + r" \\"
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{Results on POP909 (" + args.pick +
             r" pick). Mean with 95\% bootstrap CI over pooled samples; bits/note: mean $\pm$ s.d. over seeds. "
             r"OA: mean overlapped area of 8 musical features vs.\ real test segments; Copied: 2-bar "
             r"transposition-invariant overlap with training songs.}", r"\label{tab:main}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l c " + "c" * len(columns) + "}", r"\toprule", header, r"\midrule"]
    for name, seeds, cells in table_rows:
        lines.append(" & ".join([name, str(seeds)] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (paper / "tables" / "main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (paper / "tables" / "main_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "seeds"] + [c[0] for c in columns])
        for (name, seeds, cells) in table_rows:
            w.writerow([name, seeds] + [c.replace("{\\scriptsize", "").replace("}", "").replace("$\\pm$", "+-") for c in cells])

    if ablation_rows:
        ref_row = next((r for r in table_rows if r[0] == DISPLAY[PROPOSED]), None)
        al = [r"\begin{table*}[t]", r"\centering", r"\caption{Ablations of " + DISPLAY[PROPOSED] +
              r" (one change at a time; same metrics as Table~\ref{tab:main}).}", r"\label{tab:ablation}",
              r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l c " + "c" * len(columns) + "}", r"\toprule",
              header, r"\midrule"]
        for name, seeds, cells in ([ref_row] if ref_row else []) + ablation_rows:
            al.append(" & ".join([name, str(seeds)] + cells) + r" \\")
        al += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
        (paper / "tables" / "ablations.tex").write_text("\n".join(al) + "\n", encoding="utf-8")

    if sig:
        sl = [r"\begin{table}[t]", r"\centering", r"\caption{Adherence of " + DISPLAY[PROPOSED] +
              r" vs.\ each model: Mann--Whitney $U$ p-values (Holm-corrected).}", r"\label{tab:sig}",
              r"\begin{tabular}{l c c}", r"\toprule", r"Compared with & Templated & Free-form \\", r"\midrule"]
        for m in sig["templated"]:
            sl.append(f"{DISPLAY.get(m, m)} & {sig['templated'][m]['p_holm']:.2g} & "
                      f"{sig.get('freeform_all', {}).get(m, {}).get('p_holm', float('nan')):.2g} \\\\")
        sl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (paper / "tables" / "significance.tex").write_text("\n".join(sl) + "\n", encoding="utf-8")

    # ---- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    labels = ["1-4", "5-8", "9-12", "13-16"]
    for m in models:
        ys = [agg[m]["forgetting"][b] for b in ("bars_1_4", "bars_5_8", "bars_9_12", "bars_13_16")]
        ax.plot(labels, ys, marker="o", markersize=3, linewidth=1.2, label=DISPLAY.get(m, m))
    ax.set_xlabel("Bars")
    ax.set_ylabel("Prompt adherence")
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(paper / "figures" / "forgetting_curve.pdf", dpi=300)
    plt.close(fig)

    from src.data.midi_io import parse_midi

    for m in models:
        run_dirs = sorted(eval_root.glob(f"{m}_seed*"))
        mids = sorted((run_dirs[0] / "midi").glob(f"*_{args.pick}.mid")) if run_dirs else []
        if not mids:
            continue
        song = parse_midi(mids[0])
        fig, ax = plt.subplots(figsize=(3.4, 1.8))
        colors = ["#c0392b", "#2471a3", "#7f8c8d"]
        for n in song.notes:
            ax.add_patch(plt.Rectangle((n.onset / 16, n.pitch - 0.4), n.duration / 16, 0.8, color=colors[n.track], linewidth=0))
        if song.notes:
            ax.set_xlim(0, song.n_bars)
            ax.set_ylim(min(n.pitch for n in song.notes) - 2, max(n.pitch for n in song.notes) + 2)
        ax.set_xlabel("Bar")
        ax.set_ylabel("Pitch")
        ax.set_title(DISPLAY.get(m, m), fontsize=7)
        fig.tight_layout()
        fig.savefig(paper / "figures" / f"piano_roll_{m}.pdf", dpi=300)
        plt.close(fig)

    save_json({"pick": args.pick, "models": agg, "significance": sig}, eval_root / "aggregate.json")
    print(f"wrote tables to {paper / 'tables'} and figures to {paper / 'figures'}")
    for name, seeds, cells in table_rows:
        print(f"  {name:28s} seeds={seeds} bits/note={cells[0]} adherence(templated)={cells[1].split(' ')[0]}")


if __name__ == "__main__":
    main()
