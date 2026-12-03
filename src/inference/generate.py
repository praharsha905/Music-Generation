"""Grammar-constrained Top-p + Classifier-Free Guidance (CFG) music generator."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.midi_parser import ParsedSong, write_notes_to_midi
from src.data.tokenizer import CPREMITokenizer, FlatEventTokenizer
from src.inference.reranker import score_candidate_song


def _top_p_sample(logits: torch.Tensor, temperature: float = 0.9, top_p: float = 0.92) -> torch.Tensor:
    """Sample token IDs from batched logits [B, V] using temperature + nucleus filtering."""
    scaled = logits / max(1e-4, temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, choice).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _apply_cfg(
    logits_dict: dict[str, torch.Tensor],
    bsz: int,
    cfg_scale: float,
) -> dict[str, torch.Tensor]:
    if cfg_scale == 1.0:
        return {k: v[:bsz, -1, :] for k, v in logits_dict.items()}
    guided: dict[str, torch.Tensor] = {}
    for k, v in logits_dict.items():
        cond = v[:bsz, -1, :]
        uncond = v[bsz:, -1, :]
        guided[k] = uncond + cfg_scale * (cond - uncond)
    return guided


@torch.no_grad()
def generate_music(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    prompt: str,
    device: torch.device,
    max_bars: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    cfg_scale: float | None = None,
    best_of_n: int | None = None,
    max_steps: int = 480,
) -> tuple[ParsedSong, dict[str, float]]:
    """Generate a multi-track ParsedSong from natural language text."""
    model.eval()
    gen_cfg = cfg.get("generation", {})
    max_bars = int(max_bars or gen_cfg.get("max_bars", 16))
    temperature = float(temperature if temperature is not None else gen_cfg.get("temperature", 0.9))
    top_p = float(top_p if top_p is not None else gen_cfg.get("top_p", 0.92))
    cfg_scale = float(cfg_scale if cfg_scale is not None else gen_cfg.get("cfg_scale", 1.0))
    n_cand = max(1, int(best_of_n if best_of_n is not None else gen_cfg.get("best_of_n", 1)))
    representation = str(cfg["model"]["representation"])
    max_ctx = int(cfg["data"]["max_seq_len"])

    prompts = [prompt] * n_cand
    if cfg_scale != 1.0:
        all_prompts = prompts + prompts
        drop_mask = torch.cat(
            [
                torch.zeros(n_cand, dtype=torch.bool, device=device),
                torch.ones(n_cand, dtype=torch.bool, device=device),
            ]
        )
    else:
        all_prompts = prompts
        drop_mask = torch.zeros(n_cand, dtype=torch.bool, device=device)

    text_out = model.encode_text(all_prompts, device=device, drop_mask=drop_mask)
    t_start = time.perf_counter()

    if representation == "flat":
        tok = FlatEventTokenizer()
        seq = torch.full((n_cand, 1), tok.BOS, dtype=torch.long, device=device)
        finished = torch.zeros(n_cand, dtype=torch.bool, device=device)
        for step in range(max_steps):
            ctx = seq[:, -max_ctx:]
            dec_in = torch.cat([ctx, ctx], dim=0) if cfg_scale != 1.0 else ctx
            logits, _ = model.decode_music(dec_in, text_out)
            step_logits = _apply_cfg(logits, n_cand, cfg_scale)["flat"]
            step_logits[:, tok.PAD] = -1e9
            step_logits[:, tok.BOS] = -1e9
            if step < 48:
                step_logits[:, tok.EOS] = -1e9
            nxt = _top_p_sample(step_logits, temperature=temperature, top_p=top_p)
            finished = finished | (nxt == tok.EOS)
            seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=1)
            if finished.all():
                break
        candidates = [tok.decode(seq[i].cpu().numpy(), song_id=f"cand_{i}") for i in range(n_cand)]
    else:
        tok = CPREMITokenizer()
        seq = torch.zeros((n_cand, 1, 6), dtype=torch.long, device=device)
        seq[:, 0, 0] = tok.BOS
        bar_counts = torch.zeros(n_cand, dtype=torch.long, device=device)
        notes_in_bar = torch.zeros(n_cand, dtype=torch.long, device=device)
        finished = torch.zeros(n_cand, dtype=torch.bool, device=device)
        has_tempo = False
        max_notes_per_bar = 48

        for step in range(max_steps):
            ctx = seq[:, -max_ctx:]
            dec_in = torch.cat([ctx, ctx], dim=0) if cfg_scale != 1.0 else ctx
            logits, _ = model.decode_music(dec_in, text_out)
            step_logits = _apply_cfg(logits, n_cand, cfg_scale)

            et_logits = step_logits["event_type"].clone()
            et_logits[:, tok.PAD] = -1e9
            et_logits[:, tok.BOS] = -1e9
            if step == 0 and not has_tempo:
                et_logits[:, :] = -1e9
                et_logits[:, tok.TEMPO] = 0.0
                has_tempo = True
            elif step == 1:
                et_logits[:, :] = -1e9
                et_logits[:, tok.BAR] = 0.0
            else:
                et_logits[:, tok.TEMPO] = -1e9
                below_min = bar_counts < max(4, max_bars // 2)
                et_logits[below_min, tok.EOS] = -1e9
                need_bar = notes_in_bar >= max_notes_per_bar
                if need_bar.any():
                    et_logits[need_bar, :] = -1e9
                    et_logits[need_bar, tok.BAR] = 0.0

            nxt_et = _top_p_sample(et_logits, temperature=temperature, top_p=top_p)
            nxt_et = torch.where(bar_counts >= max_bars, torch.full_like(nxt_et, tok.EOS), nxt_et)
            notes_in_bar = torch.where(nxt_et == tok.BAR, torch.zeros_like(notes_in_bar), notes_in_bar + (nxt_et == tok.NOTE).long())

            # Slot 1: pos_tempo
            pt_logits = step_logits["pos_tempo"].clone()
            is_tempo = nxt_et == tok.TEMPO
            is_note = nxt_et == tok.NOTE
            pt_mask = torch.full_like(pt_logits, -1e9)
            pt_mask[is_tempo, 17:25] = 0.0
            pt_mask[is_note, 1:17] = 0.0
            pt_mask[~(is_tempo | is_note), 0] = 0.0
            nxt_pt = _top_p_sample(pt_logits + pt_mask, temperature=temperature, top_p=top_p)

            def _sample_note_slot(slot_name: str, valid_end: int) -> torch.Tensor:
                sl = step_logits[slot_name].clone()
                mask = torch.full_like(sl, -1e9)
                mask[is_note, 1:valid_end] = 0.0
                mask[~is_note, 0] = 0.0
                return _top_p_sample(sl + mask, temperature=temperature, top_p=top_p)

            nxt_trk = _sample_note_slot("track", 4)
            nxt_pit = _sample_note_slot("pitch", 89)
            nxt_dur = _sample_note_slot("duration", 33)
            nxt_vel = _sample_note_slot("velocity", 9)

            nxt_row = torch.stack([nxt_et, nxt_pt, nxt_trk, nxt_pit, nxt_dur, nxt_vel], dim=-1)
            bar_counts = bar_counts + (nxt_et == tok.BAR).long()
            finished = finished | (nxt_et == tok.EOS)
            seq = torch.cat([seq, nxt_row.unsqueeze(1)], dim=1)
            if finished.all():
                break

        candidates = [tok.decode(seq[i].cpu().numpy(), song_id=f"cand_{i}") for i in range(n_cand)]

    elapsed = time.perf_counter() - t_start
    scores = [score_candidate_song(c, prompt) for c in candidates]
    best_idx = int(np.argmax(scores))
    best_song = candidates[best_idx]
    stats = {
        "latency_sec": round(elapsed, 4),
        "tokens_generated": int(seq.shape[1]),
        "tokens_per_sec": round((seq.shape[1] * n_cand) / max(1e-6, elapsed), 2),
        "best_candidate_score": round(float(scores[best_idx]), 4),
    }
    return best_song, stats


def render_midi_to_wav(
    midi_path: str | Path,
    wav_path: str | Path,
    soundfont_path: str | Path | None = None,
) -> Path | None:
    """Render a MIDI file to WAV via FluidSynth when available."""
    fs_bin = shutil.which("fluidsynth")
    if fs_bin is None:
        return None

    sf_candidates = [
        Path(soundfont_path) if soundfont_path else None,
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/default.sf2"),
    ]
    sf = next((p for p in sf_candidates if p is not None and p.exists()), None)
    if sf is None:
        return None

    out = Path(wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [fs_bin, "-ni", str(sf), str(midi_path), "-F", str(out), "-r", "44100"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out


def save_generated_song(
    song: ParsedSong,
    midi_out: str | Path,
    wav_out: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Write MIDI and optionally render WAV audio."""
    midi_path = write_notes_to_midi(song.notes, tempo_bpm=song.tempo_bpm, out_path=midi_out)
    wav_path = render_midi_to_wav(midi_path, wav_out) if wav_out else None
    return midi_path, wav_path
