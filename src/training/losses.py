"""Compound REMI+ masked losses, multi-task attribute loss, and InfoNCE contrastive loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.data.tokenizer import CPREMITokenizer


def compute_music_loss(
    logits: dict[str, torch.Tensor],
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    representation: str,
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked next-token loss and token accuracies."""
    if representation == "flat":
        flat_logits = logits["flat"]
        vocab_size = flat_logits.shape[-1]
        valid = attention_mask.view(-1)
        tgt_flat = targets.view(-1)[valid]
        pred_flat = flat_logits.view(-1, vocab_size)[valid]
        loss = F.cross_entropy(pred_flat, tgt_flat, label_smoothing=label_smoothing)
        acc = float((pred_flat.argmax(dim=-1) == tgt_flat).float().mean().item())
        return loss, {"music_loss": float(loss.item()), "token_acc": acc}

    # CP-REMI+: targets has shape [B, T, 6]
    etype_tgt = targets[:, :, 0]
    valid_mask = attention_mask & (etype_tgt != CPREMITokenizer.PAD)

    def _masked_ce(slot_logits: torch.Tensor, slot_tgt: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        if not mask.any():
            return slot_logits.sum() * 0.0, 0.0
        sel_logits = slot_logits[mask]
        sel_tgt = slot_tgt[mask]
        ce = F.cross_entropy(sel_logits, sel_tgt, label_smoothing=label_smoothing)
        acc = float((sel_logits.argmax(dim=-1) == sel_tgt).float().mean().item())
        return ce, acc

    l_etype, acc_etype = _masked_ce(logits["event_type"], etype_tgt, valid_mask)
    pos_mask = valid_mask & ((etype_tgt == CPREMITokenizer.NOTE) | (etype_tgt == CPREMITokenizer.TEMPO))
    l_pos, acc_pos = _masked_ce(logits["pos_tempo"], targets[:, :, 1], pos_mask)

    note_mask = valid_mask & (etype_tgt == CPREMITokenizer.NOTE)
    l_trk, _ = _masked_ce(logits["track"], targets[:, :, 2], note_mask)
    l_pit, acc_pit = _masked_ce(logits["pitch"], targets[:, :, 3], note_mask)
    l_dur, acc_dur = _masked_ce(logits["duration"], targets[:, :, 4], note_mask)
    l_vel, _ = _masked_ce(logits["velocity"], targets[:, :, 5], note_mask)

    total_loss = (l_etype + l_pos + 0.7 * l_trk + 1.2 * l_pit + 0.9 * l_dur + 0.6 * l_vel) / 5.4
    metrics = {
        "music_loss": float(total_loss.item()),
        "etype_acc": acc_etype,
        "pos_acc": acc_pos,
        "pitch_acc": acc_pit,
        "dur_acc": acc_dur,
        "token_acc": float((acc_etype + acc_pit + acc_dur) / 3.0),
    }
    return total_loss, metrics


def compute_multitask_attr_loss(
    attr_logits: dict[str, torch.Tensor],
    attr_targets: dict[str, torch.Tensor],
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary cross-entropy loss on non-dropped prompts for musical grounding."""
    if not attr_logits or not active_mask.any():
        device = active_mask.device
        return torch.tensor(0.0, device=device)

    losses = []
    for name, logits in attr_logits.items():
        tgt = attr_targets[name].to(logits.device)[active_mask]
        losses.append(F.cross_entropy(logits[active_mask], tgt))
    return torch.stack(losses).mean()


def compute_contrastive_loss(
    text_proj: torch.Tensor,
    music_proj: torch.Tensor,
    active_mask: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE loss aligning NLP prompt space with symbolic MIDI space."""
    if active_mask.sum() < 2:
        return torch.tensor(0.0, device=text_proj.device)

    t = text_proj[active_mask]
    m = music_proj[active_mask]
    sim = (t @ m.T) / temperature
    labels = torch.arange(sim.shape[0], device=sim.device)
    loss_tm = F.cross_entropy(sim, labels)
    loss_mt = F.cross_entropy(sim.T, labels)
    return 0.5 * (loss_tm + loss_mt)
