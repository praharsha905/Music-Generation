"""Training losses and the representation-independent NLL-per-note metric.

* ``music_loss``      next-token cross-entropy. For CP-REMI+ only the slots a token's family uses
                      are scored (a BAR row has no pitch), summed over slots and averaged over tokens.
                      Also returns the *unsmoothed* NLL and note count for NLL-per-note.
* ``attribute_loss``  CE on mentioned attributes only (-1 = not mentioned, ignored).
* ``contrastive_loss`` symmetric InfoNCE between text and music embeddings; other examples with
                      identical attributes are removed from the negatives (no false negatives).

NLL per note = total sequence NLL / number of notes it encodes. Unlike per-token loss it is
comparable across CP-REMI+, MIDI-like and REMI-flat, which encode the same notes in different
numbers of tokens.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.data.tokenizers import N_PITCHES, N_TRACKS, CPREMITokenizer, get_tokenizer


def _active_table(device: torch.device) -> torch.Tensor:
    table = torch.zeros(len(CPREMITokenizer.FAMILY_NAMES), 6, dtype=torch.bool, device=device)
    for fam, slots in CPREMITokenizer.ACTIVE_SLOTS.items():
        for s in slots:
            table[fam, s] = True
    return table


def _smoothed_ce(logits: torch.Tensor, target: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position (smoothed loss, exact NLL); both shaped like ``target``."""
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    if eps <= 0:
        return nll, nll
    return (1 - eps) * nll - eps * logp.mean(-1), nll


def count_notes(target: torch.Tensor, mask: torch.Tensor, representation: str) -> torch.Tensor:
    """Number of notes encoded in the (masked) targets."""
    if representation == "cp_remi":
        return ((target[..., 0] == CPREMITokenizer.NOTE) & mask).sum()
    tok = get_tokenizer(representation)
    if representation == "midi_like":
        lo, n = tok.vocab.offsets["ON"], N_TRACKS * N_PITCHES
    else:
        lo, n = tok.vocab.offsets["PITCH"], N_PITCHES
    return (((target >= lo) & (target < lo + n)) & mask).sum()


def music_loss(logits: list[torch.Tensor], target: torch.Tensor, mask: torch.Tensor,
               representation: str, label_smoothing: float = 0.0) -> dict[str, torch.Tensor]:
    n_tokens = mask.sum().clamp(min=1)
    out: dict[str, torch.Tensor] = {}
    if representation == "cp_remi":
        active = _active_table(target.device)[target[..., 0]] & mask.unsqueeze(-1)   # (B, T, 6)
        loss_sum = torch.zeros((), device=target.device)
        nll_sum = torch.zeros((), device=target.device)
        for i, lg in enumerate(logits):
            loss_i, nll_i = _smoothed_ce(lg, target[..., i], label_smoothing)
            a = active[..., i]
            loss_sum = loss_sum + (loss_i * a).sum()
            nll_sum = nll_sum + (nll_i * a).sum()
            out[f"slot_{CPREMITokenizer.SLOT_NAMES[i]}"] = ((nll_i * a).sum() / a.sum().clamp(min=1)).detach()
    else:
        loss_i, nll_i = _smoothed_ce(logits[0], target, label_smoothing)
        loss_sum = (loss_i * mask).sum()
        nll_sum = (nll_i * mask).sum()
    out["loss"] = loss_sum / n_tokens
    out["nll_sum"] = nll_sum.detach()
    out["n_tokens"] = n_tokens.detach()
    out["n_notes"] = count_notes(target, mask, representation).detach()
    return out


def attribute_loss(attr_logits: dict[str, torch.Tensor], attr_targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Mean CE over attributes that are mentioned at least once in the batch; plus accuracies."""
    losses, out = [], {}
    for k, lg in attr_logits.items():
        tgt = attr_targets[k]
        m = tgt >= 0
        if m.any():
            losses.append(F.cross_entropy(lg[m].float(), tgt[m]))
            out[f"acc_{k}"] = (lg[m].argmax(-1) == tgt[m]).float().mean().detach()
    out["loss"] = torch.stack(losses).mean() if losses else torch.zeros((), device=next(iter(attr_logits.values())).device)
    return out


def contrastive_loss(z_text: torch.Tensor, z_music: torch.Tensor, window_attrs: dict[str, torch.Tensor] | None = None,
                     temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE. Pairs whose windows share *all* attribute labels are not used as negatives."""
    logits = (z_text.float() @ z_music.float().T) / temperature
    b = logits.shape[0]
    eye = torch.eye(b, dtype=torch.bool, device=logits.device)
    if window_attrs is not None:
        same = torch.ones(b, b, dtype=torch.bool, device=logits.device)
        for v in window_attrs.values():
            same &= v[:, None] == v[None, :]
        logits = logits.masked_fill(same & ~eye, float("-inf"))
    labels = torch.arange(b, device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def nll_per_note(nll_sum: float, n_notes: float) -> dict[str, float]:
    """Nats and bits per note."""
    nats = nll_sum / max(1.0, n_notes)
    return {"nll_per_note": nats, "bits_per_note": nats / math.log(2)}
