"""Building blocks: attention with KV cache, FiLM, embeddings and output heads."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    """Multi-head attention (PyTorch SDPA) for causal self-attention or cross-attention.

    Self-attention supports an incremental KV ``cache`` (a dict, mutated in place) so generation
    with one token at a time matches the full-sequence forward pass exactly.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.h, self.dh = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.dh).transpose(1, 2)  # (B, H, T, Dh)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
        causal: bool = False,
        cache: dict | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        q = self._split(self.q(x))
        src = x if memory is None else memory
        k, v = self._split(self.k(src)), self._split(self.v(src))
        if cache is not None and memory is None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        mask = None
        if memory is not None and memory_mask is not None:
            mask = memory_mask[:, None, None, :]                      # (B, 1, 1, L) True = attend
        elif causal:
            tk = k.shape[2]
            qi = torch.arange(t, device=x.device)[:, None] + (tk - t)
            mask = torch.arange(tk, device=x.device)[None, :] <= qi   # (T, Tk)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(b, t, d))


class FiLM(nn.Module):
    """Feature-wise linear modulation x * (1 + gamma(c)) + beta(c); initialised to the identity."""

    def __init__(self, d_model: int, d_cond: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_cond, 2 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(cond).unsqueeze(1).chunk(2, dim=-1)
        return x * (1 + gamma) + beta


class CompoundEmbedding(nn.Module):
    """Sum of per-slot embeddings for CP-REMI+ rows, plus an optional bar-in-phrase embedding."""

    def __init__(self, vocab_sizes: Sequence[int], d_model: int, bar_family: int = 4,
                 phrase_len: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.slots = nn.ModuleList(nn.Embedding(v, d_model) for v in vocab_sizes)
        for emb in self.slots:
            nn.init.normal_(emb.weight, std=0.02)
        self.bar_family = bar_family
        self.phrase_len = phrase_len
        self.phrase = nn.Embedding(phrase_len, d_model) if phrase_len else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bar_offset: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, S). Returns embeddings and the running bar count after the last step (B,)."""
        h = sum(emb(x[..., i]) for i, emb in enumerate(self.slots))
        is_bar = (x[..., 0] == self.bar_family).long()
        offset = bar_offset if bar_offset is not None else torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        counts = offset[:, None] + torch.cumsum(is_bar, dim=1)       # bars seen so far (incl. current)
        if self.phrase is not None:
            h = h + self.phrase((counts - 1).clamp(min=0) % self.phrase_len)
        return self.drop(h), counts[:, -1]


class FlatEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bar_offset: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return self.drop(self.emb(x)), zeros


class CompoundHead(nn.Module):
    """Predict the family first, then the other slots conditioned on the (given or sampled) family."""

    def __init__(self, vocab_sizes: Sequence[int], d_model: int) -> None:
        super().__init__()
        self.family = nn.Linear(d_model, vocab_sizes[0])
        self.family_emb = nn.Embedding(vocab_sizes[0], d_model)
        self.mix = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())
        self.slots = nn.ModuleList(nn.Linear(d_model, v) for v in vocab_sizes[1:])

    def family_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.family(h)

    def slot_logits(self, h: torch.Tensor, family: torch.Tensor) -> list[torch.Tensor]:
        z = self.mix(h + self.family_emb(family))
        return [head(z) for head in self.slots]

    def forward(self, h: torch.Tensor, family: torch.Tensor) -> list[torch.Tensor]:
        """Teacher-forced logits for all slots: [family, metric, track, pitch, duration, velocity]."""
        return [self.family_logits(h)] + self.slot_logits(h, family)


class FlatHead(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, h: torch.Tensor, family: torch.Tensor | None = None) -> list[torch.Tensor]:
        return [self.out(h)]
