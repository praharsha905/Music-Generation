"""Music decoders. All share one interface so training and generation code is identical:

    hidden, state = decoder(x_emb, text, state=None)

* ``state=None``  -> full-sequence (training) mode.
* ``state=decoder.init_state(...)`` -> incremental mode: feed one or more new steps and get the
  updated state; results match the full-sequence pass (tested).

Decoders
* ``RNNDecoder``          LSTM / GRU with ``init`` (text -> initial state, M1) or ``concat``
                          (text vector appended to every input, M2/M3) conditioning.
* ``MALSTMDecoder``       proposed MA-LSTM (M4): per layer residual LSTM + FiLM(text), optional
                          gated causal self-attention, gated cross-attention to prompt tokens.
* ``TransformerDecoder``  pre-LN causal Transformer with cross-attention + FiLM (M5).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn

from src.models.layers import Attention, FiLM
from src.models.text_encoders import TextEncoding


# --------------------------------------------------------------------------- plain RNN (M1-M3)

class RNNDecoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int = 3, cell: str = "lstm", conditioning: str = "concat",
                 dropout: float = 0.1) -> None:
        super().__init__()
        if conditioning not in ("init", "concat"):
            raise ValueError("RNNDecoder conditioning must be 'init' or 'concat'")
        self.cell, self.conditioning, self.n_layers, self.d = cell, conditioning, n_layers, d_model
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(d_model, d_model, num_layers=n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        if conditioning == "concat":
            self.in_proj = nn.Linear(2 * d_model, d_model)
        else:
            n_states = 2 if cell == "lstm" else 1
            self.init_proj = nn.Linear(d_model, n_layers * n_states * d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def _initial(self, text: TextEncoding) -> Any:
        if self.conditioning != "init":
            return None
        b = text.pooled.shape[0]
        n_states = 2 if self.cell == "lstm" else 1
        s = torch.tanh(self.init_proj(text.pooled)).view(b, n_states, self.n_layers, self.d)
        s = s.permute(1, 2, 0, 3).contiguous()                       # (n_states, L, B, D)
        return (s[0], s[1]) if self.cell == "lstm" else s[0]

    def init_state(self, text: TextEncoding) -> dict:
        return {"rnn": self._initial(text)}

    def forward(self, x: torch.Tensor, text: TextEncoding, state: dict | None = None):
        if self.conditioning == "concat":
            x = self.in_proj(torch.cat([x, text.pooled[:, None].expand(-1, x.shape[1], -1)], dim=-1))
        h0 = state["rnn"] if state is not None else self._initial(text)
        out, hn = self.rnn(x, h0)
        new_state = {"rnn": hn} if state is not None else None
        return self.norm(self.drop(out)), new_state


# --------------------------------------------------------------------------- MA-LSTM (M4)

class MALSTMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, self_attention: bool, cross_attention: bool,
                 dropout: float, film: bool = True) -> None:
        super().__init__()
        self.ln_rnn = nn.LayerNorm(d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.film = FiLM(d_model, d_model) if film else None
        self.drop = nn.Dropout(dropout)
        self.self_attn = Attention(d_model, n_heads, dropout) if self_attention else None
        if self_attention:
            self.ln_self = nn.LayerNorm(d_model)
            self.gate_self = nn.Parameter(torch.zeros(1))   # tanh(0) = 0: starts as a pure LSTM block
        self.cross_attn = Attention(d_model, n_heads, dropout) if cross_attention else None
        if cross_attention:
            self.ln_cross = nn.LayerNorm(d_model)
            self.gate_cross = nn.Parameter(torch.zeros(1))

    def forward(self, x, text: TextEncoding, rnn_state=None, cache: dict | None = None):
        h, rnn_state = self.lstm(self.ln_rnn(x), rnn_state)
        x = x + self.drop(h)
        if self.film is not None:
            x = self.film(x, text.pooled)
        if self.self_attn is not None:
            a = self.self_attn(self.ln_self(x), causal=True, cache=cache)
            x = x + torch.tanh(self.gate_self) * self.drop(a)
        if self.cross_attn is not None:
            a = self.cross_attn(self.ln_cross(x), memory=text.tokens, memory_mask=text.mask)
            x = x + torch.tanh(self.gate_cross) * self.drop(a)
        return x, rnn_state


class MALSTMDecoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int = 3, n_heads: int = 8,
                 self_attn_layers: Sequence[int] | None = None, cross_attention: bool = True,
                 dropout: float = 0.1, film: bool = True) -> None:
        super().__init__()
        sa = set(range(n_layers)) if self_attn_layers is None else set(self_attn_layers)
        self.blocks = nn.ModuleList(
            MALSTMBlock(d_model, n_heads, i in sa, cross_attention, dropout, film) for i in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def init_state(self, text: TextEncoding) -> dict:
        return {"rnn": [None] * len(self.blocks), "cache": [{} for _ in self.blocks]}

    def forward(self, x: torch.Tensor, text: TextEncoding, state: dict | None = None):
        new_rnn = []
        for i, block in enumerate(self.blocks):
            rnn_state = state["rnn"][i] if state is not None else None
            cache = state["cache"][i] if state is not None else None
            x, rs = block(x, text, rnn_state, cache)
            new_rnn.append(rs)
        if state is not None:
            state = {"rnn": new_rnn, "cache": state["cache"]}
        return self.norm(x), state


# --------------------------------------------------------------------------- Transformer (M5)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = Attention(d_model, n_heads, dropout)
        self.cross_attn = Attention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff_mult * d_model, d_model))
        self.film = FiLM(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, text: TextEncoding, cache: dict | None = None):
        x = x + self.drop(self.self_attn(self.ln1(x), causal=True, cache=cache))
        x = x + self.drop(self.cross_attn(self.ln2(x), memory=text.tokens, memory_mask=text.mask))
        x = x + self.drop(self.ff(self.ln3(x)))
        return self.film(x, text.pooled)


class TransformerDecoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int = 6, n_heads: int = 8, ff_mult: int = 4,
                 dropout: float = 0.1, max_len: int = 4096) -> None:
        super().__init__()
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(TransformerBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.max_len = max_len

    def init_state(self, text: TextEncoding) -> dict:
        return {"pos": 0, "cache": [{} for _ in self.blocks]}

    def forward(self, x: torch.Tensor, text: TextEncoding, state: dict | None = None):
        start = state["pos"] if state is not None else 0
        t = x.shape[1]
        if start + t > self.max_len:
            raise ValueError(f"sequence length {start + t} exceeds max_len {self.max_len}")
        x = x + self.pos(torch.arange(start, start + t, device=x.device))[None]
        for i, block in enumerate(self.blocks):
            x = block(x, text, state["cache"][i] if state is not None else None)
        if state is not None:
            state = {"pos": start + t, "cache": state["cache"]}
        return self.norm(x), state


def build_decoder(cfg: dict, d_model: int) -> nn.Module:
    kind = cfg["type"]
    dropout = cfg.get("dropout", 0.1)
    if kind in ("lstm", "gru"):
        return RNNDecoder(d_model, cfg.get("n_layers", 3), kind, cfg.get("conditioning", "concat"), dropout)
    if kind == "ma_lstm":
        return MALSTMDecoder(d_model, cfg.get("n_layers", 3), cfg.get("n_heads", 8),
                             cfg.get("self_attn_layers"), cfg.get("cross_attention", True), dropout,
                             cfg.get("film", True))
    if kind == "transformer":
        return TransformerDecoder(d_model, cfg.get("n_layers", 6), cfg.get("n_heads", 8),
                                  cfg.get("ff_mult", 4), dropout, cfg.get("max_len", 4096))
    raise ValueError(f"Unknown decoder type {kind!r}")
