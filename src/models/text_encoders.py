"""Prompt encoders that produce (a) a pooled vector and (b) a token sequence for cross-attention.

* ``PretrainedTextEncoder``  - HuggingFace model (default distilbert-base-uncased), mean pooling,
  last ``unfreeze_last_n`` transformer layers trainable (0 = fully frozen).
* ``BiLSTMTextEncoder``      - small encoder trained from scratch on hashed words (no pretraining).
* ``AttributeEncoder``       - M4-A: no language at all; embeds the *mentioned* attributes directly.
  Same information as the prompt, so M4 vs M4-A measures what natural language adds.

All encoders return :class:`TextEncoding` with width ``d_model`` and own learned "null" encodings
used for classifier-free guidance. :class:`AttributeHeads` predicts the mentioned attributes from
the pooled vector (auxiliary loss) and :class:`ContrastiveProjection` maps to a shared text-music
embedding space.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

ATTRIBUTE_CLASSES = {  # number of classes per attribute (matches src.data.prompts.mentioned_targets)
    "tempo": 3, "key": 12, "mode": 2, "density": 3, "dynamics": 3, "register": 3, "mood": 4,
}


@dataclass
class TextEncoding:
    pooled: torch.Tensor   # (B, D)
    tokens: torch.Tensor   # (B, L, D)
    mask: torch.Tensor     # (B, L) bool, True = real token

    def select(self, keep: torch.Tensor, null: "TextEncoding") -> "TextEncoding":
        """Per-sample choice: rows where ``keep`` is False are replaced by the null encoding (CFG)."""
        b, l, d = self.tokens.shape
        k = keep.view(-1, 1)
        pooled = torch.where(k, self.pooled, null.pooled.expand(b, -1))
        null_tokens = torch.zeros_like(self.tokens)
        null_tokens[:, :1] = null.tokens[:, :1].expand(b, 1, d)
        null_mask = torch.zeros_like(self.mask)
        null_mask[:, 0] = True
        tokens = torch.where(k.unsqueeze(-1), self.tokens, null_tokens)
        mask = torch.where(k, self.mask, null_mask)
        return TextEncoding(pooled, tokens, mask)


class _NullMixin(nn.Module):
    """Learned unconditional encoding: one pooled vector and a single 'null' token."""

    def _init_null(self, d_model: int) -> None:
        self.null_pooled = nn.Parameter(torch.zeros(1, d_model))
        self.null_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def null(self, batch_size: int) -> TextEncoding:
        dev = self.null_pooled.device
        return TextEncoding(
            self.null_pooled.expand(batch_size, -1),
            self.null_token.expand(batch_size, 1, -1),
            torch.ones(batch_size, 1, dtype=torch.bool, device=dev),
        )


# --------------------------------------------------------------------------- pretrained

class PretrainedTextEncoder(_NullMixin):
    input_kind = "text"

    def __init__(self, d_model: int, model_name: str = "distilbert-base-uncased",
                 unfreeze_last_n: int = 2, max_length: int = 64) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as exc:  # no silent fallback: experiments must use the encoder they name
            raise ImportError("PretrainedTextEncoder needs `pip install transformers`") from exc
        # The checkpoint's unused pretraining head (vocab_* weights) triggers a noisy load report.
        previous = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.backbone = AutoModel.from_pretrained(model_name)
        finally:
            hf_logging.set_verbosity(previous)
        self.max_length = max_length
        hidden = self.backbone.config.hidden_size if hasattr(self.backbone.config, "hidden_size") else self.backbone.config.dim
        self.proj = nn.Sequential(nn.Linear(hidden, d_model), nn.LayerNorm(d_model))
        self._init_null(d_model)
        self.unfreeze_last_n = unfreeze_last_n
        self.set_trainable_layers(unfreeze_last_n)
        self.train(self.training)

    def train(self, mode: bool = True) -> "PretrainedTextEncoder":
        """A fully frozen backbone stays in eval mode (no dropout noise on fixed features)."""
        super().train(mode)
        if self.unfreeze_last_n == 0:
            self.backbone.eval()
        return self

    def _layers(self) -> Sequence[nn.Module]:
        for path in ("transformer.layer", "encoder.layer", "encoder.layers", "layers"):
            mod = self.backbone
            try:
                for part in path.split("."):
                    mod = getattr(mod, part)
                return list(mod)
            except AttributeError:
                continue
        raise AttributeError("Could not locate transformer layers to unfreeze")

    def set_trainable_layers(self, n: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self._layers()[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.unfreeze_last_n = n

    def forward(self, prompts: Sequence[str], attr_targets: dict | None = None) -> TextEncoding:
        dev = self.null_pooled.device
        enc = self.tokenizer(list(prompts), padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt")
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        with torch.set_grad_enabled(self.training and self.unfreeze_last_n > 0 and torch.is_grad_enabled()):
            hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        tokens = self.proj(hidden)
        m = mask.bool()
        pooled = (tokens * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return TextEncoding(pooled, tokens, m)


# --------------------------------------------------------------------------- from scratch

class BiLSTMTextEncoder(_NullMixin):
    """Word-hashing embeddings + 2-layer Bi-LSTM + attention pooling (no pretrained knowledge)."""

    input_kind = "text"

    def __init__(self, d_model: int, n_buckets: int = 8192, emb_dim: int = 256, n_layers: int = 2,
                 max_length: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_buckets = n_buckets
        self.max_length = max_length
        self.embed = nn.Embedding(n_buckets + 1, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, d_model // 2, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.attn = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)
        self._init_null(d_model)

    def word_ids(self, text: str) -> list[int]:
        words = re.findall(r"[a-z0-9#]+", text.lower())[: self.max_length] or ["<empty>"]
        return [zlib.crc32(w.encode("utf-8")) % self.n_buckets + 1 for w in words]

    def forward(self, prompts: Sequence[str], attr_targets: dict | None = None) -> TextEncoding:
        dev = self.null_pooled.device
        ids = [self.word_ids(p) for p in prompts]
        length = max(len(x) for x in ids)
        batch = torch.zeros(len(ids), length, dtype=torch.long, device=dev)
        for i, x in enumerate(ids):
            batch[i, : len(x)] = torch.tensor(x, device=dev)
        mask = batch != 0
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(batch), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        tokens, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=length)
        tokens = self.norm(tokens)
        scores = self.attn(tokens).squeeze(-1).masked_fill(~mask, float("-inf"))
        pooled = (torch.softmax(scores, dim=1).unsqueeze(-1) * tokens).sum(1)
        return TextEncoding(pooled, tokens, mask)


# --------------------------------------------------------------------------- attributes only (M4-A)

class AttributeEncoder(_NullMixin):
    """Embeds mentioned attributes; an unmentioned attribute gets its own 'unspecified' embedding."""

    input_kind = "attributes"

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.names = list(ATTRIBUTE_CLASSES)
        self.tables = nn.ModuleDict({k: nn.Embedding(n + 1, d_model) for k, n in ATTRIBUTE_CLASSES.items()})
        self.type_emb = nn.Parameter(torch.randn(len(self.names), d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self._init_null(d_model)

    def forward(self, prompts: Sequence[str] | None = None, attr_targets: dict | None = None) -> TextEncoding:
        if attr_targets is None:
            raise ValueError("AttributeEncoder needs attr_targets (class ids, -1 = not mentioned)")
        cols = []
        for i, k in enumerate(self.names):
            idx = attr_targets[k].long() + 1          # -1 (unspecified) -> 0
            cols.append(self.tables[k](idx) + self.type_emb[i])
        tokens = self.norm(torch.stack(cols, dim=1))  # (B, n_attrs, D)
        specified = torch.stack([attr_targets[k] >= 0 for k in self.names], dim=1)
        mask = torch.ones_like(specified)              # unspecified tokens stay visible (they say "any")
        weights = specified.float() + 1e-3
        pooled = (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True)
        return TextEncoding(pooled, tokens, mask)


# --------------------------------------------------------------------------- heads

class AttributeHeads(nn.Module):
    """Predict each attribute from the pooled text vector (loss only on mentioned attributes)."""

    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.heads = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n))
            for k, n in ATTRIBUTE_CLASSES.items()
        })

    def forward(self, pooled: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: head(pooled) for k, head in self.heads.items()}


class ContrastiveProjection(nn.Module):
    """Projects to a shared L2-normalised space for text-music contrastive alignment."""

    def __init__(self, d_in: int, d_out: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_in), nn.GELU(), nn.Linear(d_in, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.net(x), dim=-1)


def build_text_encoder(cfg: dict, d_model: int) -> nn.Module:
    """cfg example: {type: pretrained, model_name: distilbert-base-uncased, unfreeze_last_n: 2}."""
    kind = cfg.get("type", "pretrained")
    if kind == "pretrained":
        return PretrainedTextEncoder(d_model, cfg.get("model_name", "distilbert-base-uncased"),
                                     cfg.get("unfreeze_last_n", 2), cfg.get("max_length", 64))
    if kind == "bilstm":
        return BiLSTMTextEncoder(d_model, cfg.get("n_buckets", 8192), cfg.get("emb_dim", 256),
                                 cfg.get("n_layers", 2), cfg.get("max_length", 64))
    if kind == "attributes":
        return AttributeEncoder(d_model)
    raise ValueError(f"Unknown text encoder type {kind!r}")
