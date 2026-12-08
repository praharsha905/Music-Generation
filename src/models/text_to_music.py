"""Full text-to-music model: text encoder + token embedding + decoder + output head (+ aux heads).

Config (``model`` section), e.g. M4::

    representation: cp_remi            # cp_remi | midi_like | remi_flat
    d_model: 512
    text_encoder: {type: pretrained, model_name: distilbert-base-uncased, unfreeze_last_n: 2}
    decoder: {type: ma_lstm, n_layers: 3, n_heads: 8, self_attn_layers: [2], dropout: 0.1}
    cfg_dropout: 0.15                  # prob. of training with the null prompt (classifier-free guidance)
    attribute_heads: true              # auxiliary prediction of mentioned attributes from the text
    contrastive_dim: 128               # 0 disables the text-music contrastive projection
    phrase_len: 8                      # bar-in-phrase embedding for CP-REMI+ (0 disables)
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.data.tokenizers import CPREMITokenizer, get_tokenizer
from src.models.layers import CompoundEmbedding, CompoundHead, FlatEmbedding, FlatHead
from src.models.music_decoders import build_decoder
from src.models.text_encoders import AttributeHeads, ContrastiveProjection, TextEncoding, build_text_encoder


class TextToMusic(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg["d_model"]
        self.representation = cfg.get("representation", "cp_remi")
        tok = get_tokenizer(self.representation)
        self.is_compound = isinstance(tok, CPREMITokenizer)
        if self.is_compound:
            self.vocab_sizes = tuple(tok.vocab_sizes)
            self.embed = CompoundEmbedding(self.vocab_sizes, d, CPREMITokenizer.BAR, cfg.get("phrase_len", 8),
                                           cfg.get("embed_dropout", 0.1))
            self.head = CompoundHead(self.vocab_sizes, d)
        else:
            self.vocab_sizes = (tok.vocab_size,)
            self.embed = FlatEmbedding(tok.vocab_size, d, cfg.get("embed_dropout", 0.1))
            self.head = FlatHead(tok.vocab_size, d)
        self.text_encoder = build_text_encoder(cfg.get("text_encoder", {"type": "pretrained"}), d)
        self.decoder = build_decoder(cfg["decoder"], d)
        self.cfg_dropout = float(cfg.get("cfg_dropout", 0.0))
        self.attr_heads = AttributeHeads(d) if cfg.get("attribute_heads", False) else None
        cdim = int(cfg.get("contrastive_dim", 0))
        self.text_proj = ContrastiveProjection(d, cdim) if cdim else None
        self.music_proj = ContrastiveProjection(d, cdim) if cdim else None

    # ------------------------------------------------------------------ text
    @property
    def uses_attributes(self) -> bool:
        return getattr(self.text_encoder, "input_kind", "text") == "attributes"

    def encode_text(self, prompts: list[str] | None, attr_targets: dict | None) -> TextEncoding:
        return self.text_encoder(prompts, attr_targets)

    def null_text(self, batch_size: int) -> TextEncoding:
        return self.text_encoder.null(batch_size)

    # ------------------------------------------------------------------ training forward
    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Teacher-forced pass. ``batch`` from ``src.data.dataset.to_torch(collate(...))``."""
        x, mask = batch["input"], batch["mask"]
        text = self.encode_text(batch.get("prompts"), batch.get("attr_targets"))
        out: dict[str, Any] = {}
        if self.attr_heads is not None:
            out["attr_logits"] = self.attr_heads(text.pooled)

        cond = text
        if self.training and self.cfg_dropout > 0:
            keep = torch.rand(x.shape[0], device=x.device) >= self.cfg_dropout
            cond = text.select(keep, self.null_text(x.shape[0]))
            out["cfg_keep"] = keep

        emb, _ = self.embed(x)
        hidden, _ = self.decoder(emb, cond)
        family = batch["target"][..., 0] if self.is_compound else None
        out["logits"] = self.head(hidden, family)
        out["hidden"] = hidden

        if self.text_proj is not None:
            m = mask.unsqueeze(-1).float()
            music_vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
            out["z_text"] = self.text_proj(text.pooled)
            out["z_music"] = self.music_proj(music_vec)
        return out

    # ------------------------------------------------------------------ incremental (generation)
    def init_state(self, text: TextEncoding) -> dict:
        b = text.pooled.shape[0]
        return {"decoder": self.decoder.init_state(text),
                "bars": torch.zeros(b, dtype=torch.long, device=text.pooled.device)}

    def step(self, x: torch.Tensor, text: TextEncoding, state: dict) -> tuple[torch.Tensor, dict]:
        """Feed new steps ``x`` (B, t[, 6]); returns hidden states (B, t, D) and the new state."""
        emb, bars = self.embed(x, state["bars"])
        hidden, dec_state = self.decoder(emb, text, state["decoder"])
        return hidden, {"decoder": dec_state, "bars": bars}


def count_parameters(model: TextToMusic) -> dict[str, int]:
    """Parameter counts. ``core`` (embedding + decoder + head) is what the M1-M5 configs match."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone = getattr(model.text_encoder, "backbone", None)
    backbone_n = sum(p.numel() for p in backbone.parameters()) if backbone is not None else 0
    text_n = sum(p.numel() for p in model.text_encoder.parameters())
    return {
        "total": total,
        "trainable": trainable,
        "text_encoder": text_n,
        "text_backbone": backbone_n,
        "decoder": sum(p.numel() for p in model.decoder.parameters()),
        # embeddings + decoder + output head: the part that is size-matched across M1-M5
        "core": sum(p.numel() for m in (model.embed, model.decoder, model.head) for p in m.parameters()),
    }


def build_model(cfg: dict) -> TextToMusic:
    return TextToMusic(cfg)


# --------------------------------------------------------------------------- compact checkpoints

def frozen_parameter_names(model: nn.Module) -> set[str]:
    return {name for name, p in model.named_parameters() if not p.requires_grad}


def compact_state_dict(model: nn.Module) -> dict:
    """State dict without frozen parameters (e.g. frozen DistilBERT layers, ~265 MB), which are
    identical to the public pretrained weights and are reloaded from them when the model is built."""
    frozen = frozen_parameter_names(model)
    return {k: v for k, v in model.state_dict().items() if k not in frozen}


def load_compact_state_dict(model: nn.Module, state: dict) -> None:
    """Load a full or compact state dict; only frozen parameters may be missing."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    frozen = frozen_parameter_names(model)
    bad = [k for k in missing if k not in frozen]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
