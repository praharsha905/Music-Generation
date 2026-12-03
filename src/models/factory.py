"""Model factory assembling NLP encoders and Music decoders from config."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.music_models import RecurrentMusicDecoder, TransformerMusicDecoder
from src.models.nlp_encoder import (
    BiLSTMTextEncoder,
    PretrainedTextEncoder,
    TextEncoderOutput,
)


class TextToMusicModel(nn.Module):
    """End-to-end Text-to-Symbolic-Music architecture."""

    def __init__(self, nlp_encoder: nn.Module, music_decoder: nn.Module) -> None:
        super().__init__()
        self.nlp_encoder = nlp_encoder
        self.music_decoder = music_decoder

    def encode_text(
        self,
        prompts: list[str],
        device: torch.device,
        drop_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        return self.nlp_encoder(prompts, device=device, drop_mask=drop_mask)

    def decode_music(
        self,
        input_ids: torch.Tensor,
        text_out: TextEncoderOutput,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        return self.music_decoder(input_ids, text_out, attention_mask=attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        prompts: list[str],
        attention_mask: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], TextEncoderOutput, torch.Tensor]:
        text_out = self.encode_text(prompts, device=input_ids.device, drop_mask=drop_mask)
        logits, music_proj = self.decode_music(input_ids, text_out, attention_mask=attention_mask)
        return logits, text_out, music_proj


def build_model(cfg: dict[str, Any], allow_offline_nlp_fallback: bool = True) -> TextToMusicModel:
    """Instantiate NLP encoder + music decoder from a loaded config dictionary."""
    nlp_cfg = cfg["nlp"]
    m_cfg = cfg["model"]
    max_len = max(1024, int(cfg["data"]["max_seq_len"]) + 64)

    if nlp_cfg["encoder_type"] == "bilstm":
        nlp_encoder: nn.Module = BiLSTMTextEncoder(
            text_dim=int(nlp_cfg["text_dim"]),
            max_text_len=int(nlp_cfg["max_text_len"]),
            use_multitask_attr=bool(nlp_cfg.get("use_multitask_attr", True)),
        )
    else:
        nlp_encoder = PretrainedTextEncoder(
            pretrained_name=str(nlp_cfg["pretrained_name"]),
            text_dim=int(nlp_cfg["text_dim"]),
            max_text_len=int(nlp_cfg["max_text_len"]),
            freeze_backbone=bool(nlp_cfg.get("freeze_backbone", True)),
            unfreeze_last_n=int(nlp_cfg.get("unfreeze_last_n", 0)),
            use_multitask_attr=bool(nlp_cfg.get("use_multitask_attr", True)),
            allow_offline_fallback=allow_offline_nlp_fallback,
        )

    arch = str(m_cfg["arch"])
    if arch == "transformer":
        music_decoder: nn.Module = TransformerMusicDecoder(
            representation=str(m_cfg["representation"]),
            d_model=int(m_cfg["d_model"]),
            n_layers=int(m_cfg["n_layers"]),
            n_heads=int(m_cfg["n_heads"]),
            text_dim=int(nlp_cfg["text_dim"]),
            dropout=float(m_cfg["dropout"]),
            tie_weights=bool(m_cfg.get("tie_weights", True)),
            use_metric_embed=bool(m_cfg.get("use_metric_embed", True)),
            use_track_embed=bool(m_cfg.get("use_track_embed", True)),
            max_len=max_len,
        )
    else:
        music_decoder = RecurrentMusicDecoder(
            representation=str(m_cfg["representation"]),
            arch=arch,
            conditioning=str(m_cfg["conditioning"]),
            d_model=int(m_cfg["d_model"]),
            n_layers=int(m_cfg["n_layers"]),
            n_heads=int(m_cfg.get("n_heads", 8)),
            text_dim=int(nlp_cfg["text_dim"]),
            dropout=float(m_cfg["dropout"]),
            tie_weights=bool(m_cfg.get("tie_weights", True)),
            use_metric_embed=bool(m_cfg.get("use_metric_embed", True)),
            use_track_embed=bool(m_cfg.get("use_track_embed", True)),
            use_temporal_attn=bool(m_cfg.get("use_temporal_attn", False)),
            max_len=max_len,
        )

    return TextToMusicModel(nlp_encoder=nlp_encoder, music_decoder=music_decoder)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    decoder_total = sum(p.numel() for p in model.music_decoder.parameters()) if hasattr(model, "music_decoder") else total
    return {
        "total": total,
        "trainable": trainable,
        "music_decoder": decoder_total,
    }
