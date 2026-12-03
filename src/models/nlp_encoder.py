"""NLP text encoders (Bi-LSTM baseline and Pretrained DistilBERT/MiniLM + Multi-Task Head)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.text_prompts import (
    DENSITY_CLASSES,
    MODE_CLASSES,
    MOOD_CLASSES,
    TEMPO_CLASSES,
    VELOCITY_CLASSES,
)

TOKEN_RE = re.compile(r"[a-z0-9#]+(?:-[a-z0-9#]+)*")


@dataclass
class TextEncoderOutput:
    """Outputs from an NLP prompt encoder."""

    cond_vec: torch.Tensor          # [B, text_dim]
    token_states: torch.Tensor      # [B, L, text_dim]
    token_mask: torch.Tensor        # [B, L] bool (True = valid token)
    attr_logits: dict[str, torch.Tensor]
    contrastive_proj: torch.Tensor  # [B, text_dim] L2-normalized


def _hash_tokenize(prompts: list[str], max_len: int = 48, vocab_size: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(prompts)
    ids = torch.zeros((bsz, max_len), dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    for i, text in enumerate(prompts):
        words = TOKEN_RE.findall(text.lower())[:max_len]
        if not words:
            words = ["pop"]
        for j, w in enumerate(words):
            digest = hashlib.md5(w.encode("utf-8")).hexdigest()
            ids[i, j] = (int(digest[:8], 16) % (vocab_size - 2)) + 2
            mask[i, j] = True
    return ids, mask


class MultiTaskMusicHead(nn.Module):
    """Predicts musical attributes from global prompt representation."""

    def __init__(self, text_dim: int) -> None:
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                "tempo": nn.Linear(text_dim, len(TEMPO_CLASSES)),
                "mode": nn.Linear(text_dim, len(MODE_CLASSES)),
                "density": nn.Linear(text_dim, len(DENSITY_CLASSES)),
                "mood": nn.Linear(text_dim, len(MOOD_CLASSES)),
                "velocity": nn.Linear(text_dim, len(VELOCITY_CLASSES)),
            }
        )

    def forward(self, cond_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: head(cond_vec) for name, head in self.heads.items()}


class BaseNLPEncoder(nn.Module):
    """Shared CFG null prompt embedding, multi-task head, and contrastive projection."""

    def __init__(self, text_dim: int, use_multitask_attr: bool = True) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.use_multitask_attr = use_multitask_attr
        self.null_cond = nn.Parameter(torch.randn(1, text_dim) * 0.02)
        self.null_token = nn.Parameter(torch.randn(1, 1, text_dim) * 0.02)
        self.attr_head = MultiTaskMusicHead(text_dim) if use_multitask_attr else None
        self.contrastive_head = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )

    def apply_cfg_dropout(
        self,
        cond_vec: torch.Tensor,
        token_states: torch.Tensor,
        token_mask: torch.Tensor,
        drop_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if drop_mask is None or not drop_mask.any():
            return cond_vec, token_states, token_mask

        bsz, seq_len, _ = token_states.shape
        dmask = drop_mask.view(bsz, 1)
        null_c = self.null_cond.expand(bsz, -1)
        cond_vec = torch.where(dmask, null_c, cond_vec)

        null_tok = self.null_token.expand(bsz, seq_len, -1)
        token_states = torch.where(dmask.unsqueeze(-1), null_tok, token_states)

        null_mask = torch.zeros_like(token_mask)
        null_mask[:, 0] = True
        token_mask = torch.where(dmask, null_mask, token_mask)
        return cond_vec, token_states, token_mask

    def finalize_output(
        self,
        cond_vec: torch.Tensor,
        token_states: torch.Tensor,
        token_mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        cond_vec, token_states, token_mask = self.apply_cfg_dropout(
            cond_vec, token_states, token_mask, drop_mask
        )
        attr_logits = self.attr_head(cond_vec) if self.attr_head is not None else {}
        c_proj = F.normalize(self.contrastive_head(cond_vec), dim=-1)
        return TextEncoderOutput(
            cond_vec=cond_vec,
            token_states=token_states,
            token_mask=token_mask,
            attr_logits=attr_logits,
            contrastive_proj=c_proj,
        )


class BiLSTMTextEncoder(BaseNLPEncoder):
    """NLP-1: Recurrent Bi-LSTM text encoder trained from scratch."""

    def __init__(
        self,
        text_dim: int = 256,
        max_text_len: int = 48,
        vocab_size: int = 8192,
        use_multitask_attr: bool = True,
    ) -> None:
        super().__init__(text_dim=text_dim, use_multitask_attr=use_multitask_attr)
        self.max_text_len = max_text_len
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=text_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.attn_score = nn.Linear(text_dim, 1)
        self.norm = nn.LayerNorm(text_dim)

    def forward(
        self,
        prompts: list[str],
        device: torch.device,
        drop_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        ids, mask = _hash_tokenize(prompts, max_len=self.max_text_len, vocab_size=self.vocab_size)
        ids = ids.to(device)
        mask = mask.to(device)

        emb = self.embed(ids)
        token_states, _ = self.bilstm(emb)
        token_states = self.norm(token_states)

        scores = self.attn_score(token_states).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        cond_vec = torch.sum(token_states * weights, dim=1)
        return self.finalize_output(cond_vec, token_states, mask, drop_mask=drop_mask)


class PretrainedTextEncoder(BaseNLPEncoder):
    """NLP-2 / NLP-3: Pretrained DistilBERT/MiniLM encoder with optional partial unfreezing."""

    def __init__(
        self,
        pretrained_name: str = "distilbert-base-uncased",
        text_dim: int = 256,
        max_text_len: int = 48,
        freeze_backbone: bool = True,
        unfreeze_last_n: int = 0,
        use_multitask_attr: bool = True,
        allow_offline_fallback: bool = True,
    ) -> None:
        super().__init__(text_dim=text_dim, use_multitask_attr=use_multitask_attr)
        self.max_text_len = max_text_len
        self.fallback_encoder: BiLSTMTextEncoder | None = None
        self.tokenizer = None
        self.backbone = None

        try:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
            self.backbone = AutoModel.from_pretrained(pretrained_name)
            hidden_size = int(self.backbone.config.hidden_size)
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, text_dim),
                nn.LayerNorm(text_dim),
            )
            self._configure_freezing(freeze_backbone, unfreeze_last_n)
        except Exception as exc:
            if not allow_offline_fallback:
                raise RuntimeError(
                    f"Could not load pretrained NLP model '{pretrained_name}': {exc}"
                ) from exc
            self.fallback_encoder = BiLSTMTextEncoder(
                text_dim=text_dim,
                max_text_len=max_text_len,
                use_multitask_attr=use_multitask_attr,
            )

    def _configure_freezing(self, freeze_backbone: bool, unfreeze_last_n: int) -> None:
        if self.backbone is None:
            return
        for p in self.backbone.parameters():
            p.requires_grad = not freeze_backbone

        if freeze_backbone or unfreeze_last_n <= 0:
            return

        # Freeze all first, then unfreeze last N transformer layers
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = None
        if hasattr(self.backbone, "transformer") and hasattr(self.backbone.transformer, "layer"):
            layers = self.backbone.transformer.layer
        elif hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            layers = self.backbone.encoder.layer

        if layers is not None:
            for layer in layers[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        else:
            for p in self.backbone.parameters():
                p.requires_grad = True

    def forward(
        self,
        prompts: list[str],
        device: torch.device,
        drop_mask: torch.Tensor | None = None,
    ) -> TextEncoderOutput:
        if self.fallback_encoder is not None:
            return self.fallback_encoder(prompts, device=device, drop_mask=drop_mask)

        assert self.tokenizer is not None and self.backbone is not None
        enc = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        has_trainable = any(p.requires_grad for p in self.backbone.parameters())
        if has_trainable:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        else:
            with torch.no_grad():
                out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)

        hidden = self.proj(out.last_hidden_state)
        mask_bool = attention_mask.bool()
        mask_f = mask_bool.unsqueeze(-1).float()
        cond_vec = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.finalize_output(cond_vec, hidden, mask_bool, drop_mask=drop_mask)
