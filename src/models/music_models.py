"""Conditioned symbolic music decoders: M1-M3 (LSTM/GRU), M4 (Text-MA-LSTM), M5 (Transformer)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.tokenizer import CPREMITokenizer, FlatEventTokenizer
from src.models.nlp_encoder import TextEncoderOutput


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation conditioning music states on text embeddings."""

    def __init__(self, text_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(text_dim, hidden_dim * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.proj(cond_vec).unsqueeze(1)  # [B, 1, 2H]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class CausalSelfAttentionBlock(nn.Module):
    """Causal multi-head temporal self-attention using PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return x + self.drop(self.out_proj(attn))


class TextCrossAttentionBlock(nn.Module):
    """Cross-attention from symbolic music states to NLP prompt token states."""

    def __init__(self, d_model: int, text_dim: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.kv_proj = nn.Linear(text_dim, d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        text_states: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.norm_q(x)
        kv = self.kv_proj(text_states)
        key_padding_mask = ~text_mask  # True = ignore in MultiheadAttention
        attn_out, _ = self.mha(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        return x + self.drop(attn_out)


class MusicInputEmbedder(nn.Module):
    """Unified input embedding for Flat or CP-REMI+ representations."""

    def __init__(
        self,
        representation: str,
        d_model: int,
        use_metric_embed: bool = True,
        use_track_embed: bool = True,
        dropout: float = 0.1,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.d_model = d_model
        self.use_metric_embed = use_metric_embed
        self.use_track_embed = use_track_embed
        self.drop = nn.Dropout(dropout)

        if representation == "flat":
            flat_vocab = FlatEventTokenizer().vocab_size
            self.flat_embed = nn.Embedding(flat_vocab, d_model, padding_idx=0)
            self.pos_embed = nn.Embedding(max_len, d_model)
            nn.init.normal_(self.flat_embed.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.flat_embed.weight[0].zero_()
        else:
            vocab_sizes = CPREMITokenizer.VOCAB_SIZES
            self.slot_embeds = nn.ModuleList(
                [nn.Embedding(vs, d_model, padding_idx=0) for vs in vocab_sizes]
            )
            for emb in self.slot_embeds:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
                with torch.no_grad():
                    emb.weight[0].zero_()
            self.bar_cycle_embed = nn.Embedding(8, d_model) if use_metric_embed else None
            if self.bar_cycle_embed is not None:
                nn.init.normal_(self.bar_cycle_embed.weight, mean=0.0, std=0.02)
            self.seq_pos_embed = nn.Embedding(max_len, d_model)
            nn.init.normal_(self.seq_pos_embed.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape[:2]
        device = input_ids.device
        pos_ids = torch.arange(seq_len, device=device).clamp(max=self.seq_pos_embed.num_embeddings - 1 if hasattr(self, "seq_pos_embed") else self.pos_embed.num_embeddings - 1)

        if self.representation == "flat":
            x = self.flat_embed(input_ids) + self.pos_embed(pos_ids).unsqueeze(0)
            return self.drop(x)

        # CP-REMI+ 6-slot sum: (event_type, pos_tempo, track, pitch, duration, velocity)
        x = torch.zeros((bsz, seq_len, self.d_model), device=device)
        for slot_idx, emb in enumerate(self.slot_embeds):
            if slot_idx == 1 and not self.use_metric_embed:
                continue
            if slot_idx == 2 and not self.use_track_embed:
                continue
            x = x + emb(input_ids[:, :, slot_idx])

        if self.bar_cycle_embed is not None:
            is_bar = (input_ids[:, :, 0] == CPREMITokenizer.BAR).long()
            bar_idx = (torch.cumsum(is_bar, dim=1) - 1).clamp(min=0) % 8
            x = x + 0.5 * self.bar_cycle_embed(bar_idx)

        x = x + 0.25 * self.seq_pos_embed(pos_ids).unsqueeze(0)
        return self.drop(x)


class MusicOutputHead(nn.Module):
    """Flat single-head or CP-REMI+ 6-head factorized output projection."""

    def __init__(
        self,
        representation: str,
        d_model: int,
        embedder: MusicInputEmbedder,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.norm = nn.LayerNorm(d_model)

        if representation == "flat":
            flat_vocab = FlatEventTokenizer().vocab_size
            self.flat_head = nn.Linear(d_model, flat_vocab, bias=False)
            if tie_weights:
                self.flat_head.weight = embedder.flat_embed.weight
        else:
            self.slot_heads = nn.ModuleDict()
            for idx, (name, vs) in enumerate(
                zip(CPREMITokenizer.SLOT_NAMES, CPREMITokenizer.VOCAB_SIZES)
            ):
                head = nn.Linear(d_model, vs, bias=not (tie_weights and name == "pitch"))
                if tie_weights and name == "pitch":
                    head.weight = embedder.slot_embeds[idx].weight
                self.slot_heads[name] = head

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.norm(hidden)
        if self.representation == "flat":
            return {"flat": self.flat_head(h)}
        return {name: head(h) for name, head in self.slot_heads.items()}


class RecurrentMusicDecoder(nn.Module):
    """Unified LSTM/GRU and Proposed Text-MA-LSTM music generator."""

    def __init__(
        self,
        representation: str,
        arch: str,
        conditioning: str,
        d_model: int,
        n_layers: int,
        n_heads: int,
        text_dim: int,
        dropout: float = 0.25,
        tie_weights: bool = True,
        use_metric_embed: bool = True,
        use_track_embed: bool = True,
        use_temporal_attn: bool = False,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.arch = arch
        self.conditioning = conditioning
        self.d_model = d_model
        self.n_layers = n_layers

        self.embedder = MusicInputEmbedder(
            representation=representation,
            d_model=d_model,
            use_metric_embed=use_metric_embed,
            use_track_embed=use_track_embed,
            dropout=dropout,
            max_len=max_len,
        )

        # Conditioning projections
        if conditioning == "init":
            self.init_h = nn.Linear(text_dim, n_layers * d_model)
            self.init_c = nn.Linear(text_dim, n_layers * d_model)
        elif conditioning == "concat":
            self.cond_in_proj = nn.Linear(text_dim, d_model)

        self.use_residual_layers = arch == "ma_lstm"
        if self.use_residual_layers:
            self.lstm_layers = nn.ModuleList(
                [nn.LSTM(d_model, d_model, num_layers=1, batch_first=True) for _ in range(n_layers)]
            )
            self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
            self.films = (
                nn.ModuleList([FiLMLayer(text_dim, d_model) for _ in range(n_layers)])
                if conditioning == "film_cross_attn"
                else None
            )
            self.drop = nn.Dropout(dropout)
        else:
            rnn_cls = nn.GRU if arch == "gru" else nn.LSTM
            self.rnn = rnn_cls(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )

        self.temporal_attn = (
            CausalSelfAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
            if use_temporal_attn
            else None
        )
        self.cross_attn = (
            TextCrossAttentionBlock(d_model, text_dim=text_dim, n_heads=n_heads, dropout=dropout)
            if conditioning == "film_cross_attn"
            else None
        )
        if self.temporal_attn is not None and self.use_residual_layers:
            self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        else:
            self.fusion_gate = None

        self.music_pool_proj = nn.Sequential(
            nn.Linear(d_model, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.output_head = MusicOutputHead(
            representation=representation,
            d_model=d_model,
            embedder=self.embedder,
            tie_weights=tie_weights,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        text_out: TextEncoderOutput,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        bsz = input_ids.shape[0]
        x = self.embedder(input_ids)

        if self.conditioning == "concat":
            x = x + self.cond_in_proj(text_out.cond_vec).unsqueeze(1)

        if self.use_residual_layers:
            h = x
            for idx, (lstm, norm) in enumerate(zip(self.lstm_layers, self.layer_norms)):
                out, _ = lstm(h)
                if self.films is not None:
                    out = self.films[idx](out, text_out.cond_vec)
                h = norm(h + self.drop(out))
            rnn_hidden = h
        else:
            if self.conditioning == "init":
                h0 = (
                    self.init_h(text_out.cond_vec)
                    .view(bsz, self.n_layers, self.d_model)
                    .transpose(0, 1)
                    .contiguous()
                )
                if self.arch == "gru":
                    rnn_hidden, _ = self.rnn(x, h0)
                else:
                    c0 = (
                        self.init_c(text_out.cond_vec)
                        .view(bsz, self.n_layers, self.d_model)
                        .transpose(0, 1)
                        .contiguous()
                    )
                    rnn_hidden, _ = self.rnn(x, (h0, c0))
            else:
                rnn_hidden, _ = self.rnn(x)

        hidden = rnn_hidden
        if self.temporal_attn is not None:
            attn_h = self.temporal_attn(hidden)
            if self.fusion_gate is not None:
                gate = self.fusion_gate(torch.cat([rnn_hidden, attn_h], dim=-1))
                hidden = gate * attn_h + (1.0 - gate) * rnn_hidden
            else:
                hidden = attn_h

        if self.cross_attn is not None:
            hidden = self.cross_attn(hidden, text_out.token_states, text_out.token_mask)

        # Pooled music representation for contrastive text-MIDI alignment
        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)
        music_proj = F.normalize(self.music_pool_proj(pooled), dim=-1)

        logits = self.output_head(hidden)
        return logits, music_proj


class TransformerBlock(nn.Module):
    """Pre-LN Causal Transformer Decoder layer with text cross-attention and FiLM."""

    def __init__(self, d_model: int, text_dim: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.self_attn = CausalSelfAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
        self.cross_attn = TextCrossAttentionBlock(d_model, text_dim=text_dim, n_heads=n_heads, dropout=dropout)
        self.film = FiLMLayer(text_dim, d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        text_states: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.self_attn(x)
        x = self.cross_attn(x, text_states, text_mask)
        x = self.film(x, cond_vec)
        return x + self.ffn(self.norm_ffn(x))


class TransformerMusicDecoder(nn.Module):
    """M5: Parameter-matched Causal Transformer Decoder benchmark."""

    def __init__(
        self,
        representation: str,
        d_model: int,
        n_layers: int,
        n_heads: int,
        text_dim: int,
        dropout: float = 0.15,
        tie_weights: bool = True,
        use_metric_embed: bool = True,
        use_track_embed: bool = True,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.embedder = MusicInputEmbedder(
            representation=representation,
            d_model=d_model,
            use_metric_embed=use_metric_embed,
            use_track_embed=use_track_embed,
            dropout=dropout,
            max_len=max_len,
        )
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, text_dim=text_dim, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.music_pool_proj = nn.Sequential(
            nn.Linear(d_model, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.output_head = MusicOutputHead(
            representation=representation,
            d_model=d_model,
            embedder=self.embedder,
            tie_weights=tie_weights,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        text_out: TextEncoderOutput,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        x = self.embedder(input_ids)
        for layer in self.layers:
            x = layer(x, text_out.cond_vec, text_out.token_states, text_out.token_mask)

        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = x.mean(dim=1)
        music_proj = F.normalize(self.music_pool_proj(pooled), dim=-1)
        return self.output_head(x), music_proj
