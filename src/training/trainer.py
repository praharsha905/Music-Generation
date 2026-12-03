"""Mixed-precision trainer with CFG dropout, scheduled sampling, and early stopping."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import MusicTextDataset, collate_music_batch
from src.models.factory import build_model, count_parameters
from src.training.losses import (
    compute_contrastive_loss,
    compute_multitask_attr_loss,
    compute_music_loss,
)
from src.utils import get_device, set_seed


def _sample_scheduled_inputs(
    input_ids: torch.Tensor,
    logits: dict[str, torch.Tensor],
    representation: str,
    prob: float,
) -> torch.Tensor:
    """Replace a fraction of teacher-forced steps with model argmax predictions."""
    if prob <= 0.0 or input_ids.shape[1] < 4:
        return input_ids
    bsz, seq_len = input_ids.shape[:2]
    replace_mask = torch.rand((bsz, seq_len - 1), device=input_ids.device) < prob
    if not replace_mask.any():
        return input_ids

    out = input_ids.clone()
    if representation == "flat":
        preds = logits["flat"][:, :-1].argmax(dim=-1)
        out[:, 1:][replace_mask] = preds[replace_mask]
    else:
        slots = [logits[name][:, :-1].argmax(dim=-1) for name in ("event_type", "pos_tempo", "track", "pitch", "duration", "velocity")]
        pred_compound = torch.stack(slots, dim=-1)
        out[:, 1:][replace_mask] = pred_compound[replace_mask]
    return out


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    representation = str(cfg["model"]["representation"])
    total_loss = 0.0
    total_acc = 0.0
    total_pitch_acc = 0.0
    n_batches = 0

    for batch in loader:
        inputs = batch["input_ids"].to(device)
        targets = batch["target_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        prompts = batch["prompts"]

        logits, _, _ = model(inputs, prompts, attention_mask=attn_mask, drop_mask=None)
        loss, metrics = compute_music_loss(
            logits,
            targets,
            attn_mask,
            representation=representation,
            label_smoothing=0.0,
        )
        total_loss += float(loss.item())
        total_acc += metrics.get("token_acc", 0.0)
        total_pitch_acc += metrics.get("pitch_acc", metrics.get("token_acc", 0.0))
        n_batches += 1

    mean_loss = total_loss / max(1, n_batches)
    return {
        "val_loss": mean_loss,
        "val_ppl": float(math.exp(min(20.0, mean_loss))),
        "val_token_acc": total_acc / max(1, n_batches),
        "val_pitch_acc": total_pitch_acc / max(1, n_batches),
    }


def train_experiment(
    cfg: dict[str, Any],
    out_dir: str | Path,
    allow_offline_nlp_fallback: bool = True,
) -> dict[str, Any]:
    """Run full training loop and save best checkpoint + training history."""
    set_seed(int(cfg.get("seed", 42)))
    device = get_device()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]
    representation = str(cfg["model"]["representation"])

    train_ds = MusicTextDataset(
        processed_dir=data_cfg["processed_dir"],
        split="train",
        representation=representation,
        max_seq_len=int(data_cfg["max_seq_len"]),
        stride=int(data_cfg["stride"]),
        transpose_augment=bool(data_cfg.get("transpose_augment", True)),
        transpose_range=tuple(data_cfg.get("transpose_range", [-5, 6])),
        seed=int(cfg.get("seed", 42)),
    )
    val_ds = MusicTextDataset(
        processed_dir=data_cfg["processed_dir"],
        split="val",
        representation=representation,
        max_seq_len=int(data_cfg["max_seq_len"]),
        stride=int(data_cfg["stride"]),
        transpose_augment=False,
        seed=int(cfg.get("seed", 42)),
    )

    batch_size = int(tr_cfg["batch_size"])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_music_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_music_batch,
        drop_last=False,
    )

    model = build_model(cfg, allow_offline_nlp_fallback=allow_offline_nlp_fallback).to(device)
    param_info = count_parameters(model)

    # Differential learning rate for pretrained NLP backbone vs music decoder
    nlp_backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "nlp_encoder.backbone" in name:
            nlp_backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = [{"params": other_params, "lr": float(tr_cfg["lr"])}]
    if nlp_backbone_params:
        param_groups.append({"params": nlp_backbone_params, "lr": float(tr_cfg.get("nlp_lr", 2e-5))})

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=float(tr_cfg.get("weight_decay", 0.01)),
    )

    epochs = int(tr_cfg["epochs"])
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(tr_cfg.get("warmup_epochs", 2)) * len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = bool(tr_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience_counter = 0
    patience = int(tr_cfg.get("patience", 7))
    cfg_drop_prob = float(tr_cfg.get("cfg_drop_prob", 0.0))
    ss_max = float(tr_cfg.get("scheduled_sampling_max", 0.0))
    use_multitask = bool(cfg["nlp"].get("use_multitask_attr", False))
    use_contrastive = bool(cfg["nlp"].get("use_contrastive", False))

    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        ss_prob = ss_max * max(0.0, (epoch - 0.5 * epochs) / max(1.0, 0.5 * epochs))

        for batch in train_loader:
            inputs = batch["input_ids"].to(device)
            targets = batch["target_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            prompts = batch["prompts"]
            attr_targets = batch["attr_targets"]

            bsz = inputs.shape[0]
            drop_mask = (
                torch.rand(bsz, device=device) < cfg_drop_prob
                if cfg_drop_prob > 0.0
                else torch.zeros(bsz, dtype=torch.bool, device=device)
            )
            active_mask = ~drop_mask

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, text_out, music_proj = model(
                    inputs,
                    prompts,
                    attention_mask=attn_mask,
                    drop_mask=drop_mask,
                )
                if ss_prob > 0.0:
                    mixed_inputs = _sample_scheduled_inputs(inputs, logits, representation, ss_prob)
                    logits, music_proj = model.decode_music(mixed_inputs, text_out, attention_mask=attn_mask)

                loss, _ = compute_music_loss(
                    logits,
                    targets,
                    attn_mask,
                    representation=representation,
                    label_smoothing=float(tr_cfg.get("label_smoothing", 0.1)),
                )
                if use_multitask:
                    loss = loss + float(tr_cfg.get("attr_loss_weight", 0.25)) * compute_multitask_attr_loss(
                        text_out.attr_logits, attr_targets, active_mask
                    )
                if use_contrastive:
                    loss = loss + float(tr_cfg.get("contrastive_loss_weight", 0.15)) * compute_contrastive_loss(
                        text_out.contrastive_proj, music_proj, active_mask
                    )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += float(loss.item())
            n_batches += 1

        val_metrics = evaluate_epoch(model, val_loader, cfg, device) if len(val_loader) > 0 else {
            "val_loss": ep_loss / max(1, n_batches),
            "val_ppl": 1.0,
            "val_token_acc": 0.0,
            "val_pitch_acc": 0.0,
        }
        row = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, n_batches),
            **val_metrics,
        }
        history.append(row)

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            patience_counter = 0
            torch.save(
                {
                    "config": cfg,
                    "model_state_dict": model.state_dict(),
                    "param_info": param_info,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                out_path / "best.pt",
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    elapsed_sec = time.perf_counter() - start_time
    summary = {
        "experiment_name": cfg["experiment_name"],
        "param_info": param_info,
        "best_val_loss": best_val_loss,
        "best_val_ppl": float(math.exp(min(20.0, best_val_loss))),
        "epochs_run": len(history),
        "train_time_sec": round(elapsed_sec, 2),
        "history": history,
    }
    with (out_path / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
