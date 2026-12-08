"""Training loop with resumable checkpoints (safe against Colab disconnects).

Files written to ``run_dir``:
    last.pt            everything needed to resume (model, optimizer, scheduler, scaler, RNG, history)
    best.pt            model weights + config + metrics at the best validation NLL per note
    history.json       per-epoch train/val metrics
    train_summary.json final summary (best epoch, metrics, parameter counts, timing)
    config.json        resolved config used for the run
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MusicTextDataset, collate, to_torch
from src.models.text_to_music import TextToMusic, compact_state_dict, count_parameters, load_compact_state_dict
from src.training.losses import attribute_loss, contrastive_loss, music_loss, nll_per_note
from src.utils import get_device, get_logger, save_json, seed_worker, set_seed


# --------------------------------------------------------------------------- helpers

def make_loader(ds: MusicTextDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=num_workers,
                      worker_init_fn=seed_worker, generator=g, drop_last=False,
                      persistent_workers=False, pin_memory=torch.cuda.is_available())


def build_optimizer(model: TextToMusic, tcfg: dict) -> torch.optim.Optimizer:
    """AdamW; pretrained text backbone gets ``nlp_lr``. No weight decay on biases, norms,
    embeddings, gates and learned null encodings."""
    backbone = getattr(model.text_encoder, "backbone", None)
    backbone_ids = {id(p) for p in backbone.parameters()} if backbone is not None else set()
    no_decay_ids = set()
    for m in model.modules():
        if isinstance(m, (torch.nn.Embedding, torch.nn.LayerNorm)):
            no_decay_ids.update(id(p) for p in m.parameters(recurse=False))
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        decay = p.ndim >= 2 and id(p) not in no_decay_ids and not leaf.startswith(("null", "gate", "type_emb"))
        groups.setdefault((id(p) in backbone_ids, decay), []).append(p)
    param_groups = []
    for (is_backbone, decay), params in groups.items():
        param_groups.append({
            "params": params,
            "lr": tcfg["nlp_lr"] if is_backbone else tcfg["lr"],
            "weight_decay": tcfg.get("weight_decay", 0.01) if decay else 0.0,
            "name": f"{'backbone' if is_backbone else 'model'}_{'decay' if decay else 'nodecay'}",
        })
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup: int, total: int, min_ratio: float):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# --------------------------------------------------------------------------- one step / evaluation

def compute_losses(model: TextToMusic, batch: dict, tcfg: dict, train: bool) -> tuple[torch.Tensor, dict]:
    out = model(batch)
    ml = music_loss(out["logits"], batch["target"], batch["mask"], model.representation,
                    tcfg.get("label_smoothing", 0.0) if train else 0.0)
    total = ml["loss"]
    logs = {k: v for k, v in ml.items() if k.startswith("slot_")}
    logs.update(music=ml["loss"].detach(), nll_sum=ml["nll_sum"], n_tokens=ml["n_tokens"], n_notes=ml["n_notes"])
    if "attr_logits" in out and tcfg.get("attr_weight", 0) > 0:
        al = attribute_loss(out["attr_logits"], batch["attr_targets"])
        total = total + tcfg["attr_weight"] * al["loss"]
        logs.update({f"attr_{k}": v.detach() for k, v in al.items()})
    if "z_text" in out and tcfg.get("contrastive_weight", 0) > 0 and out["z_text"].shape[0] > 1:
        cl = contrastive_loss(out["z_text"], out["z_music"], batch.get("window_attrs"), tcfg.get("temperature", 0.07))
        total = total + tcfg["contrastive_weight"] * cl
        logs["contrastive"] = cl.detach()
    logs["total"] = total.detach()
    return total, logs


@torch.no_grad()
def evaluate(model: TextToMusic, loader: DataLoader, tcfg: dict, device: str, amp: bool,
             max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    nll = notes = tokens = 0.0
    n_batches = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = to_torch(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            _, logs = compute_losses(model, batch, tcfg, train=False)
        nll += float(logs.pop("nll_sum"))
        notes += float(logs.pop("n_notes"))
        tokens += float(logs.pop("n_tokens"))
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n_batches += 1
    metrics = {k: v / max(1, n_batches) for k, v in sums.items()}
    metrics.update(nll_per_note(nll, notes))
    # Per-token values are only comparable within one representation (a CP-REMI+ "token" is a row
    # of up to 6 predictions), so model comparisons use NLL per note.
    metrics["nll_per_token"] = nll / max(1.0, tokens)
    return metrics


# --------------------------------------------------------------------------- main loop

def train(cfg: dict, run_dir: str | Path, resume: bool = True, device: str = "auto") -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"train.{run_dir.name}", run_dir / "train.log")
    tcfg, dcfg = cfg["train"], cfg["dataset"]
    device = get_device(device)
    amp = bool(tcfg.get("amp", True)) and device == "cuda"
    set_seed(cfg["seed"])
    save_json(cfg, run_dir / "config.json")

    processed = Path(cfg["paths"]["processed_dir"])
    rep = cfg["model"]["representation"]
    ds_args = dict(tokenizer=rep, max_seq_len=dcfg["max_seq_len"], max_window_bars=dcfg["max_window_bars"],
                   seed=cfg["seed"], p_mention=dcfg["p_mention"], transpose_range=tuple(dcfg["transpose_range"]))
    train_ds = MusicTextDataset(processed, "train", hop_bars=dcfg["train_hop_bars"], **ds_args)
    val_ds = MusicTextDataset(processed, "val", **ds_args)
    train_loader = make_loader(train_ds, tcfg["batch_size"], True, tcfg.get("num_workers", 0), cfg["seed"])
    val_loader = make_loader(val_ds, tcfg["batch_size"], False, tcfg.get("num_workers", 0), cfg["seed"])

    model = TextToMusic(cfg["model"]).to(device)
    params = count_parameters(model)
    optimizer = build_optimizer(model, tcfg)
    steps_per_epoch = len(train_loader) if tcfg.get("limit_train_batches") is None else min(len(train_loader), tcfg["limit_train_batches"])
    total_steps = tcfg["epochs"] * steps_per_epoch
    scheduler = warmup_cosine(optimizer, tcfg.get("warmup_steps", 500), total_steps, tcfg.get("min_lr_ratio", 0.05))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, best, bad_epochs, history, step = 0, float("inf"), 0, [], 0
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        load_compact_state_dict(model, ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        _set_rng_state(ck["rng"])
        start_epoch, best, bad_epochs, history, step = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"], ck["step"]
        log.info(f"resumed from epoch {ck['epoch']} (best val nll/note {best:.4f})")

    log.info(f"{cfg.get('name')} | device {device} amp {amp} | train windows {len(train_ds)} val {len(val_ds)} | "
             f"core params {params['core'] / 1e6:.2f}M trainable {params['trainable'] / 1e6:.2f}M")
    t_start = time.time()
    for epoch in range(start_epoch, tcfg["epochs"]):
        if bad_epochs >= tcfg.get("patience", 10**9):
            log.info("early stopping")
            break
        model.train()
        train_ds.set_epoch(epoch)
        sums: dict[str, float] = {}
        n = 0
        t0 = time.time()
        for i, batch in enumerate(train_loader):
            if tcfg.get("limit_train_batches") is not None and i >= tcfg["limit_train_batches"]:
                break
            batch = to_torch(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss, logs = compute_losses(model, batch, tcfg, train=True)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            for k in ("total", "music", "contrastive", "attr_loss"):
                if k in logs:
                    sums[k] = sums.get(k, 0.0) + float(logs[k])
            n += 1
            if step % tcfg.get("log_every", 50) == 0:
                log.info(f"epoch {epoch} step {step} loss {float(logs['total']):.4f} music {float(logs['music']):.4f} "
                         f"grad {float(gnorm):.2f} lr {max(scheduler.get_last_lr()):.2e}")  # music-model LR (largest group)
        train_metrics = {f"train_{k}": v / max(1, n) for k, v in sums.items()}
        val = evaluate(model, val_loader, tcfg, device, amp, tcfg.get("limit_val_batches"))
        record = {"epoch": epoch, "step": step, "epoch_seconds": round(time.time() - t0, 1), **train_metrics,
                  **{f"val_{k}": v for k, v in val.items()}}
        history.append(record)

        improved = val["nll_per_note"] < best - 1e-4
        if improved:
            best, bad_epochs = val["nll_per_note"], 0
            _atomic_save({"model": compact_state_dict(model), "config": cfg, "epoch": epoch, "val": val,
                          "thresholds": train_ds.thresholds.to_dict()}, best_path)
        else:
            bad_epochs += 1
        _atomic_save({"model": compact_state_dict(model), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": _rng_state(),
                      "epoch": epoch, "best": best, "bad_epochs": bad_epochs, "history": history, "step": step,
                      "config": cfg}, last_path)
        save_json(history, run_dir / "history.json")
        log.info(f"epoch {epoch} done in {record['epoch_seconds']}s | train loss {train_metrics.get('train_total', float('nan')):.4f} | "
                 f"val nll/note {val['nll_per_note']:.4f} ({val['bits_per_note']:.3f} bits)"
                 f"{' *best*' if improved else ''}")

    best_record = min(history, key=lambda r: r["val_nll_per_note"]) if history else {}
    import os
    import platform

    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "platform": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else
                       "colab" if os.environ.get("COLAB_RELEASE_TAG") else platform.system().lower()}
    summary = {"name": cfg.get("name"), "completed": True, "environment": env,
               "best_epoch": best_record.get("epoch"), "best_val": best_record,
               "epochs_run": len(history), "params": params, "device": device,
               "train_seconds_this_session": round(time.time() - t_start, 1)}
    save_json(summary, run_dir / "train_summary.json")
    # A completed run only needs best.pt; last.pt (with optimizer state) is removed to save space.
    if not tcfg.get("keep_last", False) and last_path.exists():
        last_path.unlink()
    return summary
