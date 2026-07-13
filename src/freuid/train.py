"""Training entrypoint. [SOTA_V3]

    python -m freuid.train --config configs/sota_dinov3_lora.yaml

Everything about a run is derived from the YAML config so the exact commit +
config reproduce the weights (organizers audit git history). The resolved config
is copied next to the checkpoint.

SOTA path (one-shot freeze run): frozen DINOv3 trunk + LoRA adapters, dual-view
capture-consistency batches, focal + pairwise-rank loss, EMA. After every epoch
the EMA weights are LoRA-merged and saved as ``ep{N}.pt`` — inference
rank-averages the last K of them (self-ensemble from a single run), so no epoch
selection decision is ever needed.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import FreuidDataset, load_train_val
from .metric import freuid_components
from .model import FraudModel, apply_lora_, build_loss, merge_lora_, pairwise_rank_loss
from .transforms import (
    build_eval_transform,
    build_paired_train_transform,
    build_train_transform,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, labels = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit = model(x)
        scores.append(torch.sigmoid(logit).float().cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(scores), np.concatenate(labels)


def _save_merged(eval_model: FraudModel, cfg: Config, comp: dict, epoch: int, path: Path):
    """Snapshot EMA weights with LoRA folded in → loads into a *plain* FraudModel."""
    snap = copy.deepcopy(eval_model).float().cpu()
    n_merged = merge_lora_(snap)
    payload = {
        "model": snap.state_dict(),
        "cfg": cfg.to_dict(),
        "freuid": float(comp["freuid"]),
        "audet": float(comp["audet"]),
        "apcer@1%bpcer": float(comp["apcer@1%bpcer"]),
        "epoch": epoch,
        "lora_merged": n_merged,
    }
    torch.save(payload, path)
    return payload


def train(cfg: Config) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(cfg.out_dir) / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")

    train_df, val_df = load_train_val(
        cfg.train_csv, cfg.folds_csv, cfg.val_fold, cfg.id_col,
        train_on_all=cfg.train_on_all,
    )
    mode = "ALL+monitor" if cfg.train_on_all else "OOD-holdout"
    print(
        f"train={len(train_df)}  val={len(val_df)}  "
        f"(fold {cfg.val_fold}, mode={mode})"
    )

    if cfg.paired_views:
        train_tf = build_paired_train_transform(cfg.image_size, cfg.aug_strength)
    else:
        train_tf = build_train_transform(cfg.image_size, cfg.aug_strength, cfg.aug_capture)
    eval_tf = build_eval_transform(cfg.image_size)

    train_ds = FreuidDataset(
        train_df, cfg.data_root, train_tf, cfg.path_col, cfg.id_col, cfg.label_col
    )
    val_ds = FreuidDataset(
        val_df, cfg.data_root, eval_tf, cfg.path_col, cfg.id_col, cfg.label_col
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(cfg.batch_size, 32), shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )

    model = FraudModel(
        cfg.backbone, cfg.pretrained, cfg.drop_rate, cfg.drop_path_rate,
        cfg.image_size, cfg.head_type,
    ).to(device)
    if cfg.freeze_backbone:
        model.freeze_backbone_()
    if cfg.lora_r > 0:
        n = apply_lora_(model.backbone, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
        model.to(device)  # make sure fresh LoRA params live with the trunk
        print(f"LoRA: wrapped {n} Linear layers (r={cfg.lora_r}, alpha={cfg.lora_alpha})")
    if cfg.grad_ckpt:
        try:
            model.backbone.set_grad_checkpointing()
            print("gradient checkpointing ON")
        except Exception as e:  # pragma: no cover
            print(f"grad_ckpt unavailable: {e}")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train/1e6:.1f}M / {n_total/1e6:.1f}M")

    loss_fn = build_loss(cfg)
    optim = torch.optim.AdamW(
        model.param_groups(cfg.lr, cfg.backbone_lr_mult), weight_decay=cfg.weight_decay
    )
    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=[g["lr"] for g in optim.param_groups],
        total_steps=total_steps, pct_start=min(0.5, warmup_steps / max(1, total_steps)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    ema = copy.deepcopy(model) if cfg.ema_decay > 0 else None

    best = float("inf")
    best_path = out_dir / "best.pt"
    # train_on_all: val overlaps train → monitor only, freeze = last epoch.
    select_by_val = not cfg.train_on_all
    for epoch in range(cfg.epochs):
        model.train()
        optim.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            paired = x.ndim == 5  # (B, 2, 3, H, W) dual-view
            if paired:
                b, v = x.shape[0], x.shape[1]
                x = x.flatten(0, 1)
                y_flat = y.repeat_interleave(v)
            else:
                y_flat = y
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                logit = model(x)
                loss = loss_fn(logit, y_flat)
                if cfg.rank_weight > 0:
                    loss = loss + cfg.rank_weight * pairwise_rank_loss(logit, y_flat)
                if paired and cfg.cons_weight > 0:
                    lv = logit.view(b, v)
                    # capture-consistency: score must not move when the same
                    # document goes through the simulated recapture pipeline
                    loss = loss + cfg.cons_weight * F.mse_loss(lv[:, 0], lv[:, 1])
                loss = loss / cfg.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % cfg.grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                if ema is not None:
                    _ema_update(ema, model, cfg.ema_decay)
            pbar.set_postfix(loss=float(loss.detach()) * cfg.grad_accum)

        eval_model = ema if ema is not None else model
        s, l = evaluate(eval_model, val_loader, device)
        comp = freuid_components(l, s)
        tag = "monitor(contaminated)" if cfg.train_on_all else "OOD"
        print(
            f"[epoch {epoch}] {tag} FREUID={comp['freuid']:.4f}  "
            f"AuDET={comp['audet']:.4f}  APCER@1%={comp['apcer@1%bpcer']:.4f}"
        )
        payload = _save_merged(eval_model, cfg, comp, epoch, out_dir / f"ep{epoch}.pt")
        if select_by_val and comp["freuid"] < best:
            best = comp["freuid"]
            torch.save(payload, best_path)
            print(f"  -> new best FREUID={best:.4f} saved to {best_path}")
        elif not select_by_val:
            torch.save(payload, best_path)
            print(f"  -> freeze candidate (last) epoch={epoch} -> {best_path}")

    if select_by_val:
        print(f"Done. Best OOD FREUID={best:.4f}  weights={best_path}")
    else:
        print(
            f"Done. Freeze weights={best_path} (last epoch) + per-epoch ep*.pt "
            f"for the rank-average self-ensemble (ensemble_last_k={cfg.ensemble_last_k})"
        )
    return best_path


@torch.no_grad()
def _ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm, alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--val-fold", type=int, default=None, help="override cfg.val_fold")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.val_fold is not None:
        cfg.val_fold = args.val_fold
        cfg.exp_name = f"{cfg.exp_name}_fold{args.val_fold}"
    train(cfg)


if __name__ == "__main__":
    main()
