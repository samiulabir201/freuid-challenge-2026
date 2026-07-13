"""Experiment configuration: a plain dataclass loaded from / dumped to YAML. [SOTA_V3]

Keep every run reproducible — each experiment gets one YAML in ``configs/`` and
the resolved config is saved next to the weights. See ``configs/baseline.yaml``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # --- data ---
    data_root: str = "data/raw"
    train_csv: str = "data/raw/train_labels.csv"   # real filename (not train.csv)
    folds_csv: str = "data/folds.csv"
    val_fold: int = 0                       # which OOD fold is held out for validation
    train_on_all: bool = False              # train on all folds; val_fold only monitors
    image_size: int = 518                   # documents carry fine cues (512 for /16 ViTs)
    id_col: str = "id"
    path_col: str = "image_path"
    label_col: str = "label"

    # --- model ---
    backbone: str = "vit_large_patch14_dinov2.lvd142m"   # timm model name
    pretrained: bool = True
    drop_rate: float = 0.1
    drop_path_rate: float = 0.1
    head_type: str = "linear"               # "linear" | "multitoken" (CLS⊕reg⊕patch)

    # --- LoRA / freezing (SOTA: frozen trunk + LoRA r=32; full FT collapses OOD) ---
    lora_r: int = 0                         # 0 disables LoRA
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    freeze_backbone: bool = False           # freeze base trunk weights

    # --- optim ---
    epochs: int = 8
    batch_size: int = 24
    grad_accum: int = 1
    lr: float = 5e-5
    backbone_lr_mult: float = 0.1           # trunk LR multiplier (1.0 for LoRA adapters)
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    loss: str = "focal"                     # "bce" | "focal"
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    ema_decay: float = 0.999                # 0 disables EMA

    # --- SOTA loss extras (metric is rank-invariant → optimize ordering) ---
    rank_weight: float = 0.0                # weight of pairwise RankNet AUC surrogate
    cons_weight: float = 0.0                # weight of dual-view score-consistency MSE
    paired_views: bool = False              # dual-view capture-consistency training

    # --- augmentation (see transforms.py; non-AGPL CaptureAug M1/M2) ---
    aug_capture: bool = True                # simulate print-and-capture pipeline
    aug_strength: float = 0.55

    # --- runtime ---
    num_workers: int = 8
    amp: bool = True
    seed: int = 2026
    out_dir: str = "outputs"
    exp_name: str = "baseline"
    grad_ckpt: bool = False                 # gradient checkpointing (only if OOM)

    # --- inference ---
    tta: list[str] = field(default_factory=lambda: ["none"])  # e.g. ["none","hflip"]
    ensemble_last_k: int = 1                # rank-average the last K epoch checkpoints

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
