"""Model: a timm backbone with a fraud head, LoRA adapters, and losses. [SOTA_V3]

SOTA recipe (July 2026 evidence):
- Backbone ``vit_large_patch16_dinov3.lvd1689m`` — DINOv3 ViT-L/16. The NTIRE
  2026 Robust Deepfake Detection challenge (arXiv:2604.24163) was won by
  DINOv3-L + LoRA; frozen DINOv3 carries low-frequency, capture-transferable
  authenticity cues (arXiv:2511.22471) — exactly the digital→recaptured axis.
- LoRA (r=32, alpha=64) on every Linear in the trunk, base weights frozen: full
  fine-tunes collapse OOD (Effort ICML'25; FREUID competitor reports).
- Multi-token head: CLS + register-mean + patch-mean (NTIRE winner's
  multi-aspect head) instead of CLS-only pooling.
- Pairwise rank loss: the FREUID metric is rank-invariant, so we optimize
  ordering directly on top of focal BCE.

After training, :func:`merge_lora_` folds adapters into the base weights so the
frozen checkpoint loads into a *plain* ``FraudModel`` (no LoRA code needed at
inference).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm

    _HAS_TIMM = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_TIMM = False


class LoRALinear(nn.Module):
    """``nn.Linear`` with a frozen base weight plus a trainable low-rank residual."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: int = 64, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        dev = base.weight.device  # follow the base (it may already be on GPU)
        self.lora_A = nn.Parameter(torch.zeros(self.r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # B stays zero → identity start
        self.lora_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B)
        return out + delta * self.scale

    def merged_linear(self) -> nn.Linear:
        """Plain Linear with W = W_base + scale * B @ A (adapter folded in)."""
        dev, dt = self.base.weight.device, self.base.weight.dtype
        lin = nn.Linear(
            self.base.in_features, self.base.out_features,
            bias=self.base.bias is not None, device=dev, dtype=dt,
        )
        with torch.no_grad():
            delta = (self.lora_B.to(torch.float32) @ self.lora_A.to(torch.float32)) * self.scale
            lin.weight.copy_(self.base.weight.to(torch.float32) + delta)
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def apply_lora_(root: nn.Module, r: int, alpha: int, dropout: float = 0.0) -> int:
    """Replace every ``nn.Linear`` under ``root`` with :class:`LoRALinear`, in place.

    Matching *all* Linears (rather than name patterns like ``qkv``/``fc1``) keeps
    this robust to timm's internal block naming across model families.
    """
    n = 0
    for name, module in list(root.named_children()):
        if isinstance(module, nn.Linear):
            setattr(root, name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
            n += 1
        else:
            n += apply_lora_(module, r, alpha, dropout)
    return n


def merge_lora_(root: nn.Module) -> int:
    """Fold every LoRALinear back into a plain Linear, in place. Returns count."""
    n = 0
    for name, module in list(root.named_children()):
        if isinstance(module, LoRALinear):
            setattr(root, name, module.merged_linear())
            n += 1
        else:
            n += merge_lora_(module)
    return n


class FraudModel(nn.Module):
    """Backbone → (multi-token | pooled) features → dropout MLP → single logit."""

    def __init__(
        self,
        backbone: str = "vit_large_patch16_dinov3.lvd1689m",
        pretrained: bool = True,
        drop_rate: float = 0.1,
        drop_path_rate: float = 0.0,
        image_size: int | None = None,
        head_type: str = "multitoken",
    ):
        super().__init__()
        if not _HAS_TIMM:
            raise ImportError("timm is required for FraudModel")
        self.head_type = head_type

        # DINO-family checkpoints use final `norm` + CLS token; `global_pool="avg"`
        # would build `fc_norm` instead → state_dict key mismatch.
        name = backbone.lower()
        global_pool = "token" if ("dinov2" in name or "dinov3" in name or "dino" in name) else "avg"

        kwargs = dict(
            pretrained=pretrained,
            num_classes=0,          # remove classifier → feature extractor
            global_pool=global_pool,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
        if image_size is not None:
            # ViTs need img_size to set up positional embeddings / RoPE grids.
            kwargs["img_size"] = image_size
        try:
            self.backbone = timm.create_model(backbone, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            self.backbone = timm.create_model(backbone, **kwargs)

        feat_dim = self.backbone.num_features
        if head_type == "multitoken":
            in_dim = feat_dim * 3  # CLS ⊕ register-mean ⊕ patch-mean
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(drop_rate),
                nn.Linear(in_dim, 512),
                nn.GELU(),
                nn.Dropout(drop_rate),
                nn.Linear(512, 1),
            )
        elif head_type == "linear":
            self.head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(drop_rate),
                nn.Linear(feat_dim, 1),
            )
        else:
            raise ValueError(f"unknown head_type {head_type!r}")

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_type != "multitoken":
            return self.backbone(x)
        toks = self.backbone.forward_features(x)
        if toks.ndim == 4:  # CNN map (B,C,H,W) fallback
            v = toks.mean(dim=(2, 3))
            return torch.cat([v, v, v], dim=-1)
        prefix = int(getattr(self.backbone, "num_prefix_tokens", 1) or 1)
        cls = toks[:, 0]
        regs = toks[:, 1:prefix].mean(dim=1) if prefix > 1 else cls
        patch = toks[:, prefix:].mean(dim=1)
        return torch.cat([cls, regs, patch], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._features(x)).squeeze(-1)  # (B,) logits

    def freeze_backbone_(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def param_groups(self, base_lr: float, backbone_lr_mult: float = 0.1):
        """Trainable-only param groups: trunk (LoRA adapters) vs fresh head."""
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        hd = [p for p in self.head.parameters() if p.requires_grad]
        groups = []
        if bb:
            groups.append({"params": bb, "lr": base_lr * backbone_lr_mult})
        if hd:
            groups.append({"params": hd, "lr": base_lr})
        if not groups:
            raise ValueError("no trainable parameters")
        return groups


class FocalBCELoss(nn.Module):
    """Focal loss on logits — down-weights easy examples, focuses on the hard
    tail that the APCER@1%BPCER operating point depends on."""

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.ls = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.ls > 0:
            targets = targets * (1 - self.ls) + 0.5 * self.ls
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * (1 - p_t).pow(self.gamma)
        return loss.mean()


def pairwise_rank_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """RankNet-style AUC surrogate over in-batch (attack, bona-fide) pairs.

    The FREUID score depends only on score *ordering*; this pushes every attack
    above every bona-fide directly. Returns 0 when a batch is single-class.
    """
    pos = logits[targets > 0.5]
    neg = logits[targets <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())
    diff = pos[:, None] - neg[None, :]
    return F.softplus(-diff).mean()


def build_loss(cfg) -> nn.Module:
    if cfg.loss == "focal":
        return FocalBCELoss(cfg.focal_gamma, cfg.label_smoothing)
    if cfg.loss == "bce":
        if cfg.label_smoothing > 0:
            ls = cfg.label_smoothing

            def _bce(logits, targets):
                t = targets * (1 - ls) + 0.5 * ls
                return F.binary_cross_entropy_with_logits(logits, t)

            return _Fn(_bce)
        return _Fn(F.binary_cross_entropy_with_logits)
    raise ValueError(f"unknown loss {cfg.loss!r}")


class _Fn(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, logits, targets):
        return self.fn(logits, targets)
