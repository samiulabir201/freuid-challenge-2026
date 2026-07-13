# FREUID Challenge 2026 — Technical Report

> Skeleton for the required PDF (organizers' template:
> https://freuid2026.microblink.com/reproducibility.html). Fill in, then export to
> `report/report.pdf`. Keep it short and reproducible.

**Team:** _____   **Repo:** _____ (commit SHA: _____)   **Kaggle submission(s):** _____

## 1. Summary

One paragraph: the problem (identity-document fraud detection, OOD-focused), our
approach (…), headline OOD-CV FREUID score, and public LB.

## 2. Problem framing

- Metric: FREUID = `1 - HM(1-AuDET, 1-APCER@1%BPCER)`, lower better.
- Key insight exploited: the score is **rank-invariant** → we optimize ranking and
  the strict 1%-BPCER tail rather than calibration.
- OOD setting: private test has 2 unseen document types + more recaptured examples.

## 3. Data & validation

- Dataset: FREUID (Microblink Fraud Lab), 77,189 files.
- Fields used: `label`, `is_digital`, `type` (`<country>/<doc>`).
- **Validation = leave-document-type-out / leave-country-out group CV**
  (`src/freuid/folds.py`) to approximate the unseen-type private set. Report per
  fold: n, positive rate, AuDET, APCER@1%BPCER, FREUID.
- Any external data used: _____ (with license + citation).

| Fold | n | pos rate | AuDET | APCER@1%BPCER | FREUID |
|------|---|----------|-------|---------------|--------|
| 0 | | | | | |
| … | | | | | |
| **mean** | | | | | |

## 4. Method

- Backbone: **DINOv3 ViT-L/16** (`timm/vit_large_patch16_dinov3.lvd1689m`),
  frozen trunk + **LoRA r=32 α=64** on every block Linear; adapters merged into
  the base weights before freezing (checkpoints load as a plain model).
- Head: multi-token — CLS ⊕ register-mean ⊕ patch-mean → LN → MLP → 1 logit.
- Input resolution: 512 (letterbox), 1024 patch tokens.
- Augmentation (the analog hole): **dual-view capture-consistency** — each image
  yields a born-digital view and a simulated print/screen **recapture** view
  (dot-screen halftone, moiré, WB shift, glare/shadow, chromatic aberration,
  JPEG) of the same geometric base — see `src/freuid/transforms.py`.
- Loss: focal (γ=2) + 0.5·pairwise RankNet (metric is rank-invariant) +
  0.1·MSE between the two views' logits (capture invariance). EMA 0.999.
- Ensembling / TTA: rank-average of the last 3 per-epoch merged-EMA checkpoints
  × {none, hflip} = 6 passes; measured throughput keeps 135k images well
  under the 6 h / A100 budget (single data pass, all models resident).

## 5. Results

- OOD-CV FREUID (mean / worst fold): _____.
- Public LB: _____ (note: partly private-contaminated — see PROBLEM.md).
- Ablations: augmentation on/off, backbone choice, resolution, loss.

## 6. Reproducibility

- Environment: `requirements.txt`; Docker image `docker/Dockerfile`.
- Train: `python -m freuid.train --config configs/<cfg>.yaml`.
- Inference (sandbox): `docker run --network none … -e VARIANT=plain`.
- Runtime on one A100 for full hidden test: _____ h (< 6h required).
- Submission ↔ command ↔ output checksum mapping:
  - Pick 1 — _____ — `docker run … -e VARIANT=plain` — sha256 _____
  - Pick 2 — _____ — `docker run … -e VARIANT=routed` — sha256 _____

## 7. External assets & citations

- Pretrained models: **DINOv3 ViT-L/16** — Siméoni et al., *DINOv3*,
  arXiv:2508.10104 (2025). Weights: https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m
  — **DINOv3 License** (Meta; redistribution of derivatives permitted with the
  license notice — included alongside the baked weights).
- Method evidence: NTIRE 2026 Robust Deepfake Detection report (arXiv:2604.24163,
  DINOv3-L + LoRA winner); Effort, ICML 2025 (full fine-tuning rank collapse);
  arXiv:2511.22471 (frozen DINOv3 low-frequency authenticity cues);
  ID-document attack/detection survey, arXiv:2607.01442.
- External datasets: none (augmentation is fully synthetic, `transforms.py`).

## 8. Limitations & ethics

Fraud detection is dual-use; the FREUID data is non-commercial research use only.
Note failure modes on document types/scripts under-represented even here.
