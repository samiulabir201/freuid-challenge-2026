# CLAUDE.md — FREUID Challenge 2026 operating model

This is a **real, unconstrained Kaggle/research project.** Any tooling is allowed —
do not invent limits the competition doesn't impose. You may:

- `pip install` anything; download public pretrained weights / datasets;
- use multiple files, a proper Python package, notebooks, and scripts;
- train real models over many epochs on the full 17.58 GB dataset;
- build a Docker image, ensembles, TTA (within the runtime budget), etc.

The only constraints are the **competition's own rules** (below).

## What this project is

Binary **identity-document fraud detection**. For each test image output a
real-valued fraud score (higher = more likely fraudulent). See `PROBLEM.md` for
the full brief and organizer clarifications.

- **label 1 = attack/fraud (positive)**, label 0 = bona-fide/genuine.
- Metric: **FREUID Score** (`src/freuid/metric.py`), **lower is better**,
  `= 1 - HM(1-AuDET, 1-APCER@1%BPCER)`.

## The five facts that should drive every decision

1. **Score is rank-invariant.** AuDET (`=1-AUROC`) and APCER@1%BPCER both come
   from the DET curve, which depends only on score *ordering*. Any monotonic
   transform leaves the score unchanged → **optimize ranking, not calibration.**
   Squeeze to `[0,1]` only to satisfy the submission format.
2. **The strict tail dominates.** APCER@1%BPCER is half the metric and is set by
   the hardest 1% of bona-fide (the ones scored most fraud-like). Reducing
   false alarms on *genuine-but-suspicious* docs matters as much as raw AUROC.
3. **Private test is OOD by design — on TWO axes.**
   - *Domain axis:* train has **only 5 document types** (EGYPT/DL, GUINEA/DL,
     BENIN/DL, MOZAMBIQUE/DL, MAURITIUS/ID). Private adds **2 unseen types**. So
     since each type is its own country here, `group-type == group-country` and
     the honest validation is **5-fold leave-one-country-out** (`src/freuid/folds.py`).
   - *Capture axis (the big one):* train is **99.97% fully-digital** (only 20 of
     69,352 rows are recaptured), yet private **emphasizes recaptured
     (print-and-capture)** documents. You must generalize digital → recaptured with
     almost no real recaptured training data.
   Do NOT overfit to templates, countries, or generator artifacts; a random split
   badly overestimates real performance.
4. **Public LB is noisy and partly private-contaminated.** Kaggle feeds the whole
   file to the metric, so private dummy rows leak into the public score. **Trust
   your OOD CV over the public LB.** Keep dummy rows fixed between submissions.
5. **Frozen after July 13, 2026 + 6h/A100 inference cap.** Weights must live in a
   public repo by the freeze; only inference may run afterward. Inference on the
   full hidden test (~135k images) must finish in **< 6 h on one A100** → budget
   ensembles/TTA accordingly (~5 img/s minimum; A100 has ample headroom for a
   small ensemble at moderate resolution).

## Data layout (real — verified against the zip)

Dataset zip: `E:\the-freuid-challenge-2026-ijcai-ecai.zip` (17.58 GB, 77,189 files).
Run `python scripts/prepare_data.py --zip <zip> --out data/raw` — it extracts AND
flattens the zip's **double-nested** image folders (`train/train/…` → `train/…`) so
that `data_root + image_path` resolves. Resulting layout:

```
data/raw/
├── train/<id>.jpeg              # 69,352 training images (.jpeg)
├── public_test/<id>.jpeg        # 7,821 public-test images
├── train_sample/<id>.jpeg       # 13 tiny sample images
├── train_labels.csv            # id,image_path,label,is_digital,type   ← NOT train.csv
├── train_sample_labels.csv
└── sample_submission.csv        # all 142,818 ids (public + private), header: id,label
```

Column notes: `label` ∈ {0,1} int; **`is_digital` is boolean `True`/`False`**
(True = fully digital, False = recaptured — the brief's "1/0" is wrong);
`type` = `<COUNTRY>/<DOC>`. There is **no `test.csv`** — inference reads the
`public_test/` folder directly (id = filename stem). `data/` is git-ignored.

> The `E:\sample_submission.csv` at the drive root is a STALE pre-reset file
> (`tvt` column, 14k rows). Ignore it; use the one inside the dataset zip.

## Repo layout

```
src/freuid/     metric.py, config.py, data.py, folds.py, transforms.py,
                model.py, train.py, infer.py
scripts/        prepare_data.py, build_submission.py, validate_submission.py
configs/        *.yaml experiment configs
docker/         Dockerfile + entrypoint.sh (no-network sandbox contract)
report/         technical report skeleton
tests/          test_metric.py
notebooks/      EDA
```

## Recommended approach (starting point, not dogma)

- **Backbone:** strong self-supervised ViT that transfers OOD — DINOv2/DINOv3
  ViT-L, EVA-02, or SigLIP — fine-tuned as a binary head. Self-supervised features
  generalize better to unseen document domains than ImageNet-supervised nets.
- **Resolution:** documents carry fine physical/print cues → train at high res
  (≥ 512, ideally multi-crop / tile) rather than 224.
- **Augmentation = the whole game.** Simulate the capture pipeline so the model
  learns physical/semantic inconsistencies, not JPEG fingerprints: JPEG
  recompression, downscale-upscale, moiré/print-screen, glare/shadow, perspective
  warp, color/white-balance shift, mild blur. See `src/freuid/transforms.py`.
- **Class balance / hard-tail focus:** the metric cares about the 1%-BPCER tail →
  consider a loss that emphasizes hard bona-fide (e.g. focal, or margin/rank loss),
  and threshold analysis on OOD folds.
- **Validation:** group K-fold by `type` (and a held-out leave-country-out fold) to
  approximate the unseen-type private setting. Report AuDET, APCER@1%BPCER, FREUID
  per fold.
- **Ensembling:** average *ranks* (or probabilities) of a few diverse backbones —
  but keep total inference < 6h/A100.

## Working conventions

- Keep training reproducible: seed everything, log configs, save weights + the
  exact commit. Organizers audit git history.
- Every experiment: write a config in `configs/`, save metrics + weights, note the
  OOD-CV FREUID score. Prefer CV over public LB for model selection.
- License is **Apache-2.0** (OSI-approved, required for prize eligibility). Cite
  every pretrained model / external dataset in `report/report.md`.
- Put scratch/EDA artifacts in `notebooks/` or the scratchpad, not the repo root.

## ⭐ HARD RULE — CPU deliverable contract (added 2026-07-24; applies to EVERY Shipd project)

**Goal: deliver (1) a `solution.py` that runs on CPU end-to-end in under 90 minutes with 64 GB RAM, and
(2) the `submission.csv` it generates on the test set.** Non-negotiable characteristics:

1. **Robust modeling, CPU-only.** Either fine-tune a **CPU-compatible publicly-available pretrained
   Hugging Face base** OR train a model **from scratch** — whichever is robust for the task. If
   fine-tuning, the chosen public base MUST fit and complete within the CPU budget. No GPU/TPU.
2. **End-to-end on CPU.** ALL processing — data loading, preprocessing, feature extraction, training,
   inference, submission writing — happens inside `solution.py` on CPU. Only public non-gated pretrained
   HF bases may be downloaded for fine-tuning (subject to the ⛔ HARD PROHIBITIONS above); nothing else
   is fetched, no custom/uploaded weights.
3. **Valid submission.** `submission.csv` must exactly match the challenge's required columns, order,
   row count, id set, and value ranges. Build + unit-test the writer (and a local metric replica)
   against the training labels before trusting a score.
4. **Training scope for submission generation.** For the final submission, `solution.py` may **fine-tune
   / train on ALL of `train`** and then predict on `test`. Keep a leak-free / group-disjoint validation
   split during development for honest model selection.

**Operating directive: keep experimenting until the target score is reached.** If a submission is not
close to the target, **reframe the problem and re-design the architecture** — do not keep nudging a
design that is stuck. Iterate: measure on a leak-free local split, diagnose the weakest scored
component, change the approach, and repeat until the target is reliably beaten within the CPU budget.
