# The FREUID Challenge 2026 (IJCAI-ECAI 2026, Bremen) — Problem Statement

> Verbatim competition brief + organizer clarifications, kept for reference.
> Source: Kaggle competition `the-freuid-challenge-2026-ijcai-ecai`.

## Overview

Identity document fraud is changing quickly. Modern attackers can combine
high-quality document templates, generative AI editing tools, physical
print-and-capture workflows, and presentation attacks to create forgeries that do
not look like the simple digital manipulations found in many existing benchmarks.

The FREUID Challenge 2026 asks participants to detect fraudulent identity
documents in this more realistic threat setting. The competition is based on the
**FREUID dataset**, a proprietary collection of high-fidelity bona-fide and
fraudulent documents contributed by the **Microblink Fraud Lab**. The dataset is
designed to expose failure modes that are often hidden by saturated metrics on
purely digital datasets.

Top-performing teams will be invited to present their methods at **IJCAI-ECAI 2026
in Bremen, Germany**.

## The task

For each identity document image in the test set, submit a single real-valued
score representing the probability/confidence that the document is fraudulent.
Higher score = higher likelihood of fraud.

- label `0` = bona-fide / genuine document
- label `1` = attack / fraudulent document  ← **positive class**

Fraud examples include:

- **physical manipulations** on printed and captured document substrates;
- **GenAI-driven multimodal edits** created with accessible text-and-image tools;
- **print-and-capture forgeries** that close the "analog hole" and suppress many
  fragile digital artifacts;
- combinations of physical, digital and recapture effects that require detecting
  **semantic, structural and physical inconsistencies** rather than only
  pixel-level signatures.

The dataset deliberately includes under-represented document types, scripts,
layouts and languages. Strong solutions should **generalize across document
domains** rather than overfit to a narrow set of visual artifacts.

## Why this matters — three open problems

1. **Cross-domain generalization** — accuracy on under-represented document types
   and layouts.
2. **Physical vs. digital artifacts** — beyond GenAI pixel noise toward semantic,
   structural and physical inconsistencies.
3. **Anti-fragility in vision models** — detectors that adapt to evolving fraud
   strategies instead of memorizing known attack traces.

## Evaluation — the FREUID Score (lower is better, bounded [0,1])

Combines two components (both in `[0,1]`, lower better):

- **AuDET** — Area under the Detection Error Trade-off curve (`= 1 - AUROC` with
  attack as positive). Global ranking quality across all thresholds.
- **APCER @ 1% BPCER** — Attack Presentation Classification Error Rate at a fixed
  1% Bona-fide Presentation Classification Error Rate. Strict false-alarm
  operating point.

```
g_audet = 1 - AuDET
g_apcer = 1 - APCER@1%BPCER
FREUID  = 1 - 2 * g_audet * g_apcer / (g_audet + g_apcer)   # 1 - harmonic mean
```

Failure on *either* component drives the score to 1.0. A model good on the overall
curve but bad at 1% BPCER is heavily penalized.

> **Key mathematical property:** both AuDET and APCER@1%BPCER are computed from the
> DET curve derived from the *ranking* of scores on the eval set. The FREUID score
> is therefore **invariant to any monotonic transformation of the scores.**
> Calibration to `[0,1]` is a *format* requirement only — it does not change your
> score. Optimize **ranking quality**, especially separation at the strict
> 1%-BPCER tail. See `src/freuid/metric.py`.

## Submission format

```
id,label
000001,0.0123
000002,0.8741
```

- Row `id` = image filename without extension.
- `label` = fraud score, higher = more fraudulent.
- Scores should be in `[0,1]`.
- You must submit a full file for **all 142,818 test ids** (see below).

## Data

> **Verified against the actual zip** (`the-freuid-challenge-2026-ijcai-ecai.zip`),
> which differs from the brief below:
> - labels file is **`train_labels.csv`** (not `train.csv`); test images are in
>   **`public_test/`** and there is **no `test.csv`**;
> - image folders are **double-nested** in the zip (`train/train/…`) —
>   `scripts/prepare_data.py` flattens them;
> - **`is_digital` is boolean `True`/`False`** (True = fully digital), not `1`/`0`;
> - train has **only 5 types** (EGYPT/DL, GUINEA/DL, BENIN/DL, MOZAMBIQUE/DL,
>   MAURITIUS/ID) and is **99.97% fully-digital** (only 20/69,352 recaptured);
> - train label balance: 40,005 bona-fide / 29,347 fraud.

- `train/` — training images.
- `test/` — public test images (~7,821). Private images released later.
- `train.csv` — `id,image_path,label,is_digital,type`
  - `label`: 0 bona-fide / 1 fraud
  - `is_digital`: 1 fully digital / 0 recaptured (printed + captured)
  - `type`: `<country>/<document-type>`, e.g. `USA/DL`, `SWITZERLAND/ID`
- `test.csv` — `id,image_path`
- `sample_submission.csv` — required format; lists **all 142,818 ids** (public +
  private).

Stats: **77,189 files, 17.58 GB**, jpeg + csv. Non-commercial research use only;
no redistribution.

## Public vs. private leaderboard — OOD by design

- Public LB = a public validation subset (~7,821 rows) of hidden test labels.
- **Private test = ~134,997 images.** Final ranking is on the private held-out set.
- **The private test set contains TWO document types NOT present in train or public
  test.** Deliberate OOD evaluation to punish template/generator memorization.
- Private/public splits emphasize **non-synthetic, captured (recaptured)** examples.
  Expect the final eval to reward robustness to real capture pipelines,
  print-and-capture, lighting/imaging variation.

### Workflow for the private set (organizer-confirmed)

- For now, submit **dummy scores** for the private ids (they don't affect public
  LB). Fill from `sample_submission.csv`.
- When private images are released (~2 days before deadline), download them,
  compute real predictions with your **frozen** model, and re-submit the full file.
- Participants generate final predictions themselves; organizers reproduce via the
  submitted package.

### ⚠️ Public LB quirk (organizer-confirmed)

Kaggle passes the **whole** submission file to the custom metric, so changing
private-row scores *can* move the public score. To keep public LB comparisons
meaningful: **keep private-row predictions fixed between submissions** and treat
the public LB as an approximate progress indicator only.

## External data & models

Publicly available external data and pre-trained models are **allowed** if their
licenses permit and all sources are cited in the report. Proprietary/private data
not accessible to other participants is **not** allowed.

## Reproducibility requirements (prize-eligible teams)

Must submit:

1. Prediction files via Kaggle.
2. **Source code** (train + inference) under an **OSI-approved open-source license**
   in a **public git repo**.
3. A short **technical report (PDF)**.
4. A **runnable Docker container** organizers execute in a **no-network sandbox**.

Docker sandbox contract:

- Organizers mount flat test images at `/data/` (no CSV inside).
- Entrypoint writes `/submissions/submission.csv` with header `id,label`.
- Constraints: `--network none`; **all weights baked into the image**; no writes
  outside `/submissions/`.
- **Inference must finish within 6 hours on a single A100** for the full hidden
  test set. Avoid excessive ensembles / TTA / heavy post-processing.

Templates: https://freuid2026.microblink.com/reproducibility.html

## Code freeze — July 13, 2026

Training code, model weights, and inference pipeline must already live in a public
repo by the freeze. Organizers audit git history after private-test release.

- **Allowed after freeze:** run inference on private images with the *same*
  weights; update private-row predictions in the Kaggle CSV; adjust docs, Docker
  packaging, inference orchestration (weights unchanged).
- **Not allowed after freeze:** new training/fine-tuning; weight/architecture/
  checkpoint/hyperparameter changes; self-/unsupervised updates using any test
  images; swapping checkpoints.

Two final Kaggle picks that differ only by a documented inference-time flag (e.g.
`-e VARIANT=routed` vs `plain`) from the same frozen commit + weights may share one
Docker image / reproducibility package. The package must reproduce the ranking
submission (the better of the two picks), with a documented
submission ↔ command ↔ checksum mapping.
