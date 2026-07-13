# FREUID Challenge 2026 — Identity Document Fraud Detection

Solution for **The FREUID Challenge 2026** (IJCAI-ECAI 2026, Bremen) — detecting
fraudulent identity documents (physical manipulations, GenAI edits, and
print-and-capture forgeries) under an out-of-distribution threat model.

- **Task:** binary fraud detection, per-image score (higher = more fraudulent).
- **Metric:** FREUID Score (lower is better) = `1 - HM(1-AuDET, 1-APCER@1%BPCER)`.
- **Full brief & rules:** [`PROBLEM.md`](PROBLEM.md).
- **How this repo is meant to be worked on:** [`CLAUDE.md`](CLAUDE.md).

## Quickstart

```bash
# 1. Environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Get the data (Kaggle zip → data/raw/, flattens the double-nested folders)
python scripts/prepare_data.py --zip "E:/the-freuid-challenge-2026-ijcai-ecai.zip" --out data/raw

# 3. Sanity-check the metric
pytest -q

# 4. Build OOD (leave-one-country-out) validation folds  (5 types → 5 folds)
python -m freuid.folds --train-csv data/raw/train_labels.csv --out data/folds.csv

# 5. Train
python -m freuid.train --config configs/baseline.yaml

# 6. Inference → submission (fills all 142,818 ids)
python -m freuid.infer  --config configs/baseline.yaml --weights outputs/baseline/best.pt \
                        --test-dir data/raw/public_test --out submissions/baseline.csv
python scripts/build_submission.py \
    --sample data/raw/sample_submission.csv \
    --preds  submissions/baseline.csv \
    --out    submissions/submission.csv          # dummy-fills missing (private) ids
python scripts/validate_submission.py --sample data/raw/sample_submission.csv \
    --submission submissions/submission.csv
```

## Reproducibility (prize-eligible submission)

Organizers run inference in a **no-network sandbox**: images mounted at `/data/`,
your container must write `/submissions/submission.csv`, all weights baked in,
`--network none`, and **finish within 6 hours on one A100**.

```bash
# Build (bakes weights into the image)
docker build -t freuid:latest -f docker/Dockerfile .

# Reproduce a submission exactly as organizers will
docker run --rm --network none --gpus all \
    -v /path/to/test/images:/data:ro \
    -v "$PWD/submissions":/submissions \
    freuid:latest
```

See [`docker/`](docker/) and [`report/report.md`](report/report.md).

## Key design choices

1. **Optimize ranking, not calibration** — the FREUID score is invariant to
   monotonic transforms of the scores.
2. **Validate out-of-distribution** — leave-document-type-out / leave-country-out
   group CV, because the private set contains unseen document types.
3. **Augment for the analog hole** — print-and-capture / recompression / moiré
   augmentation so the detector learns physical & semantic inconsistencies rather
   than fragile digital artifacts.

## License

[Apache-2.0](LICENSE) (OSI-approved). External pretrained models and datasets are
cited in the technical report.

## Repository layout

| Path | Purpose |
|------|---------|
| `src/freuid/metric.py` | Official FREUID score (exact copy of organizers' metric) |
| `src/freuid/folds.py` | OOD group-CV split by document type / country |
| `src/freuid/transforms.py` | Capture-pipeline augmentation |
| `src/freuid/data.py` | Dataset & dataloaders |
| `src/freuid/model.py` | Backbone + binary head |
| `src/freuid/train.py` | Training entrypoint |
| `src/freuid/infer.py` | Inference → per-image scores |
| `scripts/` | data prep, submission build & validation |
| `docker/` | no-network reproducibility container |
| `report/` | technical report |
