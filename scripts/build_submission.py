"""Assemble a full Kaggle submission from model predictions.

Kaggle expects a score for **all 142,818 ids** (public + private). Until the
private images are released we fill those rows with a FIXED dummy value. Because
Kaggle feeds the whole file to the metric (a known quirk), you MUST keep the dummy
value constant across submissions so the public score stays comparable.

    python scripts/build_submission.py \\
        --sample data/raw/sample_submission.csv \\
        --preds  submissions/baseline.csv \\
        --out    submissions/submission.csv

``--preds`` is a CSV with columns ``id,label``. Missing ids get ``--dummy-value``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="sample_submission.csv (all ids)")
    ap.add_argument("--preds", required=True, help="model predictions: id,label")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--dummy-value",
        type=float,
        default=0.0,
        help="fixed score for ids without a prediction (keep FIXED; sample uses 0)",
    )
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--label-col", default="label")
    args = ap.parse_args()

    sample = pd.read_csv(args.sample)
    if args.id_col not in sample.columns:
        print(f"ERROR: sample missing id col {args.id_col!r}: {list(sample.columns)}",
              file=sys.stderr)
        return 1
    ids = sample[args.id_col].astype(str)

    preds = pd.read_csv(args.preds)
    pred_map = dict(zip(preds[args.id_col].astype(str),
                        preds[args.label_col].astype(float)))

    scores = ids.map(pred_map)
    n_filled = int(scores.notna().sum())
    scores = scores.fillna(args.dummy_value).clip(0.0, 1.0)

    out = pd.DataFrame({args.id_col: ids, args.label_col: scores})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    n_total = len(ids)
    print(f"Wrote {n_total} rows to {args.out}")
    print(f"  predicted : {n_filled}")
    print(f"  dummy ({args.dummy_value}) : {n_total - n_filled}")
    missing_from_sample = set(pred_map) - set(ids)
    if missing_from_sample:
        print(f"  WARNING: {len(missing_from_sample)} predicted ids are NOT in the "
              f"sample submission (ignored).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
