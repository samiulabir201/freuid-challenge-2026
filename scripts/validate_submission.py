"""Validate a submission before uploading to Kaggle / handing to organizers.

Checks: header is ``id,label``; every sample id present exactly once; no extra ids;
scores numeric, finite, within [0,1]; warns if scores look degenerate (constant).

    python scripts/validate_submission.py \\
        --sample data/raw/sample_submission.csv \\
        --submission submissions/submission.csv
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--label-col", default="label")
    args = ap.parse_args()

    errs: list[str] = []
    warns: list[str] = []

    sample = pd.read_csv(args.sample)
    sub = pd.read_csv(args.submission)

    if list(sub.columns[:2]) != [args.id_col, args.label_col]:
        errs.append(f"header must be [{args.id_col},{args.label_col}]; "
                    f"got {list(sub.columns)}")

    sample_ids = set(sample[args.id_col].astype(str))
    if args.id_col in sub.columns:
        sub_ids = sub[args.id_col].astype(str)
        if sub_ids.duplicated().any():
            errs.append(f"{int(sub_ids.duplicated().sum())} duplicate ids")
        missing = sample_ids - set(sub_ids)
        extra = set(sub_ids) - sample_ids
        if missing:
            errs.append(f"{len(missing)} sample ids missing from submission "
                        f"(e.g. {sorted(missing)[:3]})")
        if extra:
            errs.append(f"{len(extra)} extra ids not in sample "
                        f"(e.g. {sorted(extra)[:3]})")

    if args.label_col in sub.columns:
        vals = pd.to_numeric(sub[args.label_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            errs.append("non-finite / non-numeric scores present (NaN or Inf)")
        else:
            if vals.min() < 0 or vals.max() > 1:
                errs.append(f"scores outside [0,1]: min={vals.min()}, max={vals.max()}")
            if np.unique(vals).size <= 1:
                warns.append("all scores are identical — FREUID score will be ~1.0")

    print(f"sample rows: {len(sample)}   submission rows: {len(sub)}")
    for w in warns:
        print(f"  WARN: {w}")
    if errs:
        for e in errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        print("INVALID", file=sys.stderr)
        return 1
    print("VALID ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
