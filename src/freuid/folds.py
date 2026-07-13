"""Out-of-distribution validation folds for the FREUID Challenge.

The private test set contains **document types unseen in training**, so a random
train/val split badly *overestimates* real performance (it lets the model be
scored on the same templates it memorized). We instead build **grouped** folds:

- ``group-type``  : leave-document-type-out (group = full ``<country>/<doc>`` type).
- ``group-country``: leave-country-out (group = the ``<country>`` prefix of ``type``).

Each fold's validation set therefore contains *types (or countries) the model
never saw during that fold's training*, mimicking the private-test OOD setting.

We use ``GroupKFold`` so every group lands in exactly one validation fold, and we
report the FREUID score per fold. Model selection should follow the mean/worst
OOD-fold FREUID score, NOT the public leaderboard (see CLAUDE.md).

Run directly to materialize a ``fold`` column keyed by ``id``::

    python -m freuid.folds --train-csv data/raw/train.csv --out data/folds.csv \\
        --scheme group-type --n-splits 5
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def country_of(doc_type: str) -> str:
    """``'SWITZERLAND/ID' -> 'SWITZERLAND'`` (robust to missing / odd values)."""
    if not isinstance(doc_type, str) or "/" not in doc_type:
        return str(doc_type)
    return doc_type.split("/", 1)[0].strip().upper()


def make_group_folds(
    df: pd.DataFrame,
    scheme: str = "group-type",
    n_splits: int = 5,
) -> pd.Series:
    """Return an integer ``fold`` Series aligned to ``df.index``.

    Parameters
    ----------
    df : must contain a ``type`` column (``<country>/<doc>``).
    scheme : ``"group-type"`` (leave-document-type-out) or ``"group-country"``.
    n_splits : number of folds. Capped at the number of distinct groups.
    """
    if "type" not in df.columns:
        raise ValueError("train dataframe must contain a 'type' column")

    if scheme == "group-type":
        groups = df["type"].astype(str).values
    elif scheme == "group-country":
        groups = df["type"].map(country_of).values
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        raise ValueError(
            f"scheme {scheme!r} yields only {n_groups} group(s); need >= 2 for CV."
        )

    fold = np.full(len(df), -1, dtype=int)
    gkf = GroupKFold(n_splits=k)
    # GroupKFold needs an X and y; only groups matter for the split.
    for i, (_, val_idx) in enumerate(gkf.split(df, df.get("label"), groups)):
        fold[val_idx] = i
    return pd.Series(fold, index=df.index, name="fold")


def summarize(df: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Per-fold breakdown: #rows, positive rate, #distinct types/countries."""
    tmp = df.copy()
    tmp["fold"] = fold.values
    tmp["country"] = tmp["type"].map(country_of)
    rows = []
    for f, g in tmp.groupby("fold"):
        rows.append(
            {
                "fold": f,
                "n": len(g),
                "pos_rate": round(float(g["label"].mean()), 4)
                if "label" in g
                else None,
                "n_types": g["type"].nunique(),
                "n_countries": g["country"].nunique(),
            }
        )
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build OOD group-CV folds.")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", default="data/folds.csv")
    ap.add_argument(
        "--scheme",
        default="group-type",
        choices=["group-type", "group-country"],
    )
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--id-col", default="id")
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv)
    fold = make_group_folds(df, scheme=args.scheme, n_splits=args.n_splits)

    out = df[[args.id_col]].copy()
    out["fold"] = fold.values
    out.to_csv(args.out, index=False)

    print(f"Wrote {len(out)} rows to {args.out} (scheme={args.scheme})")
    print(summarize(df, fold).to_string(index=False))


if __name__ == "__main__":
    main()
