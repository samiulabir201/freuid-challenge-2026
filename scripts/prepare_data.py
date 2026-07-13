"""Extract the FREUID Kaggle zip into ``data/raw/`` and normalize the layout.

    python scripts/prepare_data.py --zip "E:/the-freuid-challenge-2026-ijcai-ecai.zip" \\
        --out data/raw

Quirks of the real zip this handles:

* image folders are **double-nested** — the zip stores images at
  ``train/train/<id>.jpeg`` while ``image_path`` in the CSV says
  ``train/<id>.jpeg``. We flatten ``train/train`` -> ``train`` (and the same for
  ``public_test`` and ``train_sample``) so ``data_root + image_path`` resolves.
* labels file is ``train_labels.csv`` (not ``train.csv``); the test images live in
  ``public_test/``; there is no ``test.csv``.

After running, the layout is::

    data/raw/
    ├── train/<id>.jpeg              (69,352)
    ├── public_test/<id>.jpeg        (7,821)
    ├── train_sample/<id>.jpeg       (13)
    ├── train_labels.csv             id,image_path,label,is_digital,type
    ├── train_sample_labels.csv
    └── sample_submission.csv        142,818 ids, header id,label
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

EXPECTED_CSVS = ["train_labels.csv", "sample_submission.csv"]
IMAGE_DIRS = ["train", "public_test", "train_sample"]


def flatten_double_nest(out: Path, name: str) -> None:
    """If ``out/name/name`` exists, move its contents up to ``out/name``.

    Uses directory renames (fast metadata ops on the same volume), not per-file
    copies — important for the 69k-image ``train`` folder.
    """
    outer = out / name
    inner = outer / name
    if not inner.is_dir():
        return
    tmp = out / f"{name}__flatten_tmp"
    outer.rename(tmp)          # out/train        -> out/train__flatten_tmp
    (tmp / name).rename(outer)  # .../train        -> out/train  (the images)
    # tmp may still hold stray siblings; move them into place, then remove.
    for leftover in tmp.iterdir():
        leftover.rename(outer / leftover.name)
    tmp.rmdir()
    print(f"  flattened {name}/{name}/ -> {name}/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to the FREUID dataset zip (required unless --skip-extract)")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--skip-extract", action="store_true", help="only fix/verify layout")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_extract:
        if not args.zip:
            print("ERROR: --zip is required unless --skip-extract is set", file=sys.stderr)
            return 1
        zp = Path(args.zip)
        if not zp.exists():
            print(f"ERROR: zip not found: {zp}", file=sys.stderr)
            return 1
        print(f"Extracting {zp}  ->  {out}  (17.58 GB — this takes a while)")
        with zipfile.ZipFile(zp) as z:
            z.extractall(out)

    print("Normalizing layout (flatten double-nested image folders):")
    for name in IMAGE_DIRS:
        flatten_double_nest(out, name)

    ok = True
    print("Verifying:")
    for name in EXPECTED_CSVS:
        p = out / name
        ok &= p.exists()
        print(f"  [{'OK ' if p.exists() else 'MISSING'}] {p}")
    for d in IMAGE_DIRS:
        p = out / d
        n = sum(1 for _ in p.glob("*.jpeg")) if p.exists() else 0
        print(f"  [{'OK ' if p.exists() else 'MISSING'}] {p}/  ({n} jpeg)")

    print(f"\nSet config: data_root={out}  train_csv={out / 'train_labels.csv'}")
    print("Test images for inference:", out / "public_test")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
