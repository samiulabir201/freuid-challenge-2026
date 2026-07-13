"""Datasets and dataloaders for the FREUID Challenge.

``train.csv`` : ``id, image_path, label, is_digital, type``
``test.csv``  : ``id, image_path``

``image_path`` is stored relative to the dataset root (e.g. ``train/000001.jpg``),
so we join it against ``data_root``. For the Docker sandbox, images arrive as a
flat directory at ``/data/`` with no CSV — use :func:`list_flat_dir` there.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # let the DataLoader own parallelism


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image as HxWx3 uint8 RGB. Raises on unreadable files."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class FreuidDataset(Dataset):
    """Image dataset driven by a dataframe with id / path (/ optional label)."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: str | Path,
        transform=None,
        path_col: str = "image_path",
        id_col: str = "id",
        label_col: str | None = "label",
    ):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = transform
        self.path_col = path_col
        self.id_col = id_col
        self.has_label = label_col is not None and label_col in self.df.columns
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = read_image_rgb(self.data_root / str(row[self.path_col]))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        sample = {"image": img, "id": str(row[self.id_col])}
        if self.has_label:
            sample["label"] = float(row[self.label_col])
        return sample


class FlatDirDataset(Dataset):
    """Inference dataset over a flat directory of images (the Docker sandbox).

    ``id`` = filename without extension.
    """

    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def __init__(self, image_dir: str | Path, transform=None):
        self.paths = list_flat_dir(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        p = self.paths[i]
        img = read_image_rgb(p)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return {"image": img, "id": p.stem}


def list_flat_dir(image_dir: str | Path) -> list[Path]:
    """Sorted list of image files directly under ``image_dir``."""
    image_dir = Path(image_dir)
    paths = [
        p
        for p in sorted(image_dir.iterdir())
        if p.is_file() and p.suffix.lower() in FlatDirDataset.IMG_EXTS
    ]
    if not paths:
        raise FileNotFoundError(f"no images found in {image_dir}")
    return paths


def load_train_val(
    train_csv: str | Path,
    folds_csv: str | Path,
    val_fold: int,
    id_col: str = "id",
    train_on_all: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labels into (train, val) using the OOD fold assignment.

    If ``train_on_all`` (Shot-2 freeze retrain), every fold is used for training
    and ``val_fold`` is only a monitoring split (scores are not an honest LOCO
    estimate — selection must already have been done in Shot-1).
    """
    df = pd.read_csv(train_csv)
    folds = pd.read_csv(folds_csv)
    df = df.merge(folds, on=id_col, how="inner", validate="one_to_one")
    val_df = df[df["fold"] == val_fold].reset_index(drop=True)
    if len(val_df) == 0:
        raise ValueError(f"val_fold={val_fold} matched no rows in {folds_csv}")
    if train_on_all:
        train_df = df.reset_index(drop=True)
    else:
        train_df = df[df["fold"] != val_fold].reset_index(drop=True)
    return train_df, val_df
