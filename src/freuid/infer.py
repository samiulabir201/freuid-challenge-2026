"""Inference → per-image fraud scores CSV (``id,label``). [SOTA_V3]

Two input modes:

* ``--test-dir``  : a flat directory of images (the Docker sandbox mounts these at
  ``/data``). ``id`` = filename stem. This is the mode organizers run.
* ``--test-csv``  : a ``test.csv`` with ``id,image_path`` relative to ``--data-root``.

``--weights`` accepts a comma-separated list of checkpoints. All models run in a
SINGLE pass over the data (images decoded once); each (checkpoint × TTA view)
produces a score vector and the final score is the **mean of per-pass ranks**,
normalized to [0,1]. The FREUID metric only cares about ordering, so
rank-averaging is the metric-matched fusion (robust to per-model calibration).

Keep total runtime under 6 h on one A100 for the full hidden test (~135k images).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .data import FlatDirDataset, FreuidDataset
from .model import FraudModel
from .transforms import build_eval_transform


def load_model(weights: str | Path, cfg: Config, device) -> FraudModel:
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    model = FraudModel(
        cfg.backbone, pretrained=False, drop_rate=cfg.drop_rate,
        drop_path_rate=cfg.drop_path_rate, image_size=cfg.image_size,
        head_type=cfg.head_type,
    )
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_ensemble(
    models: list, loader, device, tta
) -> tuple[list[str], np.ndarray]:
    """One pass over the data; returns (ids, prob matrix of shape (passes, N))."""
    use_hflip = "hflip" in (tta or ["none"])
    n_passes = len(models) * (2 if use_hflip else 1)
    ids: list[str] = []
    probs: list[list[np.ndarray]] = [[] for _ in range(n_passes)]
    for batch in tqdm(loader, desc="infer"):
        x = batch["image"].to(device, non_blocking=True)
        ids.extend(batch["id"])
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            k = 0
            for m in models:
                probs[k].append(torch.sigmoid(m(x)).float().cpu().numpy())
                k += 1
                if use_hflip:
                    probs[k].append(
                        torch.sigmoid(m(torch.flip(x, dims=[3]))).float().cpu().numpy()
                    )
                    k += 1
    mat = np.stack([np.concatenate(p) for p in probs])  # (passes, N)
    return ids, mat


def _ranks01(v: np.ndarray) -> np.ndarray:
    """Ranks normalized to [0,1] (stable sort → deterministic tie handling)."""
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=np.float64)
    r[order] = np.arange(len(v), dtype=np.float64)
    return r / max(1, len(v) - 1)


def fuse_scores(mat: np.ndarray) -> np.ndarray:
    """Mean of per-pass ranks — the metric is rank-invariant, so fuse in rank space."""
    if mat.shape[0] == 1:
        return np.clip(mat[0], 0.0, 1.0)
    ranks = np.stack([_ranks01(row) for row in mat])
    return ranks.mean(axis=0)


def run(
    cfg: Config,
    weights: str,
    out: str,
    test_dir: str | None = None,
    test_csv: str | None = None,
    data_root: str | None = None,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_list = [w.strip() for w in str(weights).split(",") if w.strip()]
    models = [load_model(w, cfg, device) for w in weight_list]
    print(f"loaded {len(models)} checkpoint(s); TTA={cfg.tta}")
    tf = build_eval_transform(cfg.image_size)

    if test_dir:
        ds = FlatDirDataset(test_dir, tf)
    elif test_csv:
        df = pd.read_csv(test_csv)
        ds = FreuidDataset(
            df, data_root or cfg.data_root, tf, cfg.path_col, cfg.id_col, label_col=None
        )
    else:
        raise ValueError("provide --test-dir or --test-csv")

    loader = DataLoader(
        ds, batch_size=max(cfg.batch_size, 32), shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
    )
    ids, mat = predict_ensemble(models, loader, device, cfg.tta)
    scores = np.clip(fuse_scores(mat), 0.0, 1.0)  # [0,1] is a format requirement only

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "label": scores}).to_csv(out_path, index=False)
    print(f"Wrote {len(ids)} predictions to {out_path} "
          f"({mat.shape[0]} passes rank-averaged)")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True,
                    help="checkpoint path, or comma-separated list for the ensemble")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-dir", default=None)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    run(cfg, args.weights, args.out, args.test_dir, args.test_csv, args.data_root)


if __name__ == "__main__":
    main()
