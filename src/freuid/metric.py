"""
FREUID Score - official combined metric for The FREUID Challenge 2026
(IJCAI-ECAI 2026, Bremen). Lower is better. Bounded in ``[0, 1]``.

This is a faithful copy of the organizers' official metric
(https://www.kaggle.com/code/irelic1/freuid-score), lightly reformatted and kept
here so training / validation uses the *exact* scoring function.

The score is the harmonic-mean combination of two components, both bounded in
``[0, 1]`` with *lower = better*:

* **AuDET** - Area under the Detection Error Trade-off curve. Equals ``1 - AUROC``
  with attacks as the positive class. Captures global ranking quality.
* **APCER @ BPCER** - Attack Presentation Classification Error Rate at a fixed
  Bona-fide Presentation Classification Error Rate (default 1%). The strict
  false-alarm operating point.

Combination (with ``a = AuDET``, ``p = APCER@BPCER``)::

    FREUID = 1 - 2 (1 - a)(1 - p) / ((1 - a) + (1 - p))

IMPORTANT PROPERTY
------------------
Both sub-metrics are functions of the DET curve, which depends only on the
*ranking* of scores. The FREUID score is therefore **invariant under any strictly
monotonic transformation of the scores**. Squeezing scores into ``[0, 1]`` is only
a submission-format requirement; it does not change the score. Optimize ranking,
especially separation at the 1%-BPCER tail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.api.types


# Operating point used by the FREUID Challenge leaderboard.
DEFAULT_BPCER_TARGET = 0.01


class ParticipantVisibleError(Exception):
    """Errors surfaced to participants on Kaggle. Others are hidden."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_and_extract(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate dataframes and return ``(y_true, y_score)`` numpy arrays."""

    if row_id_column_name not in solution.columns:
        raise ParticipantVisibleError(
            f"Solution is missing required id column '{row_id_column_name}'."
        )
    if row_id_column_name not in submission.columns:
        raise ParticipantVisibleError(
            f"Submission is missing required id column '{row_id_column_name}'."
        )

    del solution[row_id_column_name]
    del submission[row_id_column_name]

    if solution.shape[1] != 1:
        raise ParticipantVisibleError(
            "Solution must contain exactly one label column besides the id column; "
            f"found {solution.shape[1]} columns."
        )
    if submission.shape[1] != 1:
        raise ParticipantVisibleError(
            "Submission must contain exactly one score column besides the id column; "
            f"found {submission.shape[1]} columns."
        )

    y_true_series = solution.iloc[:, 0]
    y_score_series = submission.iloc[:, 0]

    if not pandas.api.types.is_numeric_dtype(y_score_series):
        raise ParticipantVisibleError(
            f"Submission column '{y_score_series.name}' must be numeric."
        )
    if not pandas.api.types.is_numeric_dtype(y_true_series):
        raise ParticipantVisibleError(
            f"Solution column '{y_true_series.name}' must be numeric (0/1)."
        )

    y_score = y_score_series.to_numpy(dtype=float)
    if not np.isfinite(y_score).all():
        raise ParticipantVisibleError(
            "Submission scores must be finite numbers (no NaN or Inf allowed)."
        )

    y_true = y_true_series.to_numpy()
    unique_labels = set(np.unique(y_true).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ParticipantVisibleError(
            f"Solution labels must be in {{0, 1}}; found {sorted(unique_labels)}."
        )
    y_true = y_true.astype(int)

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ParticipantVisibleError(
            "Both bona-fide (0) and attack (1) samples are required to "
            "compute the FREUID score."
        )

    return y_true, y_score


# ---------------------------------------------------------------------------
# DET curve (shared by AuDET and APCER @ BPCER)
# ---------------------------------------------------------------------------
#
# Convention (consistent with PAD / ISO/IEC 30107-3):
#   At threshold ``tau`` we predict "attack" iff ``score >= tau``.
#   * BPCER(tau) = mean(score[bona-fide] >= tau)   (false alarm on genuine)
#   * APCER(tau) = mean(score[attack]    <  tau)   (attack misses)
# The DET curve is the locus { (BPCER(tau), APCER(tau)) : tau in R }.

def _det_curve(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bpcer, apcer)`` arrays sorted by ``bpcer`` ascending."""
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    order = np.argsort(-y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]

    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)

    distinct = np.r_[np.diff(s_sorted) != 0, True]
    tp_cum = tp_cum[distinct]
    fp_cum = fp_cum[distinct]

    bpcer = fp_cum / n_neg
    apcer = 1.0 - tp_cum / n_pos

    bpcer = np.concatenate(([0.0], bpcer))
    apcer = np.concatenate(([1.0], apcer))
    return bpcer, apcer


# ---------------------------------------------------------------------------
# Sub-metrics
# ---------------------------------------------------------------------------

def _audet_from_curve(bpcer: np.ndarray, apcer: np.ndarray) -> float:
    """Area under the DET curve in linear ``[0,1] x [0,1]`` space (= 1 - AUROC)."""
    return float(np.trapezoid(apcer, bpcer))


def _apcer_at_bpcer_from_curve(
    bpcer: np.ndarray, apcer: np.ndarray, bpcer_target: float
) -> float:
    """Smallest APCER attainable while keeping ``BPCER <= bpcer_target``."""
    eps = 1e-12
    feasible = bpcer <= bpcer_target + eps
    if not feasible.any():
        return 1.0
    idx = int(np.flatnonzero(feasible).max())
    return float(apcer[idx])


# ---------------------------------------------------------------------------
# DET-F1 combination
# ---------------------------------------------------------------------------

def _combine_det_f1(audet: float, apcer_at_bpcer: float) -> float:
    """``DET-F1 = 1 - HM(1 - audet, 1 - apcer)``. Lower is better."""
    g_audet = 1.0 - audet
    g_apcer = 1.0 - apcer_at_bpcer

    denom = g_audet + g_apcer
    if denom <= 0.0:
        return 1.0

    harmonic_mean = 2.0 * g_audet * g_apcer / denom
    return 1.0 - harmonic_mean


# ---------------------------------------------------------------------------
# Public scoring entry point (Kaggle-compatible signature)
# ---------------------------------------------------------------------------

def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str,
    bpcer_target: float = DEFAULT_BPCER_TARGET,
) -> float:
    """Compute the official FREUID Challenge score. Lower is better.

    ``solution``: columns ``[row_id_column_name, label]`` (0 bona-fide / 1 attack).
    ``submission``: columns ``[row_id_column_name, score]`` (higher = more fraud).
    Kaggle aligns the two frames by ``row_id_column_name`` before calling this.
    """
    if not np.isfinite(bpcer_target) or bpcer_target < 0.0 or bpcer_target > 1.0:
        raise ParticipantVisibleError(
            f"bpcer_target must be a finite value in [0, 1]; got {bpcer_target!r}."
        )

    y_true, y_score = _validate_and_extract(
        solution.copy(), submission.copy(), row_id_column_name
    )

    bpcer, apcer = _det_curve(y_true, y_score)
    audet = _audet_from_curve(bpcer, apcer)
    apcer_at_target = _apcer_at_bpcer_from_curve(bpcer, apcer, bpcer_target)

    combined = _combine_det_f1(audet, apcer_at_target)

    if not np.isfinite(combined):
        raise ParticipantVisibleError(
            "FREUID score evaluation produced a non-finite value."
        )

    return float(combined)


# ---------------------------------------------------------------------------
# Convenience wrappers for local validation (not used by Kaggle)
# ---------------------------------------------------------------------------

def freuid_components(
    y_true: np.ndarray,
    y_score: np.ndarray,
    bpcer_target: float = DEFAULT_BPCER_TARGET,
) -> dict[str, float]:
    """Return the full breakdown from raw arrays: audet, apcer@bpcer, freuid.

    Handy in training loops / notebooks where you already have numpy arrays and
    want to log every component, not just the combined score.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    bpcer, apcer = _det_curve(y_true, y_score)
    audet = _audet_from_curve(bpcer, apcer)
    apcer_at_target = _apcer_at_bpcer_from_curve(bpcer, apcer, bpcer_target)
    return {
        "audet": audet,
        "auroc": 1.0 - audet,
        f"apcer@{bpcer_target:.0%}bpcer": apcer_at_target,
        "freuid": _combine_det_f1(audet, apcer_at_target),
    }


def freuid_score_arrays(
    y_true: np.ndarray,
    y_score: np.ndarray,
    bpcer_target: float = DEFAULT_BPCER_TARGET,
) -> float:
    """FREUID score straight from numpy arrays. Lower is better."""
    return freuid_components(y_true, y_score, bpcer_target)["freuid"]
