"""Verify our copy of the FREUID metric matches the organizers' reference values.

Reference cases come from the official metric's docstring examples
(https://www.kaggle.com/code/irelic1/freuid-score).
"""

import numpy as np
import pandas as pd
import pytest

from freuid.metric import freuid_components, freuid_score_arrays, score

ROW_ID = "id"


def _score(labels, scores):
    sol = pd.DataFrame({ROW_ID: range(len(labels)), "label": labels})
    sub = pd.DataFrame({ROW_ID: range(len(scores)), "score": scores})
    return score(sol, sub, ROW_ID)


def test_perfect_classifier():
    assert _score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)


def test_worst_classifier():
    assert _score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0)


def test_constant_predictions_are_worst():
    # AuDET=0.5 but APCER@1%BPCER=1 → harmonic-mean combination → 1.0
    assert _score([0, 0, 0, 1, 1, 1], [0.5] * 6) == pytest.approx(1.0)


def test_mixed_example():
    # AuDET=0.25, APCER@1%BPCER=0.5 → 1 - 2*0.75*0.5/1.25 = 0.4
    assert _score([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9]) == pytest.approx(0.4)


def test_large_separable_example():
    rng = np.random.default_rng(0)
    bona = rng.uniform(0.0, 0.4, size=100)
    atk = rng.uniform(0.6, 1.0, size=100)
    labels = [0] * 100 + [1] * 100
    scores = list(bona) + list(atk)
    assert _score(labels, scores) == pytest.approx(0.0)


def test_rank_invariance():
    """The score depends only on ranking → any monotonic transform is identical."""
    labels = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    scores = np.array([0.10, 0.35, 0.42, 0.55, 0.60, 0.71, 0.22, 0.90])
    base = freuid_score_arrays(labels, scores)
    for transform in (
        lambda s: s * 7.0 + 3.0,           # affine
        lambda s: np.log(s + 1e-6),        # log
        lambda s: s ** 3,                  # power
        lambda s: 1 / (1 + np.exp(-10 * (s - 0.5))),  # sigmoid squash
    ):
        assert freuid_score_arrays(labels, transform(scores)) == pytest.approx(base)


def test_components_breakdown():
    comp = freuid_components([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert comp["audet"] == pytest.approx(0.25)
    assert comp["auroc"] == pytest.approx(0.75)
    assert comp["apcer@1%bpcer"] == pytest.approx(0.5)
    assert comp["freuid"] == pytest.approx(0.4)
