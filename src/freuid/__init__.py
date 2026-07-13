"""FREUID Challenge 2026 — identity document fraud detection."""

from .metric import (
    DEFAULT_BPCER_TARGET,
    freuid_components,
    freuid_score_arrays,
    score,
)

__all__ = [
    "score",
    "freuid_components",
    "freuid_score_arrays",
    "DEFAULT_BPCER_TARGET",
]

__version__ = "0.1.0"
