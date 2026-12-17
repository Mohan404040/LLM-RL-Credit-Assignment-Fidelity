"""
stats.py — Small, dependency-free statistics for the benchmark's claims.

Every headline number in the paper should carry a bootstrap confidence
interval, and every "method X beats method Y" claim should be a PAIRED
comparison (both methods scored on the SAME trajectories, which this
benchmark gives you for free).
"""
from __future__ import annotations
import numpy as np


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean of `values` (nan-aware).
    Returns (mean, lo, hi)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), \
        float(np.quantile(means, 1 - alpha / 2))


def paired_diff_ci(a, b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Paired bootstrap CI for mean(a - b) over shared trajectories.
    a, b: per-trajectory metric arrays of equal length (nan pairs dropped).
    Returns (mean_diff, lo, hi, prob_positive)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[keep]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)),
            float((means > 0).mean()))
