"""Bootstrap confidence intervals and statistical significance tests."""

from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using non-parametric bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    if arr.size == 1:
        val = float(arr[0])
        return val, val, val

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = arr.size
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)

    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(arr)), low, high


def mannwhitney_pvalue(a: list[float], b: list[float]) -> float:
    """Two-sided Mann-Whitney U test p-value between two model score arrays."""
    if len(a) < 2 or len(b) < 2:
        return 1.0
    if np.allclose(a, b):
        return 1.0
    _, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(pval)
