"""Prototype permutation-null calibration for aligned representations."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    observed: float
    null_mean: float
    null_std: float
    excess_over_null: float
    z_score: float
    p_upper: float
    permutations: int


def permutation_calibration(metric, x, y, *, n_permutations=199, seed=0, **metric_kwargs):
    """Shuffle row correspondence in Y to approximate a simple null distribution.

    This prototype may differ from paper-specific nulls. The +1 corrected
    upper-tail p-value assumes higher metric scores mean better alignment.
    """
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have equal numbers of matched rows")
    if not isinstance(n_permutations, int) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")
    observed = float(metric(x, y, **metric_kwargs))
    rng = np.random.default_rng(seed)
    null = np.array([
        metric(x, y[rng.permutation(len(y))], **metric_kwargs)
        for _ in range(n_permutations)
    ], dtype=float)
    mu = float(null.mean())
    sigma = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    p_upper = (1 + int(np.sum(null >= observed))) / (n_permutations + 1)
    z_score = (observed - mu) / sigma if sigma > 0 else float("nan")
    return CalibrationResult(observed, mu, sigma, observed - mu, z_score, p_upper, n_permutations)
