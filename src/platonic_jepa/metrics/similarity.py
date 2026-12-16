"""Simple paired-sample representation metrics, not exact paper reproductions."""
import numpy as np


def _paired_arrays(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 3:
        raise ValueError("x,y must be 2D arrays of at least 3 matched observations")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("representations contain nonfinite values")
    return x, y


def procrustes_similarity(x, y):
    """Rotation-invariant centered alignment in [0, 1] for matched rows.

    Nuclear norm of centered X.T @ Y divided by Frobenius norms. Embedding
    dimensions may differ. Not all published 'Procrustes' scores use this form.
    """
    x, y = _paired_arrays(x, y)
    x, y = x - x.mean(0, keepdims=True), y - y.mean(0, keepdims=True)
    norm = np.linalg.norm(x, "fro") * np.linalg.norm(y, "fro")
    if norm == 0:
        raise ValueError("constant representation")
    return float(np.clip(np.linalg.svd(x.T @ y, compute_uv=False).sum() / norm, 0, 1))


def _neighbors(z, k):
    squared = np.sum(z * z, axis=1)
    dist = squared[:, None] + squared[None, :] - 2 * z @ z.T
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1, kind="stable")[:, :k]


def neighbor_overlap(x, y, k=10):
    """Average k-NN set overlap, 0..1, for matched observations.

    An uncalibrated random-overlap baseline is roughly k/(n-1).
    """
    x, y = _paired_arrays(x, y)
    n = x.shape[0]
    if not isinstance(k, int) or not 1 <= k < n:
        raise ValueError("k must be an integer in [1,n-1]")
    neighbors_x, neighbors_y = _neighbors(x, k), _neighbors(y, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(neighbors_x, neighbors_y)]))
