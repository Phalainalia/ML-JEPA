"""Representation-similarity metrics.

similarity.py / calibration.py: first prototypes (mKNN as neighbor_overlap, Procrustes, simple permutation null).
convergence.py:          the six metrics (mutual kNN, cycle-kNN, CKNNA, unbiased CKA, RSA, Procrustes).
groger_calibration.py:   Gröger et al.'s calibrated score (threshold tau, p-value, rescaling) and the max-aware null.
See docs/metric_notes.md.
"""
from .similarity import neighbor_overlap, procrustes_similarity
from .calibration import permutation_calibration
from .convergence import all_metrics, cka, cknna, cycle_knn, mutual_knn, procrustes, rsa
from .groger_calibration import calibrate, calibrate_max

__all__ = [
    "neighbor_overlap", "procrustes_similarity", "permutation_calibration",
    "all_metrics", "mutual_knn", "cycle_knn", "cknna", "cka", "rsa", "procrustes",
    "calibrate", "calibrate_max",
]
