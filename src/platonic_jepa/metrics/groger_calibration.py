"""
Permutation calibration (Gröger et al., Eqs. 8-10, 12, 15-17).

Idea: keep X fixed, shuffle the rows of Y so the pairing becomes random,
recompute the score many times. That gives the "no relationship" (null)
distribution for THIS n, d and metric. We then keep only the part of the
observed score that is above chance.
"""

import math
import numpy as np


def _threshold_and_pvalue(s_obs, null, alpha):
    """
    tau_alpha = order statistic ceil((1 - alpha)(K + 1)) of {s_obs, null...}
    p         = (1 + #{null >= s_obs}) / (K + 1)
    """
    K = len(null)
    combined = np.sort(np.append(null, s_obs))
    rank = math.ceil((1 - alpha) * (K + 1))   # 1-based position
    tau = combined[rank - 1]
    p = (1 + np.sum(null >= s_obs)) / (K + 1)
    return float(tau), float(p)


def _rescale(s_obs, tau, s_max):
    """s_cal = max((s_obs - tau) / (s_max - tau), 0). 0 = chance, 1 = max."""
    if s_max - tau <= 0:
        return 0.0
    return max((s_obs - tau) / (s_max - tau), 0.0)


def calibrate(metric, X, Y, n_perm=1000, alpha=0.05, s_max=1.0, seed=0):
    """
    Calibrate ONE score s(X, Y).

    Returns a dict with:
        raw   : observed score
        tau   : null threshold at level alpha
        p     : permutation p-value
        cal   : calibrated score in [0, 1]
        null  : array of the n_perm null scores (for plotting)
    """
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    s_obs = metric(X, Y)
    null = np.array([metric(X, Y[rng.permutation(n)]) for _ in range(n_perm)])
    tau, p = _threshold_and_pvalue(s_obs, null, alpha)
    return {"raw": float(s_obs), "tau": tau, "p": p,
            "cal": _rescale(s_obs, tau, s_max), "null": null}


def calibrate_max(metric, Xs, Y, n_perm=1000, alpha=0.05, s_max=1.0, seed=0):
    """
    Aggregation-aware calibration for a reported MAXIMUM.

    Use this when you report the best score over several candidates
    (layers, checkpoints, ...): Xs is a list of X matrices, all paired with Y.
        T_obs = max_l s(X_l, Y)
        T^(k) = max_l s(X_l, pi_k(Y))   <- SAME permutation for every l
    Without this, picking the best of many looks "significant" by luck.
    """
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    scores = [metric(X, Y) for X in Xs]
    T_obs = max(scores)
    null = np.empty(n_perm)
    for k in range(n_perm):
        Yp = Y[rng.permutation(n)]
        null[k] = max(metric(X, Yp) for X in Xs)
    tau, p = _threshold_and_pvalue(T_obs, null, alpha)
    return {"raw": float(T_obs), "best_index": int(np.argmax(scores)),
            "tau": tau, "p": p, "cal": _rescale(T_obs, tau, s_max), "null": null}
