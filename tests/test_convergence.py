"""
Sanity tests where we KNOW the right answer.
Run with:  python -m pytest -q
"""

import numpy as np
import pytest

from platonic_jepa.metrics.convergence import all_metrics, mutual_knn, procrustes, cka, hsic_unbiased
from platonic_jepa.metrics.groger_calibration import calibrate, calibrate_max

N, D, K = 200, 32, 10
ALL = all_metrics(K)


def clustered(seed=0, n=N, d=D):
    """Data with real structure (clusters), like actual embeddings."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, size=n)
    centers = rng.normal(size=(5, d)) * 3
    return centers[labels] + rng.normal(size=(n, d))


def random_rotation(d, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return Q


# 1. Identical spaces -> 1 for every metric except cycle-kNN.
#    kNN is not symmetric (j can be i's neighbour while i is not j's),
#    so even X = Y does not close every round trip: its ceiling is < 1.
@pytest.mark.parametrize("name", [m for m in ALL if m != "cycle_knn"])
def test_identity_gives_one(name):
    X = clustered()
    fn, _ = ALL[name]
    assert fn(X, X) == pytest.approx(1.0, abs=1e-6)


def test_cycle_knn_identity_is_high_but_below_one():
    X = clustered()
    fn, _ = ALL["cycle_knn"]
    assert 0.9 <= fn(X, X) <= 1.0


# 2. Rotation (orthogonal map) changes nothing: same value as X vs X
@pytest.mark.parametrize("name", list(ALL))
def test_rotation_invariant(name):
    X = clustered()
    Y = X @ random_rotation(D)
    fn, _ = ALL[name]
    assert fn(X, Y) == pytest.approx(fn(X, X), abs=1e-6)


# 3. Different dimensions are allowed
@pytest.mark.parametrize("name", list(ALL))
def test_different_dims_run(name):
    X = clustered(d=32)
    Y = clustered(d=48)[:, :48]
    fn, _ = ALL[name]
    assert np.isfinite(fn(X, Y))


# 4. mKNN on independent data sits near chance k/(n-1)
def test_mknn_chance_level():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(N, D)), rng.normal(size=(N, D))
    assert mutual_knn(X, Y, K) == pytest.approx(K / (N - 1), abs=0.03)


# 5. Unbiased HSIC of independent data is ~0 (biased one would not be)
def test_hsic_unbiased_near_zero():
    rng = np.random.default_rng(2)
    X, Y = rng.normal(size=(N, D)), rng.normal(size=(N, D))
    assert abs(hsic_unbiased(X @ X.T, Y @ Y.T)) < 0.5
    assert abs(cka(X, Y)) < 0.1


# 6. Calibration: real structure -> significant; shuffled pairing -> 0
@pytest.mark.parametrize("name", list(ALL))
def test_calibration_signal_vs_null(name):
    X = clustered(seed=3)
    rng = np.random.default_rng(3)
    Y_signal = X @ rng.normal(size=(D, 24)) + 0.3 * rng.normal(size=(N, 24))
    Y_null = Y_signal[rng.permutation(N)]
    fn, _ = ALL[name]

    sig = calibrate(fn, X, Y_signal, n_perm=99, seed=0)
    assert sig["p"] <= 0.02 and sig["cal"] > 0.3

    nul = calibrate(fn, X, Y_null, n_perm=99, seed=0)
    assert nul["cal"] < 0.15


# 7. p-value never reaches 0 (the "+1")
def test_pvalue_floor():
    X = clustered()
    r = calibrate(lambda a, b: mutual_knn(a, b, K), X, X, n_perm=49)
    assert r["p"] == pytest.approx(1 / 50)


# 8. Aggregation-aware null: max over many random X's must NOT look significant
def test_calibrate_max_no_false_alarm():
    rng = np.random.default_rng(4)
    Y = clustered(seed=4)
    Xs = [rng.normal(size=(N, D)) for _ in range(5)]
    r = calibrate_max(procrustes, Xs, Y, n_perm=99, seed=0)
    assert r["p"] > 0.05 and r["cal"] == 0.0
