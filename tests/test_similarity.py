import numpy as np
import pytest

from platonic_jepa.metrics import neighbor_overlap, procrustes_similarity, permutation_calibration


def test_identical_representations_have_perfect_alignment():
    x = np.random.default_rng(0).normal(size=(30, 7))
    assert procrustes_similarity(x, x) == pytest.approx(1.0, abs=1e-10)
    assert neighbor_overlap(x, x, k=5) == pytest.approx(1.0)


def test_rotation_preserves_alignment_and_neighbors():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(30, 5))
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    assert procrustes_similarity(x, x @ q) == pytest.approx(1.0, abs=1e-10)
    assert neighbor_overlap(x, x @ q, k=4) == pytest.approx(1.0)


def test_permutation_calibration_finds_identity_alignment():
    x = np.random.default_rng(10).normal(size=(50, 8))
    result = permutation_calibration(neighbor_overlap, x, x, k=5, n_permutations=49, seed=1)
    assert result.observed == pytest.approx(1.0)
    assert result.excess_over_null > 0.5
    assert result.p_upper <= 0.05


def test_input_errors():
    x = np.zeros((20, 5))
    with pytest.raises(ValueError):
        procrustes_similarity(x, x)
    with pytest.raises(ValueError):
        neighbor_overlap(x, x, k=20)
