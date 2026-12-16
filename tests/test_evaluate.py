"""End-to-end: folders in prh-proof layout -> aligned arrays -> calibrated table."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from platonic_jepa.baselines import tfidf  # noqa: E402
from platonic_jepa.embeddings import save_embeddings  # noqa: E402
from platonic_jepa.evaluate import evaluate, load_aligned  # noqa: E402


def test_load_aligned_matches_rows_by_pair_id(tmp_path):
    ids = np.arange(100, 150)
    Y = np.random.default_rng(0).normal(size=(50, 8))
    save_embeddings(tmp_path / "y", torch.tensor(Y), ids, ids % 2 == 0)
    order = np.random.default_rng(1).permutation(50)[:40]          # X: other order, fewer rows
    save_embeddings(tmp_path / "x", torch.tensor(Y[order] * 2), ids[order], ids[order] % 2 == 0)
    X, Ya, shared = load_aligned(tmp_path / "x", tmp_path / "y")
    assert len(shared) == 40
    assert np.allclose(X, 2 * Ya)                                   # same image on every row
    X_t, _, shared_t = load_aligned(tmp_path / "x", tmp_path / "y", test_only=True)
    assert (shared_t % 2 == 0).all() and len(X_t) == len(shared_t)


def test_evaluate_aligned_vs_random():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 5, 150)
    Y = rng.normal(size=(5, 16))[labels] * 3 + rng.normal(size=(150, 16))
    good = evaluate(Y @ rng.normal(size=(16, 12)), Y, k=5, n_perm=49)
    bad = evaluate(rng.normal(size=(150, 12)), Y, k=5, n_perm=49)
    assert good["mutual_knn"]["cal"] > 0.3 and bad["mutual_knn"]["cal"] < 0.15


def test_tfidf_rare_words_weigh_more():
    M = tfidf(["a dog runs", "a dog sits", "a cat runs"], min_count=1)
    # "a" is in every caption -> idf = log(1) = 0
    assert M.shape[0] == 3 and np.allclose(M[:, 0], 0)
