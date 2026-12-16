"""Compare text embeddings X with image embeddings Y: six metrics, raw and calibrated.

Works the same for every X: the good-view run, the bad-view run, or a stand-in.
Each side is a folder in prh-proof's layout (see embeddings/prh_format.py);
rows are matched by pair_id, so X and Y never need to be in the same order.
"""

import numpy as np

from .embeddings import last_embeddings
from .metrics.convergence import all_metrics, center, l2_normalize
from .metrics.groger_calibration import calibrate


def load_aligned(x_dir, y_dir, test_only=False):
    """``(X, Y, pair_id)`` as numpy arrays, row i of X and Y = the same image.

    Keeps only pair_ids present in both folders (and only test images if
    ``test_only``). Uses the last saved epoch of each folder.
    """
    X, x_ids, x_test = last_embeddings(x_dir)
    Y, y_ids, _ = last_embeddings(y_dir)
    x_pos = {int(p): i for i, p in enumerate(x_ids)}
    rows_x, rows_y, ids = [], [], []
    for j, p in enumerate(y_ids.tolist()):
        i = x_pos.get(p)
        if i is None or (test_only and not x_test[i]):
            continue
        rows_x.append(i)
        rows_y.append(j)
        ids.append(p)
    if len(ids) < 10:
        raise ValueError(f"only {len(ids)} shared pair_ids between {x_dir} and {y_dir}")
    return X[rows_x].numpy(), Y[rows_y].numpy(), np.array(ids)


def prepare(Z):
    """Centre columns, then L2-normalize rows (same step for X and Y)."""
    return l2_normalize(center(np.asarray(Z, dtype=np.float64)))


def evaluate(X, Y, k=10, n_perm=200, alpha=0.05, seed=0):
    """``{metric: {raw, tau, p, cal, family}}`` for one X/Y pair."""
    X, Y = prepare(X), prepare(Y)
    results = {}
    for name, (fn, family) in all_metrics(k).items():
        r = calibrate(fn, X, Y, n_perm=n_perm, alpha=alpha, seed=seed)
        r["family"] = family
        results[name] = r
    return results


def print_table(results, title):
    print(f"\n{title}")
    print(f"{'metric':<12}{'type':<8}{'raw':>8}{'tau':>8}{'p':>8}{'cal':>8}")
    print("-" * 52)
    for name, r in results.items():
        print(f"{name:<12}{r['family']:<8}{r['raw']:>8.3f}{r['tau']:>8.3f}{r['p']:>8.3f}{r['cal']:>8.3f}")


def run(x_dirs, y_dir, k=10, n_perm=200, test_only=False):
    """Evaluate every X folder against the same Y folder and print one table each."""
    for x_dir in x_dirs:
        X, Y, ids = load_aligned(x_dir, y_dir, test_only)
        print(f"\nX = {x_dir}  {X.shape}   Y = {y_dir}  {Y.shape}")
        print_table(evaluate(X, Y, k, n_perm), f"{x_dir} vs {y_dir}")
        print(f"k = {k}, n = {len(ids)}, mKNN chance = k/(n-1) = {k / (len(ids) - 1):.3f}, "
              f"{n_perm} shuffles")
