"""Three small experiments on the saved embeddings (no training, CPU only): croquis, dimension diet, outskirts.

Run from the ML-JEPA folder, with the environment active, after summarize_runs.py:
    python -u scripts/playground.py                  # 50 shuffles per point (default)
    python -u scripts/playground.py --n-perm 20      # quicker

It takes every complete run that summarize_runs.py knows (views, steering, metro), at its last epoch, and asks:
  croquis   How much alignment with DINOv2 survives if each caption is replaced by the nearest of k "stations"
            (k-means centres)?                                      -> results/playground_croquis.csv
  diet      How much survives if we keep only the top k principal directions of the text space?
                                                                    -> results/playground_diet.csv
  outskirts Is alignment better for typical images (crowded DINOv2 neighbourhoods) than for rare ones?
                                                                    -> results/playground_outskirts.csv
Metrics: calibrated mutual kNN (local) and calibrated CKA (global), as in summarize_runs.py.
Plots and explanations: notebooks/JEPA_playground.ipynb.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from platonic_jepa.embeddings import last_embeddings, load_embeddings
from platonic_jepa.evaluate import prepare
from platonic_jepa.metrics.convergence import all_metrics, knn_indices
from platonic_jepa.metrics.groger_calibration import calibrate
from summarize_runs import REFERENCE, OLD_GOOD_RUN, aligned, find_runs

K_STATIONS = [4, 16, 64, 256, 1024]
K_DIMS = [2, 4, 8, 16, 32, 64, 128, 256]
METRICS = ["mutual_knn", "cka"]


def kmeans(X, k, iters=30, seed=0):
    """Plain k-means (Lloyd): returns (centres, label of each row). Starts from k random rows."""
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(iters):
        d = (X**2).sum(1)[:, None] - 2 * X @ centres.T + (centres**2).sum(1)[None, :]
        labels = d.argmin(1)
        for j in range(k):
            members = X[labels == j]
            if len(members):
                centres[j] = members.mean(0)
    return centres, labels


def croquis(X, k, seed=0):
    """Each row replaced by its station (k-means centre); a tiny jitter breaks ties between identical rows at random."""
    centres, labels = kmeans(X, k, seed=seed)
    sketch = centres[labels] + 1e-6 * np.random.default_rng(seed).standard_normal(X.shape)
    return prepare(sketch)


def diet(X, k):
    """X projected on its top k principal directions (X is already centred by prepare)."""
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return prepare(X @ vt[:k].T)


def typicality(Y, k=10):
    """How crowded each image's DINOv2 neighbourhood is: mean cosine similarity to its k nearest images."""
    S = Y @ Y.T
    np.fill_diagonal(S, -np.inf)
    return np.sort(S, axis=1)[:, -k:].mean(1)


def per_image_overlap(X, Y, k=10):
    """For each image, the share of its k text neighbours that are also among its k DINOv2 neighbours."""
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    return np.array([len(set(a) & set(b)) / k for a, b in zip(nx, ny)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=50, help="shuffles per calibrated point (at least 20)")
    ap.add_argument("--k", type=int, default=10, help="neighbours for mutual kNN")
    args = ap.parse_args()
    if args.n_perm < 20:
        ap.error("use at least 20 shuffles")
    fns = {m: all_metrics(args.k)[m][0] for m in METRICS}
    Y, y_ids, _ = last_embeddings(REFERENCE)
    runs = [r for r in find_runs("views") + find_runs("experiments") if r[0] != OLD_GOOD_RUN]
    print(f"{len(runs)} runs")
    rows = {"croquis": [], "diet": [], "outskirts": []}
    for name, group, recipe, seed, arch, run_dir in runs:
        epochs = load_embeddings(run_dir)
        X, x_ids, _ = epochs[max(epochs)]
        Xa, Ya = aligned(X, x_ids, Y, y_ids)
        n, d = Xa.shape
        info = {"run": name, "group": group, "recipe": recipe, "seed": seed, "arch": arch}
        print(f"\n{recipe} seed {seed} ({n} images, width {d})", flush=True)

        def score(kind, k, Z):
            for metric, fn in fns.items():
                r = calibrate(fn, Z, Ya, n_perm=args.n_perm)
                rows[kind].append({**info, "k": k, "metric": metric, "raw": r["raw"], "tau": r["tau"], "cal": r["cal"]})
            last = rows[kind][-2:]
            print(f"  {kind:<8} k={k:<5} mknn {last[0]['cal']:.3f}  cka {last[1]['cal']:.3f}", flush=True)

        score("croquis", n, Xa)                    # the real embeddings = one station per image
        for k in [k for k in K_STATIONS if k < n]:
            score("croquis", k, croquis(Xa, k, seed=seed))
        score("diet", d, Xa)                       # all directions
        for k in [k for k in K_DIMS if k < d]:
            score("diet", k, diet(Xa, k))

        typ = typicality(Ya, args.k)
        quint = np.searchsorted(np.quantile(typ, [0.2, 0.4, 0.6, 0.8]), typ)   # 0 = rarest fifth, 4 = most typical
        obs = per_image_overlap(Xa, Ya, args.k)
        rng = np.random.default_rng(0)
        shuf = np.mean([per_image_overlap(Xa[rng.permutation(n)], Ya, args.k) for _ in range(20)], axis=0)
        for q in range(5):
            m = quint == q
            rows["outskirts"].append({**info, "quintile": q, "typicality": typ[m].mean(), "overlap": obs[m].mean(),
                                      "overlap_shuffled": shuf[m].mean(), "excess": obs[m].mean() - shuf[m].mean()})
        print("  outskirts excess overlap, rare → typical: "
              + " ".join(f"{r['excess']:.3f}" for r in rows["outskirts"][-5:]), flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    for kind, rs in rows.items():
        with (out / f"playground_{kind}.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    print("\nsaved results/playground_croquis.csv, playground_diet.csv, playground_outskirts.csv")


if __name__ == "__main__":
    main()