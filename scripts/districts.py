"""Symmetric croquis ("districts"): do the text model and DINOv2 draw the same districts?

Run from the ML-JEPA folder, with the environment active (CPU only, a few minutes per run):
    python -u scripts/districts.py

For k = 4, 16, 64, 256, 1024, both spaces are cut into k clusters (k-means), separately. Then we ask how well the
two partitions agree: are images that share a district in DINOv2 also in the same district in the text space?
Agreement is the adjusted Rand index (ARI): 1 = identical partitions, 0 = what random partitions would give.
Unlike the one-sided croquis, nothing is collapsed onto a point, so there are no ties between neighbours.

Calibrated like the other metrics: the text labels are shuffled 50 times; tau is the 95% level of those shuffled
scores and cal = max((ari - tau) / (1 - tau), 0).                       -> results/playground_districts.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from platonic_jepa.embeddings import last_embeddings, load_embeddings
from playground import K_STATIONS, kmeans
from summarize_runs import OLD_GOOD_RUN, REFERENCE, aligned, find_runs


def ari(a, b):
    """Adjusted Rand index between two partitions (label arrays of the same length)."""
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)                          # how many images each pair of districts shares
    pairs = lambda x: (x * (x - 1) / 2).sum()            # number of pairs inside groups of these sizes
    both, in_a, in_b, total = pairs(table), pairs(table.sum(1)), pairs(table.sum(0)), len(a) * (len(a) - 1) / 2
    expected = in_a * in_b / total                       # pairs together in both, by chance
    return (both - expected) / ((in_a + in_b) / 2 - expected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=50, help="shuffles for the calibration (at least 20)")
    args = ap.parse_args()
    Y, y_ids, _ = last_embeddings(REFERENCE)
    runs = [r for r in find_runs("views") + find_runs("experiments") if r[0] != OLD_GOOD_RUN]
    rng = np.random.default_rng(0)
    rows, dino = [], {}
    for name, group, recipe, seed, arch, run_dir in runs:
        epochs = load_embeddings(run_dir)
        X, x_ids, _ = epochs[max(epochs)]
        Xa, Ya = aligned(X, x_ids, Y, y_ids)
        print(f"\n{recipe} seed {seed}", flush=True)
        for k in [k for k in K_STATIONS if k < len(Xa)]:
            if k not in dino:
                dino[k] = kmeans(Ya, k, seed=0)[1]           # DINOv2's districts, the same for every run
            text = kmeans(Xa, k, seed=seed)[1]
            raw = ari(text, dino[k])
            null = np.array([ari(rng.permutation(text), dino[k]) for _ in range(args.n_perm)])
            tau = np.sort(np.append(null, raw))[int(np.ceil(0.95 * (args.n_perm + 1))) - 1]
            cal = max((raw - tau) / (1 - tau), 0.0)
            rows.append({"run": name, "group": group, "recipe": recipe, "seed": seed, "arch": arch,
                         "k": k, "ari": raw, "tau": tau, "cal": cal})
            print(f"  k={k:<5} ARI {raw:.3f}  tau {tau:.3f}  cal {cal:.3f}", flush=True)
    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out / "playground_districts.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved results/playground_districts.csv")


if __name__ == "__main__":
    main()