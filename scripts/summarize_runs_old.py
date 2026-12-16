"""Good vs. bad views over seeds: final calibrated metrics and the mKNN training curve.

Run from the ML-JEPA folder, with the environment active:
    python scripts/summarize_runs.py                 # 200 shuffles (final), 50 (curves)
    python scripts/summarize_runs.py --n-perm 1000   # final numbers for the report

What it does
  1. finds every prh-proof run with all saved epochs (0 1 3 5 7 9), reads its
     recipe (caption_views 1.0 = good, 0.0 = bad) and seed from hparams.yaml;
  2. last epoch: six metrics, calibrated, for every run  -> results/summary_runs.csv
  3. every saved epoch: calibrated mutual kNN             -> results/summary_curves.csv
  4. prints mean ± std per recipe and draws the curve     -> results/curves_mknn.png
The team's first good run (other code version and environment) is reported
separately as "good (Nov 30)" and is not averaged with the others.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # no window needed on the server
import matplotlib.pyplot as plt
import numpy as np

from platonic_jepa.embeddings import last_embeddings, load_embeddings
from platonic_jepa.evaluate import prepare
from platonic_jepa.metrics.convergence import all_metrics, mutual_knn
from platonic_jepa.metrics.groger_calibration import calibrate

RUNS = Path("../prh-proof/runs/runs")
REFERENCE = Path("reference/flickr_dinov2")
OLD_GOOD_RUN = "20261130/143340/4ce8c9f565c2"
NEEDED_EPOCHS = {0, 1, 3, 5, 7, 9}


def read_hparams(run_dir):
    """The few hparams.yaml lines we need, as text: 'caption_views', 'seed', 'epochs'."""
    values = {}
    for line in (run_dir / "hparams.yaml").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("caption_views", "seed", "epochs"):
            values[key] = value.strip()
    return values


def find_runs():
    """[(name, recipe, seed, run_dir)] for every complete run."""
    runs = []
    for run_dir in sorted(RUNS.glob("*/*/*")):
        name = str(run_dir.relative_to(RUNS))
        saved = {int(f.name.split("=")[1].split("_")[0])
                 for f in (run_dir / "embeddings").glob("validation_epoch=*")}
        if not (run_dir / "hparams.yaml").exists() or not NEEDED_EPOCHS <= saved:
            print(f"skip {name} (incomplete)")
            continue
        h = read_hparams(run_dir)
        recipe = "good" if float(h["caption_views"]) > 0 else "bad"
        if name == OLD_GOOD_RUN:
            recipe = "good (Nov 30)"
        runs.append((name, recipe, int(h["seed"]), run_dir))
    return runs


def aligned(X, x_ids, Y, y_ids):
    """Rows of X and Y for the same images (matched by pair_id)."""
    pos = {int(p): i for i, p in enumerate(x_ids)}
    rows = [(pos[int(p)], j) for j, p in enumerate(y_ids) if int(p) in pos]
    ix, iy = zip(*rows)
    return prepare(X[list(ix)].numpy()), prepare(Y[list(iy)].numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200, help="shuffles for the final table")
    ap.add_argument("--n-perm-curve", type=int, default=50, help="shuffles per curve point")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    # With alpha = 0.05 the threshold is the ceil(0.95 (K+1))-th smallest score; for K < 20
    # that is the observed score itself, so every calibrated score would be 0.
    if min(args.n_perm, args.n_perm_curve) < 20:
        ap.error("use at least 20 shuffles (--n-perm and --n-perm-curve)")

    Y, y_ids, _ = last_embeddings(REFERENCE)
    runs = find_runs()
    print(f"\n{len(runs)} complete runs:")
    for name, recipe, seed, _ in runs:
        print(f"  {recipe:<14} seed {seed}  {name}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    final_rows, curve_rows = [], []

    for name, recipe, seed, run_dir in runs:
        epochs = load_embeddings(run_dir)

        # 2. last epoch, all six metrics
        X, x_ids, _ = epochs[max(epochs)]
        Xa, Ya = aligned(X, x_ids, Y, y_ids)
        print(f"\n{recipe} seed {seed}: {len(Xa)} images, epoch {max(epochs)}")
        for metric, (fn, family) in all_metrics(args.k).items():
            r = calibrate(fn, Xa, Ya, n_perm=args.n_perm)
            final_rows.append({"run": name, "recipe": recipe, "seed": seed, "metric": metric,
                               "family": family, "raw": r["raw"], "tau": r["tau"],
                               "p": r["p"], "cal": r["cal"]})
            print(f"  {metric:<11} raw {r['raw']:.3f}  cal {r['cal']:.3f}  p {r['p']:.3f}")

        # 3. every saved epoch, calibrated mutual kNN only
        for epoch, (X, x_ids, _) in sorted(epochs.items()):
            Xa, Ya = aligned(X, x_ids, Y, y_ids)
            r = calibrate(lambda a, b: mutual_knn(a, b, args.k), Xa, Ya, n_perm=args.n_perm_curve)
            curve_rows.append({"run": name, "recipe": recipe, "seed": seed, "epoch": epoch,
                               "mknn_raw": r["raw"], "mknn_cal": r["cal"]})
        print(f"  curve: " + " ".join(f"e{c['epoch']}={c['mknn_cal']:.3f}"
                                     for c in curve_rows if c["run"] == name))

    for path, rows in ((out / "summary_runs.csv", final_rows), (out / "summary_curves.csv", curve_rows)):
        with path.open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # 4a. mean ± std per recipe (calibrated, last epoch)
    recipes = ["good", "bad", "good (Nov 30)"]
    print(f"\n=== calibrated scores, last epoch, mean ± std over seeds ({args.n_perm} shuffles) ===")
    print(f"{'metric':<12}" + "".join(f"{r:>22}" for r in recipes))
    for metric in all_metrics(args.k):
        cells = []
        for recipe in recipes:
            v = np.array([row["cal"] for row in final_rows if row["recipe"] == recipe and row["metric"] == metric])
            cells.append("—" if len(v) == 0 else f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f} (n={len(v)})")
        print(f"{metric:<12}" + "".join(f"{c:>22}" for c in cells))

    # 4b. the curve: each seed thin, the mean thick
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"good": "#0a5cff", "bad": "#e6261f", "good (Nov 30)": "#8a8a8a"}
    for recipe in recipes:
        seeds = sorted({c["seed"] for c in curve_rows if c["recipe"] == recipe})
        if not seeds:
            continue
        curves = []
        for seed in seeds:
            pts = sorted((c["epoch"], c["mknn_cal"]) for c in curve_rows if c["recipe"] == recipe and c["seed"] == seed)
            ep, val = zip(*pts)
            curves.append(val)
            ax.plot(ep, val, color=colors[recipe], alpha=0.3, linewidth=1)
        style = "--" if recipe == "good (Nov 30)" else "-"
        ax.plot(ep, np.mean(curves, axis=0), color=colors[recipe], linewidth=2.5, linestyle=style,
                marker="o", label=f"{recipe} (n={len(seeds)})")
    ax.set_xlabel("epoch (0 = untrained)")
    ax.set_ylabel("calibrated mutual kNN vs DINOv2")
    ax.set_title("Text JEPA vs DINOv2 on Flickr30k: good vs bad views")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves_mknn.png", dpi=150)
    print(f"\nsaved {out / 'summary_runs.csv'}, {out / 'summary_curves.csv'}, {out / 'curves_mknn.png'}")


if __name__ == "__main__":
    main()
