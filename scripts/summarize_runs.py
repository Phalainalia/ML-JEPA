"""Calibrated convergence to DINOv2 for every prh-proof run: views over seeds, EMD steering, metro (width).

Run from the ML-JEPA folder, with the environment active:
    python scripts/summarize_runs.py                       # part 1: good vs bad views (as before)
    python scripts/summarize_runs.py --n-perm 1000         #   final numbers for the report
    python scripts/summarize_runs.py --part experiments    # part 2: steering + metro runs (needs part 1 first)
    python scripts/summarize_runs.py --part warmup         # part 3: the warm-up runs

Part 1, views (unchanged): the small good/bad runs of plain prh-proof
  1. finds every prh-proof run with all saved epochs (0 1 3 5 7 9), reads its
     recipe (caption_views 1.0 = good, 0.0 = bad) and seed from hparams.yaml;
  2. last epoch: six metrics, calibrated, for every run  -> results/summary_runs.csv
  3. every saved epoch: calibrated mutual kNN             -> results/summary_curves.csv
  4. prints mean ± std per recipe and draws the curve     -> results/curves_mknn.png
  The team's first good run (other code version and environment) is reported
  separately as "good (Nov 30)" and is not averaged with the others.

Part 3, warmup: runs that start from a warm-up checkpoint (scripts/train_steered.py --init-from), e.g.
  "warm-up → bad", "warm-up → bad + shape, good teacher (λ=1)"   -> results/warmup_runs.csv, warmup_curves.csv
  Plots and explanations: notebooks/JEPA_warmup.ipynb

Part 2, experiments (never touches the part-1 files)
  steering: runs launched by scripts/train_steered.py (ot_teacher in hparams.yaml),
            labelled e.g. "bad → good teacher (λ=0.2)"; the teacher's recipe is read from its own run
  metro:    plain runs with another width (arch tiny / base / large), labelled e.g. "good · tiny"
  Same metrics and shuffles as part 1                    -> results/experiments_runs.csv, experiments_curves.csv
  The small good/bad runs from part 1 are the references -> results/curves_steering.png, metro_width.png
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
WIDTH = {"tiny": 192, "small": 384, "base": 768, "large": 1024}   # prh.models.ARCH: embedding width
HPARAMS = ("caption_views", "seed", "epochs", "arch", "ot_teacher", "ot_weight", "ot_loss", "lr", "init_from")


def read_hparams(run_dir):
    """The few hparams.yaml lines we need, as text (see HPARAMS)."""
    values = {}
    for line in (run_dir / "hparams.yaml").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in HPARAMS:
            values[key] = value.strip().strip("'\"")
    return values


def describe(name, h):
    """(part, group, recipe) of a run from its hparams.

    views:    small width, plain prh-proof         -> "good" / "bad" (the labels used so far)
    steering: launched by train_steered.py         -> "bad → good teacher (λ=0.2)", "bad → good teacher, neighbours (λ=1)"
    metro:    plain prh-proof with another width   -> "good · tiny"
    """
    views = "good" if float(h["caption_views"]) > 0 else "bad"
    if h.get("init_from", "null") not in ("", "null", "None"):              # warm-up experiment (part 3)
        label = f"warm-up → {views}"
        if h.get("ot_teacher", "null") not in ("", "null", "None"):
            t = read_hparams(Path(h["ot_teacher"]).parents[1])
            teacher = "good" if float(t["caption_views"]) > 0 else "bad"
            kind = "neighbours" if h.get("ot_loss", "sliced") == "neighbours" else "shape"
            label += f" + {kind}, {teacher} teacher (λ={float(h['ot_weight']):g})"
        return "warmup", "warmup", label
    if h.get("ot_teacher", "null") not in ("", "null", "None"):
        teacher_run = Path(h["ot_teacher"]).parents[1]           # <run>/checkpoints/epoch=9-....ckpt
        t = read_hparams(teacher_run) if (teacher_run / "hparams.yaml").exists() else {}
        teacher = ("good" if float(t["caption_views"]) > 0 else "bad") if "caption_views" in t else "?"
        kind = "" if h.get("ot_loss", "sliced") == "sliced" else ", neighbours"   # older runs: sliced
        return "experiments", "steering", f"{views} → {teacher} teacher{kind} (λ={float(h['ot_weight']):g})"
    arch = h.get("arch", "small")
    if arch != "small":
        lr = float(h.get("lr", 5e-4))
        variant = "" if abs(lr - 5e-4) < 1e-12 else f" (lr {lr:g})"   # reruns with another learning rate
        return "experiments", "metro", f"{views} · {arch}{variant}"
    if name == OLD_GOOD_RUN:
        return "views", "views", "good (Nov 30)"
    return "views", "views", views


def find_runs(part):
    """[(name, group, recipe, seed, arch, run_dir)] for every complete run of the chosen part."""
    runs = []
    for run_dir in sorted(RUNS.glob("*/*/*")):
        name = str(run_dir.relative_to(RUNS))
        saved = {int(f.name.split("=")[1].split("_")[0])
                 for f in (run_dir / "embeddings").glob("validation_epoch=*")}
        if not (run_dir / "hparams.yaml").exists() or not NEEDED_EPOCHS <= saved:
            print(f"skip {name} (incomplete)")
            continue
        h = read_hparams(run_dir)
        run_part, group, recipe = describe(name, h)
        if run_part == part:
            runs.append((name, group, recipe, int(h["seed"]), h.get("arch", "small"), run_dir))
    return runs


def aligned(X, x_ids, Y, y_ids):
    """Rows of X and Y for the same images (matched by pair_id)."""
    pos = {int(p): i for i, p in enumerate(x_ids)}
    rows = [(pos[int(p)], j) for j, p in enumerate(y_ids) if int(p) in pos]
    ix, iy = zip(*rows)
    return prepare(X[list(ix)].numpy()), prepare(Y[list(iy)].numpy())


def evaluate_runs(runs, args):
    """Six calibrated metrics at the last epoch + calibrated mKNN at every saved epoch, for each run."""
    Y, y_ids, _ = last_embeddings(REFERENCE)
    final_rows, curve_rows = [], []
    for name, group, recipe, seed, arch, run_dir in runs:
        epochs = load_embeddings(run_dir)
        info = {"run": name, "group": group, "recipe": recipe, "seed": seed, "arch": arch}

        # last epoch, all six metrics
        X, x_ids, _ = epochs[max(epochs)]
        Xa, Ya = aligned(X, x_ids, Y, y_ids)
        print(f"\n{recipe} seed {seed}: {len(Xa)} images, epoch {max(epochs)}")
        for metric, (fn, family) in all_metrics(args.k).items():
            r = calibrate(fn, Xa, Ya, n_perm=args.n_perm)
            final_rows.append({**info, "metric": metric, "family": family,
                               "raw": r["raw"], "tau": r["tau"], "p": r["p"], "cal": r["cal"]})
            print(f"  {metric:<11} raw {r['raw']:.3f}  cal {r['cal']:.3f}  p {r['p']:.3f}")

        # every saved epoch, calibrated mutual kNN only
        for epoch, (X, x_ids, _) in sorted(epochs.items()):
            Xa, Ya = aligned(X, x_ids, Y, y_ids)
            r = calibrate(lambda a, b: mutual_knn(a, b, args.k), Xa, Ya, n_perm=args.n_perm_curve)
            curve_rows.append({**info, "epoch": epoch, "mknn_raw": r["raw"], "mknn_cal": r["cal"]})
        print("  curve: " + " ".join(f"e{c['epoch']}={c['mknn_cal']:.3f}" for c in curve_rows if c["run"] == name))
    return final_rows, curve_rows


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Rows of a summary CSV, with numbers as numbers; older files get group 'views' and arch 'small'."""
    rows = []
    with path.open() as fp:
        for row in csv.DictReader(fp):
            for key in ("raw", "tau", "p", "cal", "mknn_raw", "mknn_cal"):
                if key in row:
                    row[key] = float(row[key])
            for key in ("seed", "epoch"):
                if key in row:
                    row[key] = int(row[key])
            row.setdefault("group", "views")
            row.setdefault("arch", "small")
            rows.append(row)
    return rows


def table(final_rows, recipes, metrics, title):
    """Mean ± std over seeds of each calibrated metric, one column per recipe."""
    print(f"\n=== {title} ===")
    print(f"{'metric':<12}" + "".join(f"{r:>30}" for r in recipes))
    for metric in metrics:
        cells = []
        for recipe in recipes:
            v = np.array([row["cal"] for row in final_rows if row["recipe"] == recipe and row["metric"] == metric])
            cells.append("—" if len(v) == 0 else f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f} (n={len(v)})")
        print(f"{metric:<12}" + "".join(f"{c:>30}" for c in cells))


def mean_curve(curve_rows, recipe):
    """(epochs, mean calibrated mKNN over seeds, number of seeds) of one recipe."""
    seeds = sorted({c["seed"] for c in curve_rows if c["recipe"] == recipe})
    curves = []
    for seed in seeds:
        pts = sorted((c["epoch"], c["mknn_cal"]) for c in curve_rows if c["recipe"] == recipe and c["seed"] == seed)
        ep, val = zip(*pts)
        curves.append(val)
    return ep, np.mean(curves, axis=0), len(seeds)


def part_views(args, out):
    """Part 1, as before: good vs bad views (small), seeds averaged."""
    runs = find_runs("views")
    print(f"\n{len(runs)} complete runs:")
    for name, _, recipe, seed, _, _ in runs:
        print(f"  {recipe:<14} seed {seed}  {name}")
    final_rows, curve_rows = evaluate_runs(runs, args)
    write_csv(out / "summary_runs.csv", final_rows)
    write_csv(out / "summary_curves.csv", curve_rows)

    recipes = ["good", "bad", "good (Nov 30)"]
    table(final_rows, recipes, all_metrics(args.k), f"calibrated scores, last epoch, mean ± std over seeds ({args.n_perm} shuffles)")

    # the curve: each seed thin, the mean thick
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"good": "#0a5cff", "bad": "#e6261f", "good (Nov 30)": "#8a8a8a"}
    for recipe in recipes:
        seeds = sorted({c["seed"] for c in curve_rows if c["recipe"] == recipe})
        if not seeds:
            continue
        for seed in seeds:
            pts = sorted((c["epoch"], c["mknn_cal"]) for c in curve_rows if c["recipe"] == recipe and c["seed"] == seed)
            ax.plot(*zip(*pts), color=colors[recipe], alpha=0.3, linewidth=1)
        ep, mean, n = mean_curve(curve_rows, recipe)
        style = "--" if recipe == "good (Nov 30)" else "-"
        ax.plot(ep, mean, color=colors[recipe], linewidth=2.5, linestyle=style, marker="o", label=f"{recipe} (n={n})")
    ax.set_xlabel("epoch (0 = untrained)")
    ax.set_ylabel("calibrated mutual kNN vs DINOv2")
    ax.set_title("Text JEPA vs DINOv2 on Flickr30k: good vs bad views")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves_mknn.png", dpi=150)
    print(f"\nsaved {out / 'summary_runs.csv'}, {out / 'summary_curves.csv'}, {out / 'curves_mknn.png'}")


def part_experiments(args, out):
    """Part 2: steering and metro runs, compared with the part-1 references (small good / bad)."""
    if not (out / "summary_runs.csv").exists() or not (out / "summary_curves.csv").exists():
        raise SystemExit("run part 1 first (python scripts/summarize_runs.py): its good/bad runs are the references")
    ref_final = [r for r in read_csv(out / "summary_runs.csv") if r["recipe"] in ("good", "bad")]
    ref_curve = [r for r in read_csv(out / "summary_curves.csv") if r["recipe"] in ("good", "bad")]

    runs = find_runs("experiments")
    print(f"\n{len(runs)} complete experiment runs:")
    for name, group, recipe, seed, _, _ in runs:
        print(f"  {group:<9} {recipe:<30} seed {seed}  {name}")
    final_rows, curve_rows = evaluate_runs(runs, args)
    write_csv(out / "experiments_runs.csv", final_rows)
    write_csv(out / "experiments_curves.csv", curve_rows)
    metrics = list(all_metrics(args.k))

    # steering: tables and the mKNN curve next to good / bad (means over their seeds)
    steer = sorted({r["recipe"] for r in final_rows if r["group"] == "steering"})
    if steer:
        table(ref_final + final_rows, ["good", "bad", *steer], metrics, "steering: calibrated scores, last epoch")
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for recipe, color in (("good", "#0a5cff"), ("bad", "#e6261f")):
            ep, mean, n = mean_curve(ref_curve, recipe)
            ax.plot(ep, mean, color=color, linewidth=2.5, marker="o", label=f"{recipe} views (n={n})")
        for recipe, color in zip(steer, ["#2a9d8f", "#e9a03b", "#7b5ea7", "#555555"]):
            ep, mean, n = mean_curve(curve_rows, recipe)
            ax.plot(ep, mean, color=color, linewidth=2, linestyle="--", marker="s", label=f"{recipe} (n={n})")
        ax.set_xlabel("epoch (0 = untrained)")
        ax.set_ylabel("calibrated mutual kNN vs DINOv2")
        ax.set_title("EMD steering of bad-view JEPAs")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "curves_steering.png", dpi=150)

    # metro: last-epoch scores against width, good and bad (small = the part-1 seeds)
    metro = [r for r in final_rows if r["group"] == "metro"]
    if metro:
        rows = [dict(r, recipe=f"{r['recipe']} · small") for r in ref_final] + metro
        for r in rows:  # "good · base (lr 0.0001)" -> views "good", arch "base", series "good (lr 0.0001)"
            views, rest = r["recipe"].split(" · ")
            r["arch_"], variant = (rest.split(" (", 1) + [""])[:2]
            r["series"] = views + (f" ({variant}" if variant else "")
        present = sorted({r["recipe"] for r in rows}, key=lambda n: (n.split(" · ")[0] != "good", WIDTH[n.split(" · ")[1].split(" (")[0]], n))
        print(f"\n=== metro: calibrated scores, last epoch ===")
        print(f"{'metric':<12}" + "".join(f"{n:>26}" for n in present))
        for metric in metrics:
            cells = []
            for n in present:
                v = np.array([r["cal"] for r in rows if r["recipe"] == n and r["metric"] == metric])
                cells.append(f"{v.mean():.3f} (n={len(v)})")
            print(f"{metric:<12}" + "".join(f"{c:>26}" for c in cells))

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        series = sorted({r["series"] for r in rows})
        for ax, metric in zip(axes, ["mutual_knn", "cka", "procrustes"]):
            for s_ in series:
                color = "#0a5cff" if s_.startswith("good") else "#e6261f"
                pts = []
                for arch, width in WIDTH.items():
                    v = [r["cal"] for r in rows if r["series"] == s_ and r["arch_"] == arch and r["metric"] == metric]
                    if v:
                        pts.append((width, np.mean(v), len(v)))
                if pts:
                    w, m, n = zip(*pts)
                    ls = "-" if "(" not in s_ else "--"
                    ax.plot(w, m, color=color, ls=ls, marker="o", linewidth=2, label=f"{s_} views")
                    for wi, mi, ni in pts:
                        ax.annotate(f"n={ni}", (wi, mi), textcoords="offset points", xytext=(4, 4), fontsize=7)
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(WIDTH.values()), [f"{a}\n{w}" for a, w in WIDTH.items()])
            ax.set_title(metric)
            ax.set_ylabel("calibrated, last epoch")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle("Metro experiment: convergence to DINOv2 vs model width (dashed = other learning rate)")
        fig.tight_layout()
        fig.savefig(out / "metro_width.png", dpi=150)
    print(f"\nsaved {out / 'experiments_runs.csv'}, {out / 'experiments_curves.csv'}"
          + (f", {out / 'curves_steering.png'}" if steer else "") + (f", {out / 'metro_width.png'}" if metro else ""))


def part_warmup(args, out):
    """Part 3: runs that started from a warm-up checkpoint (init_from in hparams). Plots: notebooks/JEPA_warmup."""
    runs = find_runs("warmup")
    print(f"\n{len(runs)} complete warm-up runs:")
    for name, _, recipe, seed, _, _ in runs:
        print(f"  {recipe:<50} seed {seed}  {name}")
    final_rows, curve_rows = evaluate_runs(runs, args)
    write_csv(out / "warmup_runs.csv", final_rows)
    write_csv(out / "warmup_curves.csv", curve_rows)
    recipes = sorted({r["recipe"] for r in final_rows})
    table(final_rows, recipes, list(all_metrics(args.k)), "warm-up runs: calibrated scores, last epoch")
    print(f"\nsaved {out / 'warmup_runs.csv'}, {out / 'warmup_curves.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["views", "experiments", "warmup"], default="views",
                    help="views: good vs bad (part 1); experiments: steering + metro (part 2); warmup: warm-up runs (part 3)")
    ap.add_argument("--n-perm", type=int, default=200, help="shuffles for the final table")
    ap.add_argument("--n-perm-curve", type=int, default=50, help="shuffles per curve point")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    # With alpha = 0.05 the threshold is the ceil(0.95 (K+1))-th smallest score; for K < 20
    # that is the observed score itself, so every calibrated score would be 0.
    if min(args.n_perm, args.n_perm_curve) < 20:
        ap.error("use at least 20 shuffles (--n-perm and --n-perm-curve)")
    out = Path("results")
    out.mkdir(exist_ok=True)
    {"views": part_views, "experiments": part_experiments, "warmup": part_warmup}[args.part](args, out)


if __name__ == "__main__":
    main()