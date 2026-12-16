"""Refresh the run labels in every results/*.csv from the runs' hparams, without recomputing any metric.

Run from the ML-JEPA folder:   python scripts/relabel_results.py
Labels come from summarize_runs.describe(), so e.g. the base reruns with lr 1e-4 become "good · base (lr 0.0001)".
Only the 'recipe' (and 'group') columns change; every number stays as it is. Prints each change it makes.
"""

import csv
from pathlib import Path

from summarize_runs import RUNS, describe, read_hparams

changed, shown = 0, set()
for path in sorted(Path("results").glob("*.csv")):
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    if not rows or "run" not in rows[0] or "recipe" not in rows[0]:
        continue
    labels = {}
    for row in rows:
        run = row["run"]
        if run not in labels:
            _, group, recipe = describe(run, read_hparams(RUNS / run))
            labels[run] = (group, recipe)
        group, recipe = labels[run]
        if row["recipe"] != recipe and not row["recipe"].startswith("good (Nov 30)"):
            if (path.name, run) not in shown:
                print(f"{path.name}: {run}: '{row['recipe']}' -> '{recipe}'")
                shown.add((path.name, run))
            row["recipe"] = recipe
            if "group" in row:
                row["group"] = group
            changed += 1
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(f"{changed} rows relabelled" if changed else "nothing to relabel: check that hparams.yaml of the lr 1e-4 runs has an 'lr:' line")