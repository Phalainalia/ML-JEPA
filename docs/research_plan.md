# Research plan — draft

Three separate research contributions must not be conflated: JEPA view-recipe replication; richer convergence measurements; mechanistic shaping intervention.

| Stage | Main question | Minimum deliverable |
| --- | --- | --- |
| 0 — Protocol | What exactly are we reproducing? | Approved model/data/views/metrics/compute |
| 1 — Baseline | How do view recipes change representations? | Matched good vs bad JEPA runs, checkpoints |
| 2 — Metrics | Do results hold under local and null-calibrated alignment measures? | Identically ordered held-out embeddings and score curves |
| 3 — Shaping | Can shaping improve a bad-view run without spurious probe suppression? | Shaped vs unshaped controlled comparison |
| 4 — Synthesis | Does convergence improve, at what compute cost? | Plots, uncertainty, reproducibility appendix |

## Planned experiment matrix

| ID | View recipe | Shaping | Evaluation |
| --- | --- | --- | --- |
| G0 | Valid positive observations of same scene (to verify) | No | Baseline + extended |
| B0 | Bad views per exact paper definition (to verify) | No | Baseline + extended |
| B1 | Same B0 views | Yes | Baseline + extended + independent probes |
| C0 | Same B0 views | Non-mechanistic regularizer | Control |

Hold architecture, training budget, dataset size and evaluation examples fixed, insofar as possible. Report accuracy/alignment at matched steps and compute, and uncertainty across seeds.

## Supervisor decisions needed

1. Exact target subset of Balestriero et al. experiments, datasets and checkpoints.
2. True good/bad view pair recipes and pairing IDs.
3. Encoder, predictor, target update, JEPA objective and evaluation layer.
4. Reproduction metric definitions versus new Gröger-inspired metrics.
5. Available EPFL/IZAR allocation, hardware and GPU-hour budget.
6. Meaning of a target 'bad-view concept'; shaping penalty, target layers and independent probes.
