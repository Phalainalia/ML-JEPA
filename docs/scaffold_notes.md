# ML-JEPA: JEPA × Platonic Representation Hypothesis

Early-stage research scaffold for an EPFL project studying how JEPA view-pair recipes affect representation convergence, extending convergence measurements, and investigating whether mechanistic shaping can improve training with poor views.

**Status: scaffold, not a paper reproduction.** Configuration examples, two exploratory NumPy metrics, unit tests, and documentation are included. Good/bad Flickr view recipes follow prh-proof (docs/views.md); training is delegated to prh-proof. Mechanistic shaping is intentionally not implemented yet. The exact data and training recipe must be selected before running experiments.

## Research stages

1. **Baseline:** Reproduce selected comparisons of good versus bad view recipes from Balestriero et al., https://arxiv.org/abs/2610.39302.
2. **Measurement:** Extend the representation-convergence evaluation, informed by Gröger et al., https://arxiv.org/abs/2602.14486.
3. **Intervention:** Investigate whether mechanistic shaping helps a bad-view JEPA recover alignment. See https://www.goodfire.com/research/mechanistic-shaping.

These are research goals, not experimental conclusions. The current metrics are illustrative and are **not** paper-exact implementations.

## Project layout

- configs/: example good-view, bad-view, and bad-view + shaping configurations (most training details are TBD).
- src/platonic_jepa/metrics/: working prototype Procrustes similarity, neighbor overlap, and permutation-null calibration.
- src/platonic_jepa/views/: Flickr30k caption loader and readable good/bad text views (copy of prh-proof's recipe; see docs/views.md).
- src/platonic_jepa/embeddings/: frozen DINOv2 Flickr embeddings and a reader for prh-proof runs (docs/embeddings.md).
- src/platonic_jepa/metrics/: six convergence metrics (convergence.py) and Gröger calibration (groger_calibration.py), next to the first prototypes.
- src/platonic_jepa/evaluate.py, baselines.py: compare any X folder with Y; stand-in X's to test the metrics.
- scripts/playground_dino.py / playground_plotly.py: one image through DINOv2, step by step (static / interactive).
- docs/overview.html: start here, the map of the whole project (open in a browser).
- src/platonic_jepa/training/: turns a config into the exact prh-proof `train.py` command (training itself runs in prh-proof).
- src/platonic_jepa/steering/: explicit mechanistic-shaping integration placeholder.
- docs/: research plan, decision log, metric caveats, cluster checklist, and run-log template.
- scripts/: toy metric smoke demonstration.
- tests/: basic unit tests.
- AGENTS.md: scientific and coding conventions for assistants.

## Local setup (CPU)

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e '.[dev]'
    pytest -q
    python -m platonic_jepa validate-config configs/good_views.yaml
    python scripts/metric_smoke.py
    python -m platonic_jepa show-views                              # bad views of an example item
    python -m platonic_jepa train-command configs/bad_views.yaml    # paper's bad-view Flickr command
    pip install -e '.[vision]' && python -m platonic_jepa embed-dino --flickr-dir data/flickr30k   # DINOv2 image side
    python scripts/playground_dino.py --index 0                     # learn the pipeline on one image
    python -m platonic_jepa make-baselines                          # stand-in X's
    python -m platonic_jepa evaluate --x runs/baselines/tfidf --n-perm 50   # metrics table

Validation checks YAML structure only; a config with TBD fields **cannot** be used to train a model. No GPU framework is installed by default.

## Before first training run

- [ ] Confirm dataset, provenance, splits, and pairing keys.
- [ ] Precisely define the *good* and *bad* view samplers.
- [ ] Confirm architecture, objective, target update rule, and reproducibility target.
- [ ] Establish EPFL compute allocation and an appropriate pinned PyTorch/CUDA stack.
- [ ] Implement one minimal baseline with checkpoints and held-out representations.
- [ ] Verify paper-specific evaluation metrics and null-calibration assumptions.
- [ ] Define shaping penalty, probe evaluation and unshaped controls.

Record choices and deviations in docs/decisions.md. Use the same held-out sample IDs when comparing representation spaces. Never commit data, checkpoints, credentials or cluster secrets.
