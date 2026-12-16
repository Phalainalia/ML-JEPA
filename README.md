# Do good views make text-JEPAs see like vision? Calibrated convergence and steering

ML for Science project (EPFL CS-433, Fall 2026). Replicates the view recipes of text-JEPA
(Balestriero & LeCun, [prh-proof](https://github.com/galilai-group/prh-proof)) on Flickr30k, scores every model
against frozen DINOv2 with calibrated metrics (Gröger et al.), and tests whether a loss term can make
bad-view models converge like good-view models ("steering").

**Authors:** Ivan Dylevskiy, Fedor Mitirev, Diego Parra (EPFL emails in the submission form) · **Host lab:** Digital Humanities Laboratory (DHLAB) · **Report:** `report/`

## Main results (epoch 9, calibrated, mutual kNN with DINOv2)

| Run | mKNN | CKA | Share of good–bad gap recovered |
|---|---|---|---|
| Bad views (3 seeds) | 0.069 | 0.253 | 0% |
| Good views (3 seeds) | 0.152 | 0.367 | 100% |
| Bad + shape steering (sliced EMD, good teacher, λ=1) | 0.076 | 0.283 | ~24–30% global, <10% local |
| Bad + neighbour KL (good teacher, λ=1) | 0.148 | 0.366 | ~95–100% |
| Bad + neighbour KL (bad teacher, control) | 0.070 | 0.259 | ≈0% |

Steering runs use 1 seed, warm-up runs 2 seeds. Details and caveats are in the report.

## Repository layout

```
configs/            training configs (good / bad views)
src/platonic_jepa/  project code (training runner, helpers)
scripts/            train_steered.py (steering wrapper), night_runs.sh (all experiments),
                    summarize_runs.py (metrics -> CSV), playground.py, districts.py, relabel_results.py
notebooks/          JEPA_full_story.ipynb, JEPA_warmup.ipynb, JEPA_playground.ipynb  (figures, read the CSVs)
results/            CSVs written by the scripts (small, committed) and figures
report/             LaTeX source and PDF of the report
slides/             presentation exports (optional)
docs/               decisions.md, AI_USAGE.md, ETHICS.md
tests/              unit tests (python -m pytest)
```
`prh-proof/` is **not** copied here: it is cloned at a pinned commit by `scripts/setup_prh.sh` and never edited.
All steering is added through a wrapper (`scripts/train_steered.py`).

## Setup

```bash
conda env create -f environment.yml && conda activate jepa
pip install -e .
bash scripts/setup_prh.sh          # clones prh-proof at the pinned commit into ./prh-proof
```
Data (not in the repo): Flickr30k images and the Karpathy split file, path set in `configs/*.yaml`
(see `docs/decisions.md`). DINOv2 ViT-B/14 is downloaded automatically from `torch.hub`.

## Reproduce

All experiments are queued by one script (needs 1 GPU, edit GPU ids at the top):
```bash
export WANDB_MODE=offline OMP_NUM_THREADS=4
bash scripts/night_runs.sh steer       # also: metro, steer2, metro2, warmup, warmup_eval
python scripts/summarize_runs.py                      # part 1: views -> results/summary_*.csv
python scripts/summarize_runs.py --part experiments   # part 2: steering + width
python scripts/summarize_runs.py --part warmup        # part 3: warm-up protocol
python scripts/playground.py && python scripts/districts.py
```
Then run the notebooks in `notebooks/` (they only read `results/` and draw figures, a few seconds each).
Defaults: 10 epochs, batch 64, lr 5e-4, λ_SIGReg 0.02, seeds 0–2. Metrics: k=10, 200 shuffles for the final
calibration (50 for curves).

## Citations

Balestriero & LeCun (JEPA views, arXiv 2610.39302; prh-proof) · Gröger et al. (calibrated metrics, arXiv 2602.14486) ·
Oquab et al. (DINOv2) · Young et al. (Flickr30k) · Karpathy & Fei-Fei (splits) · Bonneel et al. (sliced Wasserstein).
Full list in the report bibliography.

## AI usage and ethics

See `docs/AI_USAGE.md` and `docs/ETHICS.md` (also in the report appendix).
