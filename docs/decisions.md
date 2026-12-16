# Research decision log

Record key decisions *before* expensive experiments.

| Date | Decision | Alternatives | Evidence | Owner | Status |
| --- | --- | --- | --- | --- | --- |
| 2026-12-01 | Dataset: Flickr30k, Karpathy split, prh-proof CSV format; pairing key `img_id`; held-out = val (1,014) + test (1,000), first caption | COCO, Recap | prh-proof docs/data.md, docs/reproduce.md Sec. 3 | Angel | Decided |
| 2026-12-01 | View recipes = prh-proof Flickr arms: good `text-cap` (`--caption-views`), bad `text` (no flag); 2 global (50–100%) + 6 local (15–50%) spans, 15% mask, max 64 tokens | Own sampler | prh/views.py, prh/data.py | Angel | Decided |
| 2026-12-01 | Training is run by prh-proof `train.py` (not re-implemented): TextEncoder small (384), LeJEPA λ=0.02, AdamW lr 5e-4, batch 256, 200 epochs, seed 0; ML-JEPA only builds the command (`training/runner.py`) | Own training loop | Paper reproduction must match the authors' code | Angel | Decided |
| 2026-12-01 | Known deviation: `views/text_views.py` tokenizes on spaces for readability; prh-proof uses bert-base-uncased WordPiece. It is for inspection/tests only, training uses prh-proof | — | — | Angel | Noted |
| 2026-12-01 | Image reference: frozen DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`), CLS token, resize 256 / crop 224, on Flickr val+test (2,014); saved in prh-proof's embedding layout | DINOv3, CLS+avg | prh-proof `evaluate.py embed dinov2`, `prh/features.py` | Angel | Decided |
| 2026-12-02 | Metrics: mKNN, cycle-kNN, CKNNA, unbiased CKA, RSA, Procrustes on centred + L2-normalised rows, k=10; Gröger calibration (Y-row shuffles, α=0.05, τ order statistic, rescaled score); controls: noisy DINOv2 (positive), TF-IDF, random (null) | Prototype z-score null only | Gröger et al.; CKNNA/cycle-kNN per Huh et al. code, to check vs Gröger App. B | Angel | Decided (k, n_perm to confirm) |
| TBD | EPFL cluster / compute budget | TBD | TBD | TBD | Open |
| TBD | Shaping concept, penalty and probes | TBD | TBD | TBD | Open |

Do not interpret TBD in example YAML files as a runnable default.
| 2026-12-04 | Good-view run on dhlabsrv1 = prh-proof `20261130/143340/4ce8c9f565c2`: small, 10 epochs, batch 64, val every 2, seed 0, full Flickr train set; precision 32-true (no GPU found?). Configs now copy these settings so the bad run matches (paper: batch 256, 200 epochs) | Paper settings | Fair good-vs-bad comparison needs identical settings | Angel | Decided |
