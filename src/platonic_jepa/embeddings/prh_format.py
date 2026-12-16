"""Read and write embeddings in prh-proof's file layout.

prh-proof's training runs (good AND bad) write their validation embeddings as
    <run_dir>/embeddings/validation_epoch=<e>_batch=<b>_device=<d>.pt
each file a dict with "embedding", "proj", "pair_id" and "is_test".
Frozen models (DINOv2) are saved the same way, as a single epoch 0.

Using one layout for everything means one loader reads the good run, the bad
run and DINOv2 identically, and prh-proof's own ``evaluate.py align`` can read
our DINOv2 files too.
"""

import re
from collections import defaultdict
from pathlib import Path

import torch


def save_embeddings(out_dir, embedding, pair_id, is_test):
    """Write one frozen set of embeddings as prh-proof's epoch 0."""
    folder = Path(out_dir) / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "embedding": embedding,
        "proj": embedding,                       # frozen models have no projector
        "pair_id": torch.as_tensor(pair_id),
        "is_test": torch.as_tensor(is_test),
    }
    torch.save(data, folder / "validation_epoch=0_batch=0_device=0.pt")


def load_embeddings(run_dir, key="embedding"):
    """``{epoch: (features, pair_id, is_test)}`` for one run, rows sorted by pair_id.

    Same steps as prh-proof's ``prh/features.py: load_embeddings``:
    gather all files of an epoch, sort rows by pair_id, drop duplicate rows
    (multi-GPU runs pad the validation set). Epoch 0 of a training run is the
    random initialization. ``key``: "embedding" (backbone, what we compare)
    or "proj" (the projector used by the loss).
    """
    files = list(Path(run_dir).rglob("validation_epoch=*_batch=*.pt"))
    if not files:
        raise FileNotFoundError(f"no embedding files under {run_dir}")
    if len({f.parent for f in files}) != 1:
        raise ValueError(f"{run_dir} must hold the embeddings of exactly one run")

    by_epoch = defaultdict(list)
    for f in files:
        epoch = int(re.search(r"epoch=(\d+)", f.name)[1])
        by_epoch[epoch].append(torch.load(f, map_location="cpu"))

    out = {}
    for epoch, parts in sorted(by_epoch.items()):
        feats = torch.cat([p[key] for p in parts])
        pair_id = torch.cat([p["pair_id"] for p in parts])
        is_test = torch.cat([p["is_test"] for p in parts])
        order = pair_id.argsort()
        keep = torch.ones(len(order), dtype=torch.bool)
        keep[1:] = pair_id[order][1:] != pair_id[order][:-1]       # drop duplicates
        order = order[keep]
        out[epoch] = (feats[order].double(), pair_id[order], is_test[order].bool())
    return out


def last_embeddings(run_dir, key="embedding"):
    """``(features, pair_id, is_test)`` of the last saved epoch."""
    epochs = load_embeddings(run_dir, key)
    return epochs[max(epochs)]
