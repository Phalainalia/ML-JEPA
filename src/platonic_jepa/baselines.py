"""Stand-in X's with known answers, to test the metrics before the JEPA runs exist.

    dinov2_noisy  DINOv2 itself, randomly rotated + noise      -> should align strongly (positive control)
    tfidf         word counts of each image's first caption     -> a real text model, no training
    random        Gaussian noise                                -> calibrated score ~ 0

Each is saved like a training run (prh-proof layout), so ``evaluate`` reads
them exactly as it will read the good- and bad-view runs.
"""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .embeddings import last_embeddings, save_embeddings
from .views import load_flickr


def tfidf(texts, min_count=2):
    """TF-IDF vectors of ``texts`` (rows), written out by hand.

    tf  = how often a word appears in this caption
    idf = log(N / number of captions containing the word): rare words weigh more
    Words seen in fewer than ``min_count`` captions are dropped.
    """
    docs = [re.findall(r"[a-z]+", t.lower()) for t in texts]
    doc_freq = Counter(w for d in docs for w in set(d))
    vocab = sorted(w for w, c in doc_freq.items() if c >= min_count)
    index = {w: j for j, w in enumerate(vocab)}
    n = len(docs)
    M = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            if w in index:
                M[i, index[w]] = c * math.log(n / doc_freq[w])
    return M


def make_baselines(flickr_dir, dino_dir="runs/ref/flickr_dinov2", out_root="runs/baselines", seed=0):
    """Write the three stand-ins, aligned to the DINOv2 rows (same pair_ids)."""
    rng = np.random.default_rng(seed)
    Y, pair_id, is_test = last_embeddings(dino_dir)
    Y = Y.numpy()
    n, d = Y.shape

    # 1. DINOv2 rotated + noise. The noise is scaled to how much images differ
    #    from each other (spread around each coordinate's mean), at half that size.
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    spread = (Y - Y.mean(axis=0)).std()
    noisy = Y @ Q + 0.5 * spread * rng.normal(size=Y.shape)

    # 2. TF-IDF of the first caption of each of the same images
    first = {it["pair_id"]: it["captions"][0]
             for it in load_flickr(Path(flickr_dir) / "flickr_annotations_30k.csv", ("val", "test"))}
    words = tfidf([first[int(p)] for p in pair_id])

    # 3. pure noise
    noise = rng.normal(size=(n, 256))

    for name, X in (("dinov2_noisy", noisy), ("tfidf", words), ("random", noise)):
        save_embeddings(Path(out_root) / name, torch.tensor(X, dtype=torch.float32), pair_id, is_test)
        print(f"saved {name:<13} {X.shape} to {Path(out_root) / name}")
