"""Read Flickr30k captions (Karpathy split), in the same file format prh-proof uses.

prh-proof expects ``data/flickr30k/flickr_annotations_30k.csv`` with the columns
``filename``, ``img_id``, ``split`` and ``raw`` (a JSON list of the 5 captions).
This module only reads that table; it does not tokenize or build views.
"""

import csv
import json
from pathlib import Path


def load_flickr(csv_path, splits=("train",)):
    """Return one dict per image of the requested Karpathy splits.

    Each item looks like:
        {"pair_id": 1000092795, "filename": "1000092795.jpg",
         "split": "train", "captions": ["Two young guys ...", ...]}

    ``pair_id`` (Flickr's ``img_id``) is the key that later links a caption
    embedding to the same image's DINOv2 embedding.
    """
    items = []
    with Path(csv_path).open(encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["split"] not in splits:
                continue
            items.append({
                "pair_id": int(row["img_id"]),
                "filename": row["filename"],
                "split": row["split"],
                "captions": json.loads(row["raw"]),
            })
    return items
