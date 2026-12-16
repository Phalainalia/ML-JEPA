"""Playground: one Flickr image, through DINOv2, to its nearest neighbours.

Run from the ML-JEPA-main folder:
    python scripts/playground_dino.py              # image number 0 of val+test
    python scripts/playground_dino.py --index 42   # another image (0..2013)
    python scripts/playground_dino.py --k 5        # more neighbours

It prints each step in the terminal, then opens one figure with:
    the image and its 5 captions | its 768-number DINOv2 embedding | its nearest images.
The figure is also saved to results/playground_<index>.png.

Needs: data/flickr30k (images + CSV) and runs/ref/flickr_dinov2 (from embed-dino).
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from platonic_jepa.embeddings import last_embeddings
from platonic_jepa.embeddings.dinov2 import image_transform, load_dinov2, pick_device
from platonic_jepa.views import load_flickr

FLICKR = "data/flickr30k"
DINO_RUN = "runs/ref/flickr_dinov2"

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, default=0, help="which val/test image (0..2013)")
parser.add_argument("--k", type=int, default=4, help="how many neighbours to show")
args = parser.parse_args()


def image_path(item):
    return f"{FLICKR}/flickr30k-images/{item['filename']}"


# 1. THE DATASET -------------------------------------------------------------
items = load_flickr(f"{FLICKR}/flickr_annotations_30k.csv", ("val", "test"))
item = items[args.index]
print(f"1. dataset row {args.index}/{len(items)}: pair_id {item['pair_id']}, {item['split']}, {len(item['captions'])} captions")

# 2. THE IMAGE -> TENSOR -----------------------------------------------------
image = Image.open(image_path(item)).convert("RGB")
x = image_transform()(image).unsqueeze(0)          # resize 256 -> crop 224 -> normalize, batch of 1
print(f"2. image {image.size} pixels -> tensor {tuple(x.shape)}")

# 3. DINOv2 ------------------------------------------------------------------
device = pick_device()
net = load_dinov2().to(device)                     # real pretrained weights (cached after the 1st run)
with torch.no_grad():
    emb = net(x.to(device)).cpu()[0]               # the CLS token: 768 numbers
print(f"3. DINOv2 on {device}: embedding {tuple(emb.shape)}, norm {emb.norm():.2f}")

# 4. THE SAVED 2,014 EMBEDDINGS ----------------------------------------------
Y, pair_id, _ = last_embeddings(DINO_RUN)
row = (pair_id == item["pair_id"]).nonzero().item()
check = torch.nn.functional.cosine_similarity(emb.double(), Y[row], dim=0).item()
print(f"4. saved Y {tuple(Y.shape)}; our image is row {row}; cosine(live, saved) = {check:.4f}")

# 5. NEAREST NEIGHBOURS ------------------------------------------------------
Yn = torch.nn.functional.normalize(Y, dim=1)       # length 1 -> dot product = cosine
sims = Yn @ Yn[row]
sims[row] = -1                                     # not the image itself
best = sims.topk(args.k)
by_id = {it["pair_id"]: it for it in items}
neighbours = [(by_id[int(pair_id[j])], s.item()) for s, j in zip(best.values, best.indices)]
print("5. nearest images:")
for it, s in neighbours:
    print(f"   cos {s:.3f}  {it['captions'][0]}")

# THE FIGURE -----------------------------------------------------------------
fig = plt.figure(figsize=(15, 10), constrained_layout=True)
grid = fig.add_gridspec(3, args.k, height_ratios=[1.4, 0.55, 1.1])
fig.suptitle(f"Flickr30k image {args.index}  ·  pair_id {item['pair_id']}  ·  {item['split']} split",
             fontsize=15, fontweight="bold")

# row 1, left: the image
ax = fig.add_subplot(grid[0, : args.k // 2])
ax.imshow(image)
ax.set_title(f"{item['filename']}  ({image.size[0]}×{image.size[1]} px)")
ax.axis("off")

# row 1, right: its captions
ax = fig.add_subplot(grid[0, args.k // 2:])
ax.axis("off")
text = "The 5 captions (never seen by DINOv2)\n\n" + "\n\n".join(
    f"{i}.  " + textwrap.fill(c, 60, subsequent_indent="     ") for i, c in enumerate(item["captions"]))
ax.text(0, 1, text, va="top", fontsize=11, family="sans-serif")

# row 2: the embedding
ax = fig.add_subplot(grid[1, :])
values = emb.numpy()
ax.bar(range(len(values)), values, width=1.0, color=["#0a5cff" if v >= 0 else "#e6261f" for v in values])
ax.set_xlim(0, len(values))
ax.set_title(f"DINOv2 embedding: {len(values)} numbers (CLS token)   ·   norm {emb.norm():.1f}   ·   "
             f"cosine with the saved copy = {check:.4f}", fontsize=11)
ax.set_xlabel("coordinate")
ax.set_ylabel("value")

# row 3: nearest neighbours
for col, (it, s) in enumerate(neighbours):
    ax = fig.add_subplot(grid[2, col])
    ax.imshow(Image.open(image_path(it)).convert("RGB"))
    ax.set_title(f"neighbour {col + 1}  ·  cos {s:.3f}", fontsize=11)
    ax.set_xlabel(textwrap.fill(it["captions"][0], 38), fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

out = Path("results") / f"playground_{args.index}.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(f"\nfigure saved to {out}")
plt.show()
