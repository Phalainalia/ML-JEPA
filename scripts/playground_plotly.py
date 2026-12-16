"""Interactive playground (Plotly): one Flickr image, its DINOv2 embedding, its nearest images.

Run from the ML-JEPA-main folder:
    python scripts/playground_plotly.py              # image number 0 of val+test
    python scripts/playground_plotly.py --index 42   # another image (0..2013)

Opens an interactive page in your browser (hover for values, drag to zoom,
double-click to reset) and saves it to results/playground_<index>.html.
Same computation as playground_dino.py; only the display differs.

Needs: data/flickr30k (images + CSV) and runs/ref/flickr_dinov2 (from embed-dino).
"""

import argparse
import textwrap
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from PIL import Image
from plotly.subplots import make_subplots

from platonic_jepa.embeddings import last_embeddings
from platonic_jepa.embeddings.dinov2 import image_transform, load_dinov2, pick_device
from platonic_jepa.views import load_flickr

FLICKR = "data/flickr30k"
DINO_RUN = "runs/ref/flickr_dinov2"
K = 4                                   # neighbours shown (one per column)
INK, BLUE, RED, MUTED = "#101418", "#0a5cff", "#e6261f", "#6b7480"

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, default=0, help="which val/test image (0..2013)")
args = parser.parse_args()


def load_image(item, size=None):
    im = Image.open(f"{FLICKR}/flickr30k-images/{item['filename']}").convert("RGB")
    if size:
        im.thumbnail((size, size))      # smaller copy for the page
    return im


# --- the same 5 steps as playground_dino.py ---------------------------------
items = load_flickr(f"{FLICKR}/flickr_annotations_30k.csv", ("val", "test"))
item = items[args.index]
image = load_image(item)

x = image_transform()(image).unsqueeze(0)                  # (1, 3, 224, 224)
device = pick_device()
with torch.no_grad():
    emb = load_dinov2().to(device)(x.to(device)).cpu()[0]  # (768,)

Y, pair_id, _ = last_embeddings(DINO_RUN)
row = (pair_id == item["pair_id"]).nonzero().item()
check = torch.nn.functional.cosine_similarity(emb.double(), Y[row], dim=0).item()

Yn = torch.nn.functional.normalize(Y, dim=1)
sims = Yn @ Yn[row]
sims[row] = -1
best = sims.topk(K)
by_id = {it["pair_id"]: it for it in items}
neighbours = [(by_id[int(pair_id[j])], s.item()) for s, j in zip(best.values, best.indices)]
print(f"embedding {tuple(emb.shape)} on {device}; cosine(live, saved) = {check:.4f}")

# --- the page ----------------------------------------------------------------
fig = make_subplots(
    rows=3, cols=K,
    specs=[[{"colspan": 2}, None, {"type": "table", "colspan": 2}, None],
           [{"colspan": K}, None, None, None],
           [{}] * K],
    row_heights=[0.42, 0.2, 0.38],
    vertical_spacing=0.07, horizontal_spacing=0.025,
    subplot_titles=[f"{item['filename']} · {image.size[0]}×{image.size[1]} px", "",
                    f"DINOv2 embedding: {emb.numel()} numbers · cosine with saved copy {check:.4f}"]
                   + [""] * K,
)

# row 1: the image and its captions
fig.add_trace(go.Image(z=np.array(load_image(item, 640)), hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Table(
    columnwidth=[0.6, 8],
    header=dict(values=["", "The 5 captions (DINOv2 never sees them)"], align="left",
                fill_color=INK, font=dict(color="white", size=13), height=32),
    cells=dict(values=[[str(i) for i in range(len(item["captions"]))], item["captions"]],
               align="left", fill_color=["#f3f5f7", "white"], font=dict(size=13, color=INK),
               height=38, line_color="#e2e6ea"),
), row=1, col=3)

# row 2: the embedding
values = emb.numpy()
fig.add_trace(go.Bar(
    x=np.arange(values.size), y=values, marker_color=np.where(values >= 0, BLUE, RED),
    hovertemplate="coordinate %{x}<br>value %{y:.3f}<extra></extra>",
), row=2, col=1)
fig.update_xaxes(title_text="coordinate", row=2, col=1, showgrid=False)
fig.update_yaxes(title_text="value", row=2, col=1, gridcolor="#eef0f3", zerolinecolor=MUTED)

# row 3: nearest images, first caption underneath
for col, (it, s) in enumerate(neighbours, start=1):
    caption = it["captions"][0]
    fig.add_trace(go.Image(z=np.array(load_image(it, 320)),
                           hovertemplate=f"{caption}<extra>cos {s:.3f}</extra>"), row=3, col=col)
    label = f"<b>#{col} · cos {s:.3f}</b><br>{textwrap.shorten(caption, 46)}"
    fig.update_xaxes(title_text=label, title_font=dict(size=12, color=INK), title_standoff=6, row=3, col=col)

# images: no axes ticks, keep proportions
for r, c in [(1, 1)] + [(3, c) for c in range(1, K + 1)]:
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, row=r, col=c)

fig.update_layout(
    title=dict(text=f"<b>Flickr30k image {args.index}</b>  ·  pair_id {item['pair_id']}  ·  {item['split']} split"
                    f"<br><sup>Nearest images are found from pixels only (cosine similarity of DINOv2 embeddings)</sup>",
               x=0.02, font=dict(size=22, color=INK)),
    template="plotly_white", font=dict(family="Inter, Helvetica, Arial, sans-serif", color=INK),
    height=1050, width=1250, showlegend=False, margin=dict(l=40, r=30, t=110, b=50),
    bargap=0,
)
for a in fig.layout.annotations:           # subplot titles: left-aligned, quieter
    a.update(font=dict(size=13, color=MUTED))

out = Path("results") / f"playground_{args.index}.html"
out.parent.mkdir(exist_ok=True)
fig.write_html(out, include_plotlyjs="cdn")
print(f"saved {out}")
fig.show()
