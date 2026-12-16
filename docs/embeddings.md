# Embeddings: DINOv2 (images) and the JEPA runs (captions)

## Where they come from

| Side | Who makes it | Folder | Read with |
|---|---|---|---|
| Y, images | `python -m platonic_jepa embed-dino` (frozen DINOv2) | `runs/ref/flickr_dinov2/embeddings/` | `last_embeddings(folder)` |
| X good | prh-proof `train.py ... --caption-views` (server) | that run's `embeddings/` | `load_embeddings(run_dir)` (every validated epoch) |
| X bad | prh-proof `train.py ...` without the flag (server) | that run's `embeddings/` | same |

All three use **prh-proof's file layout** (`validation_epoch=<e>_batch=<b>_device=<d>.pt`, a dict with
`embedding`, `proj`, `pair_id`, `is_test`), so one loader reads all of them, and rows are matched by `pair_id`.

## DINOv2 protocol (same as prh-proof `evaluate.py embed dinov2`)

- Model: timm `vit_base_patch14_dinov2.lvd142m` (ViT-B/14), frozen; feature = CLS token, 768-d.
- Image: RGB, resize 256, centre crop 224, ImageNet normalization.
- Images: Karpathy val (1,014) + test (1,000) = 2,014.

## Run it on a Mac

```bash
pip install -e '.[vision]'      # torch, torchvision, timm, Pillow
# data: Flickr30k in prh-proof's layout (see prh-proof docs/data.md):
#   hf download nlphuji/flickr30k --repo-type dataset --local-dir data/flickr30k
#   (cd data/flickr30k && unzip -q flickr30k-images.zip)
python -m platonic_jepa embed-dino --flickr-dir data/flickr30k --limit 64   # quick test
python -m platonic_jepa embed-dino --flickr-dir data/flickr30k             # all 2,014 images
```

The first run downloads the DINOv2 weights (~350 MB) from the Hugging Face Hub. It uses the Mac GPU (MPS) if available.

## Small known difference

prh-proof resizes with stable-pretraining's transforms; we use torchvision's. Both are a bilinear resize to 256 and a 224 centre crop,
so features should agree to rounding. This can be checked once the server's `runs/ref/flickr_dinov2` is available.
