"""Frozen DINOv2 embeddings of the Flickr30k val + test images (the image side, Y).

Same protocol as prh-proof (``evaluate.py embed dinov2``, ``prh/features.py``):
  - model: timm ``vit_base_patch14_dinov2.lvd142m`` (DINOv2 ViT-B/14), frozen
  - image: RGB, resize shorter side to 256, centre crop 224, ImageNet normalization
  - feature: the CLS token (timm with ``num_classes=0``), 768 numbers per image
  - images: the 1,014 val + 1,000 test images of the Karpathy split
The result is saved in prh-proof's layout (see prh_format.py).
"""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from ..views.flickr import load_flickr
from .prh_format import save_embeddings

DINOV2_BASE = "vit_base_patch14_dinov2.lvd142m"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform():
    """Resize 256 -> centre crop 224 -> tensor -> ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def pick_device():
    """CUDA on the server, Apple GPU (MPS) on a Mac, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_dinov2(name=DINOV2_BASE, pretrained=True):
    """The frozen DINOv2 network; its output is the CLS token."""
    import timm
    net = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=224)
    return net.eval()


@torch.no_grad()
def embed_images(paths, net, device="cpu", batch_size=32):
    """``[N, d]`` embeddings of the images at ``paths``, in the same order."""
    tf = image_transform()
    net = net.to(device)
    out = []
    for i in range(0, len(paths), batch_size):
        batch = [tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
        x = torch.stack(batch).to(device)
        out.append(net(x).float().cpu())
        print(f"  {min(i + batch_size, len(paths))}/{len(paths)} images", end="\r")
    print()
    return torch.cat(out)


def embed_flickr(flickr_dir, out_dir, limit=None, batch_size=32):
    """Embed the Flickr30k val+test images and save them for the metrics.

    Args:
        flickr_dir: folder with ``flickr_annotations_30k.csv`` and ``flickr30k-images/``
            (prh-proof's ``data/flickr30k``).
        out_dir: where to write, e.g. ``runs/ref/flickr_dinov2``.
        limit: only the first ``limit`` images (quick test).
    """
    flickr_dir = Path(flickr_dir)
    items = load_flickr(flickr_dir / "flickr_annotations_30k.csv", ("val", "test"))
    if limit:
        items = items[:limit]
    paths = [flickr_dir / "flickr30k-images" / it["filename"] for it in items]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")

    device = pick_device()
    print(f"DINOv2 ViT-B/14 on {len(paths)} images, device: {device}")
    emb = embed_images(paths, load_dinov2(), device, batch_size)
    pair_id = [it["pair_id"] for it in items]
    is_test = [it["split"] == "test" for it in items]
    save_embeddings(out_dir, emb, pair_id, is_test)
    print(f"saved {tuple(emb.shape)} to {Path(out_dir) / 'embeddings'}")
    return emb
