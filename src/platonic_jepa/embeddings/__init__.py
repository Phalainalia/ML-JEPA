"""Embeddings of both sides: DINOv2 for images, and a reader for prh-proof's saved runs.

Needs the optional vision dependencies: pip install -e '.[vision]'
"""
from .prh_format import last_embeddings, load_embeddings, save_embeddings

__all__ = ["last_embeddings", "load_embeddings", "save_embeddings"]
