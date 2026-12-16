"""Tests for the embeddings package. Skipped if the [vision] extra is not installed."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from platonic_jepa.embeddings import last_embeddings, load_embeddings, save_embeddings  # noqa: E402
from platonic_jepa.embeddings.dinov2 import embed_images, image_transform, load_dinov2  # noqa: E402


def test_save_then_load_sorts_by_pair_id(tmp_path):
    emb = torch.tensor([[3.0, 3.0], [1.0, 1.0], [2.0, 2.0]])
    save_embeddings(tmp_path, emb, [30, 10, 20], [True, False, True])
    feats, pair_id, is_test = last_embeddings(tmp_path)
    assert pair_id.tolist() == [10, 20, 30]
    assert feats[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert is_test.tolist() == [False, True, True]


def test_load_reads_training_run_layout_and_drops_duplicates(tmp_path):
    folder = tmp_path / "2026-12-01" / "run1" / "embeddings"
    folder.mkdir(parents=True)
    for epoch in (0, 9):
        for device in (0, 1):                     # two GPUs, the 2nd pads with a duplicate of id 1
            ids = [1, 2] if device == 0 else [3, 1]
            torch.save({"embedding": torch.full((2, 4), float(epoch)), "proj": torch.zeros(2, 4),
                        "pair_id": torch.tensor(ids), "is_test": torch.tensor([False, True])},
                       folder / f"validation_epoch={epoch}_batch=0_device={device}.pt")
    epochs = load_embeddings(tmp_path)
    assert sorted(epochs) == [0, 9]
    feats, pair_id, _ = epochs[9]
    assert pair_id.tolist() == [1, 2, 3] and feats.shape == (3, 4) and feats[0, 0] == 9


def test_image_transform_gives_224_crops():
    x = image_transform()(Image.new("RGB", (500, 333), "red"))
    assert x.shape == (3, 224, 224)


def test_dinov2_architecture_outputs_one_vector_per_image(tmp_path):
    # Random weights (no download): checks shapes and the pipeline, not the features.
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.jpg"
        Image.new("RGB", (300 + 50 * i, 250), (40 * i, 100, 200)).save(p)
        paths.append(p)
    net = load_dinov2("vit_small_patch14_dinov2.lvd142m", pretrained=False)
    emb = embed_images(paths, net, "cpu", batch_size=2)
    assert emb.shape == (3, 384) and torch.isfinite(emb).all()
