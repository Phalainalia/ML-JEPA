import json
import random
from pathlib import Path

import pytest

from platonic_jepa.config import load_config
from platonic_jepa.training.runner import prh_train_command
from platonic_jepa.views import crop_and_mask, load_flickr, make_bad_views, make_good_views, make_views

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CAPTIONS = [
    "a1 a2 a3 a4 a5 a6 a7 a8 a9 a10",
    "b1 b2 b3 b4 b5 b6 b7 b8 b9 b10",
    "c1 c2 c3 c4 c5 c6 c7 c8 c9 c10",
    "d1 d2 d3 d4 d5 d6 d7 d8 d9 d10",
    "e1 e2 e3 e4 e5 e6 e7 e8 e9 e10",
]


def letters(view):
    """Which caption(s) a view's unmasked tokens come from ('a', 'b', ...)."""
    return {t[0] for t in view if t != "[MASK]"}


def test_span_is_contiguous_and_in_range():
    rng = random.Random(0)
    tokens = [str(i) for i in range(20)]
    for _ in range(500):
        view = crop_and_mask(tokens, (0.15, 0.5), 0.0, 64, rng)
        assert 3 <= len(view) <= 10                      # 15%-50% of 20 tokens
        start = int(view[0])
        assert view == tokens[start:start + len(view)]   # one contiguous span


def test_masking_rate_is_about_15_percent():
    rng = random.Random(1)
    tokens = ["w"] * 50
    views = [crop_and_mask(tokens, (1.0, 1.0), 0.15, 64, rng) for _ in range(400)]
    rate = sum(v.count("[MASK]") for v in views) / sum(len(v) for v in views)
    assert rate == pytest.approx(0.15, abs=0.01)


def test_truncation_to_max_len_minus_two():
    view = crop_and_mask(["w"] * 100, (1.0, 1.0), 0.0, 16, random.Random(0))
    assert len(view) == 14


def test_bad_views_all_come_from_one_caption():
    rng = random.Random(2)
    for _ in range(100):
        source, views = make_bad_views(CAPTIONS, rng=rng)
        assert len(views) == 8
        used = set().union(*(letters(v) for v in views))
        assert used <= {source[0]}                       # only the chosen caption


def test_bad_views_change_caption_between_draws():
    rng = random.Random(3)
    sources = {make_bad_views(CAPTIONS, rng=rng)[0] for _ in range(100)}
    assert len(sources) == 5                             # a new pick each time


def test_good_views_mix_captions():
    rng = random.Random(4)
    mixed = 0
    for _ in range(100):
        sources, views = make_good_views(CAPTIONS, rng=rng)
        for src, v in zip(sources, views):
            assert letters(v) <= {src[0]}                # each view reads its own caption
        mixed += len(set(sources)) > 1
    assert mixed > 95                                    # almost always several captions


def test_global_views_are_longer_than_local_views():
    rng = random.Random(5)
    _, views = make_bad_views(CAPTIONS[0], mask_ratio=0.0, rng=rng)
    assert all(len(v) >= 5 for v in views[:2])           # 50%-100% of 10 tokens
    assert all(len(v) <= 5 for v in views[2:])           # 15%-50% of 10 tokens


def test_make_views_dispatch():
    item = {"captions": CAPTIONS}
    assert isinstance(make_views(item, "same_document_segments", random.Random(0))[0], str)
    assert isinstance(make_views(item, "same_scene", random.Random(0))[0], list)
    with pytest.raises(ValueError):
        make_views(item, "unknown")


def test_load_flickr_reads_prh_format(tmp_path):
    csv_file = tmp_path / "flickr_annotations_30k.csv"
    csv_file.write_text(
        "raw,sentids,split,filename,img_id\n"
        f"\"{json.dumps(CAPTIONS).replace(chr(34), chr(34) * 2)}\",\"[0]\",train,1.jpg,1\n"
        f"\"{json.dumps(CAPTIONS[:2]).replace(chr(34), chr(34) * 2)}\",\"[5]\",test,2.jpg,2\n",
        encoding="utf-8",
    )
    train = load_flickr(csv_file, ("train",))
    assert len(train) == 1 and train[0]["pair_id"] == 1 and train[0]["captions"] == CAPTIONS
    assert len(load_flickr(csv_file, ("val", "test"))) == 1


def test_good_and_bad_commands_differ_only_by_the_flag():
    good = prh_train_command(load_config(CONFIGS / "good_views.yaml"))
    bad = prh_train_command(load_config(CONFIGS / "bad_views.yaml"))
    assert good == bad + ["--caption-views"]
    assert bad[:2] == ["python", "train.py"] and "--steps" not in bad


def test_command_refuses_tbd():
    config = load_config(CONFIGS / "bad_views.yaml")
    config["model"]["arch"] = "TBD"
    with pytest.raises(ValueError):
        prh_train_command(config)


def test_commands_match_the_good_run_on_the_server():
    # prh-proof run 20261130/143340/4ce8c9f565c2 (hparams.yaml)
    cmd = prh_train_command(load_config(CONFIGS / "bad_views.yaml"))
    def value(flag):
        return cmd[cmd.index(flag) + 1]
    assert value("--arch") == "small" and value("--epochs") == "10" and value("--batch-size") == "64"
    assert value("--val-every") == "2" and value("--seed") == "0" and value("--lr") == "0.0005"
    assert "--keep-epochs" in cmd and value("--workers") == "4"
