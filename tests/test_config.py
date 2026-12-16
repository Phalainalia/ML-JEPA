from pathlib import Path

import pytest

from platonic_jepa.config import load_config, validate_config


@pytest.mark.parametrize("name", ["good_views.yaml", "bad_views.yaml", "bad_views_shaped.yaml"])
def test_examples_parse(name):
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / name)
    assert config["experiment"]["seed"] == 0


def test_missing_section_fails():
    with pytest.raises(ValueError):
        validate_config({"experiment": {"name": "x", "seed": 0}})
