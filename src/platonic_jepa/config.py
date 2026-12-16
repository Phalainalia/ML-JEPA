"""Limited example config validation; NOT training readiness validation."""
from pathlib import Path

import yaml

REQUIRED = {
    "experiment": ("name", "seed"),
    "dataset": ("name", "pairing_key"),
    "views": ("recipe",),
    "model": ("encoder",),
    "training": ("batch_size",),
    "evaluation": ("checkpoint_interval", "null_permutations"),
    "shaping": ("enabled",),
}
ALLOWED_RECIPES = {"same_scene", "same_document_segments"}


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    for section, required_fields in REQUIRED.items():
        value = config.get(section)
        if not isinstance(value, dict):
            raise ValueError(f"missing/invalid section: {section}")
        for key in required_fields:
            if key not in value:
                raise ValueError(f"missing key: {section}.{key}")
    if config["views"]["recipe"] not in ALLOWED_RECIPES:
        raise ValueError(f"unknown view recipe: {config['views']['recipe']}")
    if not isinstance(config["experiment"]["seed"], int):
        raise ValueError("experiment.seed must be an integer")
    if not isinstance(config["shaping"]["enabled"], bool):
        raise ValueError("shaping.enabled must be a bool")
    return config


def load_config(path):
    with Path(path).open(encoding="utf-8") as fp:
        return validate_config(yaml.safe_load(fp))
