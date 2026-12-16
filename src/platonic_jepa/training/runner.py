"""Train a good- or bad-view text JEPA by calling prh-proof's ``train.py``.

We do not re-implement training: prh-proof (Balestriero & LeCun) already has
the encoder, the LeJEPA loss, the optimizer and both view recipes. This module
only turns one of our YAML configs into the exact ``train.py`` command, so
the good and bad runs differ in nothing but ``--caption-views``.
"""

import subprocess


def _need(section, key, config):
    """Read ``config[section][key]`` and refuse placeholders like 'TBD'."""
    value = config[section].get(key)
    if value is None or (isinstance(value, str) and value.startswith("TBD")):
        raise ValueError(f"{section}.{key} must be set before training (found {value!r})")
    return value


def prh_train_command(config):
    """The prh-proof ``train.py`` command (list of str) for this config."""
    views, training = config["views"], config["training"]
    recipe = views["recipe"]
    if recipe not in ("same_scene", "same_document_segments"):
        raise ValueError(f"unknown view recipe: {recipe}")

    cmd = [
        "python", "train.py",
        "--modality", "text",
        "--data", "flickr",
        "--arch", str(_need("model", "arch", config)),
        "--views", str(_need("views", "n_global", config)), str(_need("views", "n_local", config)),
        "--gscale", *[str(v) for v in _need("views", "global_scale", config)],
        "--lscale", *[str(v) for v in _need("views", "local_scale", config)],
        "--mask", str(_need("views", "mask_ratio", config)),
        "--max-len", str(_need("views", "max_len", config)),
        "--epochs", str(_need("training", "epochs", config)),
        "--batch-size", str(_need("training", "batch_size", config)),
        "--lr", str(_need("training", "learning_rate", config)),
        "--lamb", str(_need("training", "sigreg_weight", config)),
        "--val-every", str(_need("training", "val_every", config)),
        "--seed", str(config["experiment"]["seed"]),
    ]
    # Optional cap on optimizer steps, for short test runs only.
    steps = training.get("steps")
    if isinstance(steps, int) and steps > 0:
        cmd += ["--steps", str(steps)]
    # Optional settings copied from the good run, so both runs match.
    if training.get("keep_epochs"):
        cmd.append("--keep-epochs")
    if isinstance(training.get("workers"), int):
        cmd += ["--workers", str(training["workers"])]
    # THE switch between the two recipes (prh-proof's flag name).
    if recipe == "same_scene":
        cmd.append("--caption-views")
    return cmd


def train_jepa(config, prh_dir, dry_run=True):
    """Print the command; if ``dry_run`` is False, also run it inside ``prh_dir``."""
    cmd = prh_train_command(config)
    print("cd", prh_dir, "&&", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, cwd=prh_dir, check=True)
    return cmd
