"""Small CLI: check configs, look at good/bad views, print the training command."""
import argparse
import random
from pathlib import Path

from .config import load_config
from .training.runner import train_jepa
from .views import load_flickr, make_views

# Used only when no CSV is given, so the demo runs without the dataset.
EXAMPLE_ITEM = {
    "pair_id": 0,
    "captions": [
        "A brown dog is running through the grass with a frisbee in its mouth .",
        "A dog carries a red frisbee across a green field .",
        "The puppy plays fetch in the park .",
        "A dog with a toy runs on the lawn .",
        "A happy dog catches a flying disc outside .",
    ],
}


def show_views(csv_path, recipe, n_items, seed):
    rng = random.Random(seed)
    items = load_flickr(csv_path, ("train",))[:n_items] if csv_path else [EXAMPLE_ITEM]
    for item in items:
        print(f"\n=== pair_id {item['pair_id']} | recipe: {recipe}")
        for c in item["captions"]:
            print("   caption:", c)
        sources, views = make_views(item, recipe, rng=rng)
        if isinstance(sources, str):
            print("-> bad views: all 8 views come from:", sources)
            sources = [sources] * len(views)
        for i, (src, v) in enumerate(zip(sources, views)):
            kind = "global" if i < 2 else "local "
            print(f"   view {i} ({kind}): {' '.join(v)}")
            if recipe == "same_scene":
                print(f"            from: {src}")


def main():
    parser = argparse.ArgumentParser(description="JEPA / Platonic research utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="check structure, not training readiness")
    validate.add_argument("path", type=Path)

    views = sub.add_parser("show-views", help="print the views of a few Flickr items")
    views.add_argument("--recipe", choices=["same_document_segments", "same_scene"],
                       default="same_document_segments", help="bad (default) or good views")
    views.add_argument("--csv", type=Path, help="flickr_annotations_30k.csv (default: one example item)")
    views.add_argument("--n", type=int, default=1, help="number of items")
    views.add_argument("--seed", type=int, default=0)

    train = sub.add_parser("train-command", help="print (or run) the prh-proof training command")
    train.add_argument("path", type=Path, help="config YAML")
    train.add_argument("--prh-dir", type=Path, default=Path("../prh-proof"))
    train.add_argument("--run", action="store_true", help="actually start training (needs a CUDA GPU)")

    dino = sub.add_parser("embed-dino", help="DINOv2 embeddings of the Flickr val+test images")
    dino.add_argument("--flickr-dir", type=Path, required=True,
                      help="folder with flickr_annotations_30k.csv and flickr30k-images/")
    dino.add_argument("--out", type=Path, default=Path("runs/ref/flickr_dinov2"))
    dino.add_argument("--limit", type=int, help="only the first N images (quick test)")
    dino.add_argument("--batch-size", type=int, default=32)

    base = sub.add_parser("make-baselines", help="stand-in X's (noisy DINOv2, TF-IDF, random) to test the metrics")
    base.add_argument("--flickr-dir", type=Path, default=Path("data/flickr30k"))
    base.add_argument("--dino", type=Path, default=Path("runs/ref/flickr_dinov2"))
    base.add_argument("--out", type=Path, default=Path("runs/baselines"))

    ev = sub.add_parser("evaluate", help="six metrics, raw and calibrated, for each X against Y")
    ev.add_argument("--x", type=Path, nargs="+", required=True, help="one or more embedding folders")
    ev.add_argument("--y", type=Path, default=Path("runs/ref/flickr_dinov2"))
    ev.add_argument("--k", type=int, default=10)
    ev.add_argument("--n-perm", type=int, default=200, help="shuffles for the null (fewer = faster)")
    ev.add_argument("--test-only", action="store_true", help="only the 1,000 test images")

    args = parser.parse_args()
    if args.command == "validate-config":
        conf = load_config(args.path)
        print(f"Configuration structure OK: {conf['experiment']['name']}")
        print("Reminder: TBD fields must be resolved before training.")
    elif args.command == "show-views":
        show_views(args.csv, args.recipe, args.n, args.seed)
    elif args.command == "train-command":
        train_jepa(load_config(args.path), args.prh_dir, dry_run=not args.run)
    elif args.command == "embed-dino":
        from .embeddings.dinov2 import embed_flickr   # imported here: needs the [vision] extra
        embed_flickr(args.flickr_dir, args.out, args.limit, args.batch_size)
    elif args.command == "make-baselines":
        from .baselines import make_baselines
        make_baselines(args.flickr_dir, args.dino, args.out)
    elif args.command == "evaluate":
        from .evaluate import run
        run(args.x, args.y, args.k, args.n_perm, args.test_only)


if __name__ == "__main__":
    main()
