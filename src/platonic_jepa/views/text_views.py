"""Good and bad text views, written out step by step.

This is a readable copy of what prh-proof does during training
(``prh/data.py: pick`` and ``prh/views.py: TextView``). Training itself still
runs in prh-proof, so the paper's recipe is used unchanged; this module exists
to see, test and document exactly what the encoder is shown.

One training item = one Flickr image with its 5 captions. From it we make
8 views: 2 "global" views (long spans) and 6 "local" views (short spans).

    BAD views  (paper: "corruptions of a single observation")
        pick ONE caption at random, then every view is a span of that caption.
    GOOD views (paper: "different observations of one world state")
        every view first picks ITS OWN caption of the image, then takes a span.

Each span keeps a random contiguous fraction of the caption and replaces each
kept token by [MASK] with probability ``mask_ratio``. That is the only
difference between the two recipes: where the text of each view comes from.

Default numbers are the paper's Flickr settings (docs/reproduce.md, Sec. 3):
2 global views keeping 50-100% of the caption, 6 local views keeping 15-50%,
15% masking, at most 64 tokens per view.
"""

import random

MASK = "[MASK]"


def tokenize(caption):
    """Very simple tokenizer for reading and testing: lowercase words.

    prh-proof uses the ``bert-base-uncased`` WordPiece tokenizer instead, so a
    word like "skateboarding" may become several tokens there. Every function
    below works with any list of tokens (strings or token ids).
    """
    return caption.lower().split()


def crop_and_mask(tokens, scale, mask_ratio, max_len, rng, mask_token=MASK):
    """One view of one caption: a random contiguous span, some tokens masked.

    Same steps as ``TextView.__call__`` in prh-proof:
      1. truncate to ``max_len - 2`` tokens ([CLS] and [SEP] are added later),
      2. keep = fraction drawn uniformly in ``scale`` times the length (>= 1),
      3. choose where the span starts, uniformly,
      4. mask each kept token with probability ``mask_ratio``.
    """
    tokens = list(tokens[: max_len - 2])
    if not tokens:                       # an empty caption stays empty
        return []
    lo, hi = scale
    keep = max(1, round(len(tokens) * (lo + (hi - lo) * rng.random())))
    start = rng.randint(0, len(tokens) - keep)
    span = tokens[start:start + keep]
    return [mask_token if rng.random() < mask_ratio else t for t in span]


def _scales(n_global, n_local, global_scale, local_scale):
    """The kept-fraction range of each view: global views first, then local."""
    return [global_scale] * n_global + [local_scale] * n_local


def make_bad_views(captions, n_global=2, n_local=6, global_scale=(0.5, 1.0),
                   local_scale=(0.15, 0.5), mask_ratio=0.15, max_len=64,
                   rng=None, tokenizer=tokenize):
    """Bad views of one Flickr item: every view is a span of the SAME caption.

    Args:
        captions: the image's captions (list of str). One is drawn at random,
            as prh-proof's ``pick`` does each time the item is loaded. A single
            str is also accepted (then that caption is used).
        rng: a ``random.Random`` for reproducible draws.

    Returns:
        (source_caption, views): the caption that was used and a list of
        ``n_global + n_local`` token lists.
    """
    rng = rng or random.Random()
    if isinstance(captions, str):
        source = captions
    else:
        source = captions[rng.randrange(len(captions))]
    tokens = tokenizer(source)
    views = [crop_and_mask(tokens, s, mask_ratio, max_len, rng)
             for s in _scales(n_global, n_local, global_scale, local_scale)]
    return source, views


def make_good_views(captions, n_global=2, n_local=6, global_scale=(0.5, 1.0),
                    local_scale=(0.15, 0.5), mask_ratio=0.15, max_len=64,
                    rng=None, tokenizer=tokenize):
    """Good views of one Flickr item: every view draws ITS OWN caption first.

    Captions are drawn with replacement, as in prh-proof's default
    (``--distinct-views`` off), so two views can still read the same caption.

    Returns:
        (sources, views): the caption each view came from, and the views.
    """
    rng = rng or random.Random()
    sources, views = [], []
    for s in _scales(n_global, n_local, global_scale, local_scale):
        caption = captions[rng.randrange(len(captions))]
        sources.append(caption)
        views.append(crop_and_mask(tokenizer(caption), s, mask_ratio, max_len, rng))
    return sources, views


def make_views(item, recipe, rng=None, **settings):
    """Views of one item from ``load_flickr`` for a config's ``views.recipe``.

    ``same_document_segments`` -> bad views, ``same_scene`` -> good views.
    ``settings`` are passed on (n_global, mask_ratio, ...).
    """
    if recipe == "same_document_segments":
        return make_bad_views(item["captions"], rng=rng, **settings)
    if recipe == "same_scene":
        return make_good_views(item["captions"], rng=rng, **settings)
    raise ValueError(f"unknown view recipe: {recipe}")
