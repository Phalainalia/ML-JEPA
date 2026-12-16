# Good and bad views: what the code does

## One sentence

Both text JEPAs see 8 masked spans per training item. The **only** difference is where
the spans come from: one caption (bad) or a different caption of the same image per view (good).

## Where each piece lives

```
configs/good_views.yaml   recipe: same_scene              -> prh-proof train.py ... --caption-views
configs/bad_views.yaml    recipe: same_document_segments  -> prh-proof train.py ...  (no flag)

src/platonic_jepa/
  views/flickr.py         load_flickr(csv, splits)   read Flickr30k captions (prh-proof's CSV format)
  views/text_views.py     crop_and_mask(...)         one span + masking   (= prh TextView)
                          make_bad_views(captions)   1 caption  -> 8 views
                          make_good_views(captions)  8 captions -> 8 views
                          make_views(item, recipe)   picks one of the two from the config's recipe
  training/runner.py      prh_train_command(config)  config -> exact prh-proof train.py command
  cli.py                  show-views / train-command
tests/test_views.py       checks both recipes, the spans, masking, and that the commands differ only by the flag
```

Training is **not** re-implemented: prh-proof (Balestriero & LeCun) runs it, so the encoder, the
LeJEPA loss and the optimizer are exactly the paper's. `text_views.py` is a readable copy of
prh-proof's view logic (`prh/data.py: pick`, `prh/views.py: TextView`) so we can see and test it.

## The recipe, step by step (paper's Flickr settings)

For one training item (an image with 5 captions):

1. **Choose the text.**
   - Bad: pick 1 caption at random (a new pick every time the item is loaded).
   - Good: each of the 8 views picks its own caption (with replacement).
2. **Crop.** Truncate to 62 tokens. Global views (2) keep a random 50–100% contiguous span,
   local views (6) keep 15–50%.
3. **Mask.** Each kept token becomes `[MASK]` with probability 0.15.
4. **Train** (inside prh-proof): the encoder embeds all 8 views; LeJEPA pulls every view toward
   the mean of the 2 global views' embeddings, and SIGReg (weight 0.02) keeps the embedding
   spread out (no collapse).

## Commands

```bash
python -m platonic_jepa show-views                         # bad views of an example item
python -m platonic_jepa show-views --recipe same_scene     # good views of the same item
python -m platonic_jepa show-views --csv <path>/flickr_annotations_30k.csv --n 3
python -m platonic_jepa train-command configs/bad_views.yaml --prh-dir <path to prh-proof>
python -m platonic_jepa train-command configs/bad_views.yaml --prh-dir <path> --run   # needs a CUDA GPU
```

For a short test run, set `training.steps` in a copy of the config (e.g. 200); it adds `--steps`.

## Differences from prh-proof to keep in mind

- `tokenize()` here splits on spaces for readability; prh-proof uses the `bert-base-uncased`
  WordPiece tokenizer, so its spans are counted in sub-word tokens.
- `[CLS]`/`[SEP]`/padding are added by prh-proof, not here.
