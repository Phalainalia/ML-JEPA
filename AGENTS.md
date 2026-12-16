# Research repository instructions for coding assistants

Optimize for scientific validity, reproducibility and small testable changes, not complexity.

- Distinguish implemented, tested code from proposed experiments and paper claims.
- Do not invent paper architectures, losses, datasets, training steps, or results.
- Before implementing training, identify the exact paper procedure and record deviations in docs/decisions.md.
- Keep good-view and bad-view conditions matched except for the view-generation recipe where possible.
- Compare representations only on independent, identity-matched held-out observations.
- Document null distributions and permutation exchangeability assumptions before drawing conclusions.
- Treat mechanistic shaping as experimental; test for probe blindness and concept re-encoding.
- Retain configuration, seed, code revision, dependency versions, dataset version, and compute details with results.
- Never commit credentials, cluster secrets, restricted datasets, large checkpoints or user data.
- Add unit tests, run pytest -q, and record unresolved choices in docs/decisions.md.
