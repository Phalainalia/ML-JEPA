"""Toy metric smoke demonstration: does NOT train a JEPA."""
import numpy as np

from platonic_jepa.metrics import neighbor_overlap, permutation_calibration, procrustes_similarity
hjbdjkd
rng = np.random.default_rng(42)
x = rng.standard_normal((100, 16))
q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
y = x @ q + 0.03 * rng.standard_normal((100, 16))

for fn, kwargs in [(procrustes_similarity, {}), (neighbor_overlap, {"k": 10})]:
    result = permutation_calibration(fn, x, y, n_permutations=99, seed=42, **kwargs)
    print(f"{fn.__name__}: observed={result.observed:.3f} null_mean={result.null_mean:.3f} p_upper={result.p_upper:.3f}")
