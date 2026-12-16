# Metric contract and limitations

This repository implements *exploratory prototypes*, not the full evaluation described in Gröger et al. or Balestriero et al.

- Paired X and Y matrices must correspond to exactly the same held-out observation IDs and ordering. Check these IDs explicitly when building an evaluation dataset.
- procrustes_similarity is a centered, normalized, rotation-invariant alignment with potentially unequal embedding dimensions.
- neighbor_overlap compares Euclidean k-nearest-neighbor sets on the same observation IDs. The exact tie-breaking and feature normalization choices matter.
- permutation_calibration shuffles the rows of Y, estimates a basic null distribution, and calculates an upper-tail corrected Monte Carlo p-value. Exchangeability may fail with groups, correlated samples or shared scene IDs.
- A high score or low p-value alone is not evidence of identical concepts or causal transfer.

Next: validate paper-specific metrics and permutation schemes; test sensitivity to k, layer, normalization, sample count and architecture; compute uncertainty across model seeds and data resampling.
