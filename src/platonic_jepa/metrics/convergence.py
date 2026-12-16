"""
Representation-similarity metrics between two embedding matrices.

Every function takes
    X : (n, d_x) array  -- e.g. JEPA caption embeddings
    Y : (n, d_y) array  -- e.g. DINOv2 image embeddings
where row i of X and row i of Y belong to the SAME image-caption pair.
d_x and d_y may differ.

Local metrics (only look at nearest neighbours):
    mutual_knn, cycle_knn, cknna
Global metrics (look at all pairs / the whole geometry):
    cka (unbiased), rsa, procrustes

All return a single float. For every metric, 1 means "perfectly aligned".
"""

import numpy as np
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def l2_normalize(Z):
    """Scale every row to length 1, so that dot product = cosine similarity."""
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.maximum(norms, 1e-12)


def center(Z):
    """Subtract the mean of each column (feature)."""
    return Z - Z.mean(axis=0, keepdims=True)


def knn_indices(Z, k):
    """
    For every row i, return the indices of its k most similar OTHER rows
    (cosine similarity). Output shape: (n, k).
    """
    Zn = l2_normalize(Z)
    S = Zn @ Zn.T                      # (n, n) cosine similarities
    np.fill_diagonal(S, -np.inf)       # an item is never its own neighbour
    # argsort on -S gives "most similar first"
    return np.argsort(-S, axis=1)[:, :k]


def hsic_unbiased(K, L):
    """
    Unbiased HSIC estimator (Song et al., 2012).
    K, L : (n, n) kernel / Gram matrices. Needs n > 3.

    HSIC_1 = 1/(n(n-3)) * [ tr(K~ L~)
                            + (1'K~1)(1'L~1) / ((n-1)(n-2))
                            - 2/(n-2) * 1'K~L~1 ]
    where K~ is K with its diagonal set to zero.
    """
    n = K.shape[0]
    if n <= 3:
        raise ValueError("hsic_unbiased needs n > 3")
    K = K.copy()
    L = L.copy()
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)

    term1 = np.sum(K * L.T)                          # = trace(K @ L), cheaper
    term2 = K.sum() * L.sum() / ((n - 1) * (n - 2))
    term3 = 2.0 * (K.sum(axis=0) @ L.sum(axis=1)) / (n - 2)   # 1'KL1
    return (term1 + term2 - term3) / (n * (n - 3))


# ---------------------------------------------------------------------------
# Local metrics
# ---------------------------------------------------------------------------

def mutual_knn(X, Y, k=10):
    """
    Average fraction of shared neighbours:
        (1/n) * sum_i |N_k^X(i) ∩ N_k^Y(i)| / k
    Chance level (random pairing): k / (n - 1).
    """
    nx = knn_indices(X, k)
    ny = knn_indices(Y, k)
    overlaps = [len(set(a) & set(b)) / k for a, b in zip(nx, ny)]
    return float(np.mean(overlaps))


def cycle_knn(X, Y, k=10):
    """
    Round trip: go from item i to its neighbours in Y; does any of them
    have i among its neighbours in X?
        (1/n) * sum_i 1[ exists j in N_k^Y(i) : i in N_k^X(j) ]
    (Definition from Huh et al.'s reference code.)
    """
    nx = knn_indices(X, k)
    ny = knn_indices(Y, k)
    n = X.shape[0]
    hits = [any(i in nx[j] for j in ny[i]) for i in range(n)]
    return float(np.mean(hits))


def _neighbor_mask(nbrs, n):
    """Turn an (n, k) neighbour-index array into an (n, n) 0/1 matrix."""
    M = np.zeros((n, n))
    rows = np.arange(n)[:, None]
    M[rows, nbrs] = 1.0
    return M


def cknna(X, Y, k=10):
    """
    CKA restricted to pairs that are neighbours in BOTH spaces.
        alpha_ij = 1[j in N^X(i)] * 1[j in N^Y(i)]
        CKNNA = HSIC(alpha*K, alpha*L) /
                sqrt( HSIC(aX*K, aX*K) * HSIC(aY*L, aY*L) )
    with K = X X^T, L = Y Y^T on L2-normalised rows.
    (Definition from Huh et al.'s reference code.)
    """
    n = X.shape[0]
    Xn, Yn = l2_normalize(X), l2_normalize(Y)
    K, L = Xn @ Xn.T, Yn @ Yn.T

    mask_x = _neighbor_mask(knn_indices(X, k), n)
    mask_y = _neighbor_mask(knn_indices(Y, k), n)
    mask_xy = mask_x * mask_y

    num = hsic_unbiased(mask_xy * K, mask_xy * L)
    den = hsic_unbiased(mask_x * K, mask_x * K) * hsic_unbiased(mask_y * L, mask_y * L)
    if den <= 0:
        return 0.0
    return float(num / np.sqrt(den))


# ---------------------------------------------------------------------------
# Global metrics
# ---------------------------------------------------------------------------

def cka(X, Y):
    """
    Unbiased linear CKA:
        HSIC_1(K, L) / sqrt(HSIC_1(K, K) * HSIC_1(L, L)),  K = Xc Xc^T, L = Yc Yc^T
    """
    Xc, Yc = center(X), center(Y)
    K, L = Xc @ Xc.T, Yc @ Yc.T
    den = hsic_unbiased(K, K) * hsic_unbiased(L, L)
    if den <= 0:
        return 0.0
    return float(hsic_unbiased(K, L) / np.sqrt(den))


def _upper_triangle_cosine_distances(Z):
    """All pairwise cosine distances (1 - cos), i < j, as a flat vector."""
    Zn = l2_normalize(Z)
    D = 1.0 - Zn @ Zn.T
    iu = np.triu_indices(Z.shape[0], k=1)
    return D[iu]


def rsa(X, Y):
    """
    Representational Similarity Analysis:
    Spearman correlation between the two lists of pairwise distances.
    """
    dx = _upper_triangle_cosine_distances(X)
    dy = _upper_triangle_cosine_distances(Y)
    return float(spearmanr(dx, dy).statistic)


def procrustes(X, Y):
    """
    Orthogonal Procrustes similarity, in [0, 1]:
        centre, scale to ||X||_F = ||Y||_F = 1, then return ||X^T Y||_*
        (sum of singular values). Misfit after best rotation = 2 - 2 * this.
    Works when d_x != d_y.
    """
    Xc, Yc = center(X), center(Y)
    Xc = Xc / np.linalg.norm(Xc)
    Yc = Yc / np.linalg.norm(Yc)
    singular_values = np.linalg.svd(Xc.T @ Yc, compute_uv=False)
    return float(singular_values.sum())


# ---------------------------------------------------------------------------
# Registry: name -> (function, family). Handy for loops and tables.
# ---------------------------------------------------------------------------

def all_metrics(k=10):
    return {
        "mutual_knn": (lambda X, Y: mutual_knn(X, Y, k), "local"),
        "cycle_knn":  (lambda X, Y: cycle_knn(X, Y, k), "local"),
        "cknna":      (lambda X, Y: cknna(X, Y, k), "local"),
        "cka":        (cka, "global"),
        "rsa":        (rsa, "global"),
        "procrustes": (procrustes, "global"),
    }
