"""Dataset similarity measures used by the prowl phase (paper §3.1, Appendix A).

Every function takes a ``models x datasets`` DataFrame and returns a
``datasets x datasets`` DataFrame of similarities.  The nine measures are

* three correlations: Pearson, Spearman, Kendall-tau;
* six similarities derived from distances: cosine, Manhattan (L1),
  Euclidean (L2), Minkowski (L3), Wasserstein, Jensen-Shannon.

Distance ``dist`` is turned into a similarity with ``exp(-dist)`` when the
distance is unbounded (Lp norms, Wasserstein) and with ``1 - dist`` when it is
bounded (cosine, Jensen-Shannon).
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine as cosine_distance
from scipy.spatial.distance import euclidean as euclidean_distance
from scipy.spatial.distance import minkowski as minkowski_distance
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance

SimilarityFunction = Callable[[pd.DataFrame], pd.DataFrame]


def _as_frame(matrix: np.ndarray, data: pd.DataFrame) -> pd.DataFrame:
    """Wrap a square numpy array as a DataFrame indexed by the dataset names."""
    return pd.DataFrame(matrix, index=data.columns, columns=data.columns)


def pearson_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation between every pair of dataset score vectors (Eq. 9).

    Undefined correlations (constant columns) are replaced by 0.
    """
    return data.corr(method="pearson").fillna(0.0)


def spearman_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation between dataset score vectors (Eq. 10)."""
    return data.corr(method="spearman").fillna(0.0)


def kendall_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """Kendall-tau rank correlation between dataset score vectors (Eq. 11)."""
    return data.corr(method="kendall").fillna(0.0)


def _pairwise(data: pd.DataFrame, func: Callable[[np.ndarray, np.ndarray], float], diagonal: float) -> np.ndarray:
    """Apply a symmetric pairwise function to every pair of dataset score vectors.

    A plain double loop over pairs (``d <= 74`` in the paper) that calls the
    same per-pair SciPy routines as the original experiments, so similarity
    values agree to the last bit and ties are broken identically.
    """
    cols = data.to_numpy(float).T
    n = cols.shape[0]
    out = np.full((n, n), diagonal, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = func(cols[i], cols[j])
    return out


def cosine_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity ``<x, y> / (|x| |y|)`` between dataset score vectors (Eq. 12)."""
    return _as_frame(_pairwise(data, lambda x, y: 1.0 - cosine_distance(x, y), diagonal=1.0), data)


def _lp_similarity(data: pd.DataFrame, p: float) -> pd.DataFrame:
    """``exp(-||x - y||_p)`` between dataset score vectors (Eq. 13)."""
    if p == 1:
        dist = lambda x, y: float(np.sum(np.abs(x - y)))  # noqa: E731
    elif p == 2:
        dist = euclidean_distance
    else:
        dist = lambda x, y: minkowski_distance(x, y, p=p)  # noqa: E731
    return _as_frame(_pairwise(data, lambda x, y: float(np.exp(-dist(x, y))), diagonal=1.0), data)


def manhattan_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """L1 (Manhattan) distance based similarity ``exp(-||x - y||_1)``."""
    return _lp_similarity(data, p=1)


def euclidean_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """L2 (Euclidean) distance based similarity ``exp(-||x - y||_2)``."""
    return _lp_similarity(data, p=2)


def minkowski3_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """L3 (Minkowski, p=3) distance based similarity ``exp(-||x - y||_3)``.

    This is the measure the paper uses to build the subsets for the pounce
    phase (Tables 4 and 5).
    """
    return _lp_similarity(data, p=3)


def wasserstein_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """``exp(-W1(x, y))`` where W1 is the 1-Wasserstein (earth mover's) distance
    between the empirical distributions of the two datasets' scores.

    Note: this is the implementation that produced the paper's numbers; it does
    not divide by the maximum pairwise W1 as written in Eq. 14 of the appendix.
    """
    return _as_frame(_pairwise(data, lambda x, y: float(np.exp(-wasserstein_distance(x, y))), diagonal=1.0), data)


def _to_distribution(col: np.ndarray) -> np.ndarray:
    """Turn a score vector into a probability vector (shift to >= 0, L1-normalize).

    An all-zero vector becomes the uniform distribution.
    """
    col = col - col.min() if col.min() < 0 else col
    total = col.sum()
    return col / total if total > 0 else np.full_like(col, 1.0 / len(col))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (natural log) between two probability vectors."""
    m = 0.5 * (p + q)
    return 0.5 * np.sum(rel_entr(p, m)) + 0.5 * np.sum(rel_entr(q, m))


def jensen_shannon_similarity(data: pd.DataFrame) -> pd.DataFrame:
    """``1 - JSD(P_i, P_j)`` where ``P_i`` is dataset ``i``'s normalized score vector.

    Note: this is the implementation that produced the paper's numbers; it uses
    the divergence itself rather than its square root as written in Eq. 15.
    """
    distributions = pd.DataFrame(
        {c: _to_distribution(data[c].to_numpy(float)) for c in data.columns}, index=data.index
    )
    return _as_frame(_pairwise(distributions, lambda p, q: 1.0 - js_divergence(p, q), diagonal=1.0), data)


#: CLI name -> similarity function, in the order used in the paper's tables.
SIMILARITY_FUNCTIONS: Dict[str, SimilarityFunction] = {
    "pearson": pearson_similarity,
    "spearman": spearman_similarity,
    "kendall-tau": kendall_similarity,
    "cosine": cosine_similarity,
    "l1": manhattan_similarity,
    "euclidean": euclidean_similarity,
    "l3": minkowski3_similarity,
    "wasserstein": wasserstein_similarity,
    "jensen-shannon": jensen_shannon_similarity,
}

#: Baseline orderings that do not use a similarity matrix (see prowl).
BASELINE_METHODS = ("random", "greedy-max", "greedy-min")

#: Every method name accepted by the prowl CLI.
ALL_METHODS = tuple(SIMILARITY_FUNCTIONS) + BASELINE_METHODS

#: Display names used in the paper.
DISPLAY_NAMES = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "kendall-tau": "Kendall-Tau",
    "cosine": "Cosine",
    "l1": "Manhattan (L1)",
    "euclidean": "Euclidean",
    "l3": "Minkowski (p=3)",
    "wasserstein": "Wasserstein",
    "jensen-shannon": "Jensen-Shannon",
    "random": "Random",
    "greedy-max": "Greedy Maximum",
    "greedy-min": "Greedy Minimum",
}
