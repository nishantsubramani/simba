"""Proxy coverage and representative-subset discovery (paper §3.2, Algorithm 1).

Given a ``d x d`` dataset similarity matrix ``C`` the *proxy coverage* of a
candidate subset ``S`` is

    delta(S) = (1 / d) * sum_i lambda_i,   lambda_i = 1 if i in S else max_{j in S} C[i, j]

and the *coverage gain* of adding dataset ``D`` is ``delta(S + D) - delta(S)``.
Algorithm 1 greedily adds the dataset with the largest gain until the proxy
coverage reaches a target ``gamma`` (``gamma = 1`` orders every dataset).  A
beam-search generalization is provided; beam width 1 is exactly the greedy
algorithm, and the paper found wider beams gave no meaningful improvement.

This module also provides the two non-similarity baselines (random ordering and
greedy mean-score ordering).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd

Matrix = Union[np.ndarray, pd.DataFrame]


def symmetric_zero_diagonal(similarity_matrix: Matrix) -> np.ndarray:
    """Return a symmetric copy of the similarity matrix with a zero diagonal.

    Only the lower triangle of the input is trusted (the measures are
    symmetric, so this is lossless) and NaNs are replaced by 0.  Zeroing the
    diagonal lets :func:`proxy_coverage` treat self-similarity separately
    (an included dataset covers itself with weight exactly 1).
    """
    values = similarity_matrix.values if isinstance(similarity_matrix, pd.DataFrame) else similarity_matrix
    lower = np.tril(np.asarray(values, dtype=float).copy())
    np.fill_diagonal(lower, 0.0)
    lower = np.nan_to_num(lower)
    return lower + lower.T


def proxy_coverage(selected: Sequence[int], sym: np.ndarray) -> float:
    """Proxy coverage ``delta(S)`` (Eq. 3-4) of the datasets at indices ``selected``.

    ``sym`` must come from :func:`symmetric_zero_diagonal`.  Every selected
    dataset contributes 1; every other dataset contributes its highest
    similarity to any selected dataset.  The sum is divided by ``d``.
    """
    d = sym.shape[0]
    if len(selected) == 0:
        return 0.0
    selected = list(selected)
    chosen = set(selected)
    # Accumulate sequentially (not with a vectorized/pairwise sum) so that
    # floating-point ties are broken exactly as in the original experiments.
    total = 1.0 * len(selected)
    for i in range(d):
        if i not in chosen:
            total += max(sym[i, j] for j in selected)
    return total / d


def rank_candidates(selected: Sequence[int], sym: np.ndarray, beam_width: int) -> List[int]:
    """Indices of the ``beam_width`` best datasets to add next, best first.

    With an empty ``selected`` set the datasets are ranked by their total
    absolute similarity to all others (equivalent to the coverage gain when
    similarities are non-negative).  Otherwise candidates are ranked by their
    coverage gain ``Psi(S, D) = delta(S + D) - delta(S)`` (Eq. 5); ties are
    broken towards the higher dataset index, matching the implementation that
    produced the paper's results.
    """
    d = sym.shape[0]
    if len(selected) == 0:
        # Sequential accumulation, for the same tie-breaking reason as in proxy_coverage.
        totals = []
        for i in range(d):
            total = 0.0
            for j in range(d):
                if j != i:
                    total += abs(sym[i, j])
            totals.append(total)
        return np.argsort(totals)[-beam_width:][::-1].tolist()
    current = proxy_coverage(selected, sym)
    selected = list(selected)
    scored = [
        (proxy_coverage(selected + [c], sym) - current, c)
        for c in range(d)
        if c not in selected
    ]
    scored.sort(reverse=True)
    return [c for _, c in scored[:beam_width]]


def representative_subset(
    task_names: Sequence[str],
    similarity_matrix: Matrix,
    coverage_level: float = 1.0,
    beam_width: int = 1,
) -> Dict[str, Any]:
    """Algorithm 1: build a representative subset ordering from a similarity matrix.

    Datasets are added one at a time until the proxy coverage of the best
    candidate set reaches ``coverage_level`` or every dataset is included.
    ``beam_width = 1`` is the greedy algorithm of the paper; larger widths keep
    the ``beam_width`` best partial subsets at every step and expand each with
    its ``beam_width`` best candidates.

    Returns a dict with ``dataset_names`` (in selection order),
    ``incremental_proxy_coverage`` (proxy coverage after each addition) and
    ``total_proxy_coverage``.
    """
    sym = symmetric_zero_diagonal(similarity_matrix)
    d = len(task_names)
    if sym.shape != (d, d):
        raise ValueError(f"similarity matrix is {sym.shape} but there are {d} task names")

    beams: List[Dict[str, Any]] = [{"datasets": [], "coverage": 0.0}]
    # Every beam grows by exactly one dataset per step, so at most d steps.
    for _ in range(d):
        if beams[0]["coverage"] >= coverage_level:
            break
        expanded = []
        for beam in beams:
            for c in rank_candidates(beam["datasets"], sym, beam_width):
                new = beam["datasets"] + [c]
                expanded.append({"datasets": new, "coverage": proxy_coverage(new, sym)})
        beams = sorted(expanded, key=lambda b: b["coverage"], reverse=True)[:beam_width]

    best = beams[0]
    order = best["datasets"]
    return {
        "dataset_names": [task_names[i] for i in order],
        "incremental_proxy_coverage": [proxy_coverage(order[: k + 1], sym) for k in range(len(order))],
        "total_proxy_coverage": best["coverage"],
    }


def random_ordering(task_names: Sequence[str], seed: int) -> List[str]:
    """RANDOM baseline: a uniformly random ordering of the datasets.

    Uses ``random.Random(seed).sample`` so that a given seed reproduces the
    same ordering as the original experiments (which seeded the global
    ``random`` module with ``base_seed + iteration``).
    """
    names = list(task_names)
    return random.Random(seed).sample(names, k=len(names))


def mean_score_ordering(data: pd.DataFrame, descending: bool) -> List[str]:
    """GREEDY MAXIMUM / GREEDY MINIMUM baselines.

    Orders datasets by their mean score across models, highest first when
    ``descending`` (greedy maximum) and lowest first otherwise (greedy minimum).
    """
    order = np.argsort(data.mean(axis=0).to_numpy())
    if descending:
        order = order[::-1]
    return data.columns[order].tolist()
