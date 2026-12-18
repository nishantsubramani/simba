"""Phase 2 — prowl: representative dataset discovery (paper §3, Table 3, Figure 2).

For a benchmark and a *method* (one of the nine similarity measures or a
baseline) prowl

1. splits the models 80/20 and keeps the training models,
2. orders the datasets — Algorithm 1 on the method's similarity matrix, or a
   random / greedy-mean baseline ordering,
3. for every prefix ``S`` of the ordering computes the coverage
   ``eta(S) = Pearson(MWR(B), MWR(B_S))`` between each model's mean win rate on
   the full benchmark and on ``S`` alone (Eq. 6-7),
4. reports the coverage curve, its normalized signed area (SCAUC) and the size
   of the smallest prefix reaching 95 % coverage (``|S*|``).

Run as ``python -m simba.prowl --benchmark helm --method l3`` or, for one draw
of the random baseline, ``--method random --iteration 17``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import pearsonr

from .coverage import mean_score_ordering, random_ordering, representative_subset
from .data import (
    BENCHMARKS,
    DEFAULT_SEED,
    load_benchmark,
    mean_win_rates,
    resolve_benchmark,
    split_models,
)
from .similarity import ALL_METHODS, SIMILARITY_FUNCTIONS

DEFAULT_COVERAGE_THRESHOLD = 0.95


def order_datasets(
    train: pd.DataFrame,
    method: str,
    beam_width: int = 1,
    seed: int = DEFAULT_SEED,
    iteration: int = 0,
) -> Dict[str, Any]:
    """Order the datasets of ``train`` with a similarity measure or a baseline.

    Returns a dict with ``dataset_names`` plus, for similarity-based methods,
    ``incremental_proxy_coverage`` and ``total_proxy_coverage`` from
    :func:`simba.coverage.representative_subset`.  The random baseline is
    seeded with ``seed + iteration`` so every iteration is a distinct,
    reproducible draw.
    """
    names = list(train.columns)
    if method == "random":
        return {"dataset_names": random_ordering(names, seed + iteration),
                "incremental_proxy_coverage": [], "total_proxy_coverage": None}
    if method in ("greedy-max", "greedy-min"):
        return {"dataset_names": mean_score_ordering(train, descending=(method == "greedy-max")),
                "incremental_proxy_coverage": [], "total_proxy_coverage": None}
    similarity = SIMILARITY_FUNCTIONS[method](train)
    return representative_subset(names, similarity, coverage_level=1.0, beam_width=beam_width)


def coverage_curve(train: pd.DataFrame, ordering: Sequence[str]) -> List[float]:
    """Coverage ``eta`` (Eq. 7) for every prefix of ``ordering``.

    ``eta`` is the Pearson correlation between the models' mean win rates on
    the whole benchmark and on the prefix.  If the prefix gives every model the
    same mean win rate the correlation is undefined and recorded as 0.
    """
    reference = mean_win_rates(train).to_numpy()
    curve = []
    for k in range(1, len(ordering) + 1):
        subset = mean_win_rates(train, ordering[:k]).to_numpy()
        curve.append(0.0 if np.allclose(subset, subset[0]) else float(pearsonr(reference, subset)[0]))
    return curve


def subset_coverage_auc(curve: Sequence[float]) -> float:
    """SCAUC: signed trapezoidal area under the coverage curve, normalized to [-1, 1].

    The curve has one point per subset size 1..d; dividing by ``d - 1`` makes a
    curve that is constantly 1 score exactly 1.
    """
    return float(trapezoid(curve) / (len(curve) - 1))


def smallest_covering_size(curve: Sequence[float], threshold: float = DEFAULT_COVERAGE_THRESHOLD) -> Optional[int]:
    """``|S*|``: the smallest subset size whose coverage is at least ``threshold``."""
    for k, value in enumerate(curve, start=1):
        if value >= threshold:
            return k
    return None


def run_prowl(
    train: pd.DataFrame,
    method: str,
    beam_width: int = 1,
    seed: int = DEFAULT_SEED,
    iteration: int = 0,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
) -> Dict[str, Any]:
    """Run the prowl phase on the training models and return all metrics.

    Keys: ``dataset_names_in_order``, ``incremental_proxy_coverage``,
    ``total_proxy_coverage``, ``incremental_coverage`` (eta per prefix),
    ``total_coverage``, ``subset_coverage_auc`` (SCAUC) and
    ``size_of_S_star_0.95_coverage`` (``|S*|``; the key keeps the historical
    name even if ``coverage_threshold`` differs).
    """
    ordering = order_datasets(train, method, beam_width, seed, iteration)
    curve = coverage_curve(train, ordering["dataset_names"])
    return {
        "dataset_names_in_order": ordering["dataset_names"],
        "incremental_proxy_coverage": ordering["incremental_proxy_coverage"],
        "total_proxy_coverage": ordering["total_proxy_coverage"],
        "incremental_coverage": curve,
        "total_coverage": curve[-1],
        "subset_coverage_auc": subset_coverage_auc(curve),
        "size_of_S_star_0.95_coverage": smallest_covering_size(curve, coverage_threshold),
        "coverage_threshold": coverage_threshold,
    }


def prowl_result_path(output_dir: Path, benchmark: str, method: str, beam_width: int = 1, iteration: int = 0) -> Path:
    """Where prowl results are stored (layout shared with the original experiments)."""
    return Path(output_dir) / "prowl" / benchmark / f"beam_search_beamwidth={beam_width}_{method}_{iteration}_results.json"


def run_and_save(
    benchmark: str,
    output_dir: Path,
    method: str,
    beam_width: int = 1,
    iteration: int = 0,
    seed: int = DEFAULT_SEED,
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
    overwrite: bool = False,
) -> Path:
    """Run prowl for one (benchmark, method, beam width, iteration) and save the JSON."""
    name, _ = resolve_benchmark(benchmark)
    path = prowl_result_path(output_dir, name, method, beam_width, iteration)
    if path.exists() and not overwrite:
        logging.info("prowl: %s exists, skipping", path)
        return path
    train, _ = split_models(load_benchmark(benchmark), seed=seed)
    results = run_prowl(train, method, beam_width, seed, iteration, coverage_threshold)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logging.info("prowl %s %s bw=%d it=%d: SCAUC=%.3f |S*|=%s", name, method, beam_width, iteration,
                 results["subset_coverage_auc"], results["size_of_S_star_0.95_coverage"])
    return path


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the prowl phase."""
    parser = argparse.ArgumentParser(description="SimBA prowl: representative dataset discovery")
    parser.add_argument("--benchmark", required=True, help=f"one of {sorted(BENCHMARKS)} or a CSV path")
    parser.add_argument("--method", default="l3", choices=ALL_METHODS,
                        help="similarity measure for Algorithm 1, or a baseline ordering")
    parser.add_argument("--beam-width", type=int, default=1, help="1 = greedy Algorithm 1 (paper default)")
    parser.add_argument("--iteration", type=int, default=0,
                        help="draw index for --method random (seeded with seed + iteration)")
    parser.add_argument("--coverage-threshold", type=float, default=DEFAULT_COVERAGE_THRESHOLD,
                        help="coverage level defining |S*| (paper: 0.95)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None) -> None:
    """Entry point: ``python -m simba.prowl ...``."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    path = run_and_save(args.benchmark, args.output_dir, args.method, args.beam_width, args.iteration,
                        args.seed, args.coverage_threshold, args.overwrite)
    print(f"prowl results written to {path}")


if __name__ == "__main__":
    main()
