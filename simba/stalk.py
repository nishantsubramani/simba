"""Phase 1 — stalk: dataset & model comparison (paper §2, Tables 1 and 2).

For every pair of datasets (columns of the performance matrix) we fit six
regressors — {linear, exponential, power-law} x {predict j from i, predict i
from j} — and keep the one with the highest R².  If that R² is below a
threshold (0.5 in the paper) the pair is labelled ``none``.  Model comparison
runs the identical procedure on pairs of models (rows), i.e. on the transposed
matrix.  The whole matrix (all models) is used; no train/test split.

Run as ``python -m simba.stalk --benchmark helm --what both``.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from .data import BENCHMARKS, load_benchmark, resolve_benchmark

RELATIONSHIP_TYPES = ("linear", "power-law", "exponential")
DIRECTIONS = ("x_y", "y_x")
DEFAULT_NONE_THRESHOLD = 0.5
_EPS = 1e-10


def power_law(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Power-law relationship ``y = a * x ** b``."""
    return a * np.power(x, b)


def exponential(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Exponential relationship ``y = a * exp(b * x)``."""
    return a * np.exp(b * x)


def fit_r2(x: np.ndarray, y: np.ndarray, relationship_type: str) -> float:
    """R² of the best-fitting curve of ``relationship_type`` predicting ``y`` from ``x``.

    * ``linear``: ordinary least squares.
    * ``power-law`` / ``exponential``: non-linear least squares via
      ``scipy.optimize.curve_fit`` (``maxfev=5000``).  Non-positive values that
      would break the functional form are nudged to ``1e-10``; a fit that fails
      to converge yields ``-1`` so it can never be selected as best.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if relationship_type == "linear":
        y_pred = LinearRegression().fit(x.reshape(-1, 1), y).predict(x.reshape(-1, 1))
        return float(r2_score(y, y_pred))

    if relationship_type == "power-law":
        x = np.where(x <= 0, x + _EPS, x)
        y = np.where(y <= 0, y + _EPS, y)
        func = power_law
    elif relationship_type == "exponential":
        y = np.where(y <= 0, y + _EPS, y)
        func = exponential
    else:
        raise ValueError(f"Unknown relationship type: {relationship_type}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params, _ = curve_fit(func, x, y, maxfev=5000)
            y_pred = func(x, *params)
        return float(r2_score(y, y_pred))
    except Exception:  # curve_fit raises RuntimeError when it fails to converge
        return -1.0


def classify_pair(x: np.ndarray, y: np.ndarray, none_threshold: float) -> Dict[str, Any]:
    """Best relationship between two score vectors.

    Tries every relationship type in both directions and returns the
    ``r2``, ``relationship_type`` and ``direction`` (``x_y`` = predict y from x)
    of the best fit, relabelling the type as ``none`` if ``r2 < none_threshold``.
    """
    best_r2, best_type, best_direction = -1.0, None, None
    for relationship_type in RELATIONSHIP_TYPES:
        for direction in DIRECTIONS:
            r2 = fit_r2(x, y, relationship_type) if direction == "x_y" else fit_r2(y, x, relationship_type)
            if r2 > best_r2:
                best_r2, best_type, best_direction = r2, relationship_type, direction
    if best_r2 < none_threshold:
        best_type = "none"
    return {"r2": best_r2, "relationship_type": best_type, "direction": best_direction}


def analyze_relationships(
    data: pd.DataFrame,
    none_threshold: float = DEFAULT_NONE_THRESHOLD,
    what: str = "datasets",
) -> List[Dict[str, Any]]:
    """Classify the relationship of every pair of datasets (or models).

    ``what="datasets"`` compares columns; ``what="models"`` compares rows.  The
    result is a list of dicts (``dataset_a``, ``dataset_b``, ``r2``,
    ``relationship_type``, ``direction``), one per unordered pair, sorted by
    R² descending.  Key names say ``dataset`` for both modes for backward
    compatibility with the saved results.
    """
    if what not in ("datasets", "models"):
        raise ValueError("what must be 'datasets' or 'models'")
    frame = data.T if what == "models" else data
    names = list(frame.columns)
    results = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            record = classify_pair(frame[name_a].to_numpy(), frame[name_b].to_numpy(), none_threshold)
            results.append({"dataset_a": name_a, "dataset_b": name_b, **record})
    results.sort(key=lambda r: r["r2"], reverse=True)
    return results


def relationship_counts(results: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count pairs per relationship type (the numbers reported in Tables 1 and 2)."""
    counts = {t: 0 for t in ("linear", "exponential", "power-law", "none")}
    for r in results:
        counts[r["relationship_type"]] = counts.get(r["relationship_type"], 0) + 1
    counts["total"] = len(results)
    return counts


def stalk_result_path(output_dir: Path, benchmark: str, what: str) -> Path:
    """Where :func:`run_and_save` stores the stalk results of a benchmark."""
    return Path(output_dir) / "stalk" / f"{benchmark}_{what}_results.json"


def run_and_save(
    benchmark: str,
    output_dir: Path,
    what: str = "both",
    none_threshold: float = DEFAULT_NONE_THRESHOLD,
    keep_aggregates: bool = False,
    overwrite: bool = False,
) -> Path:
    """Run the stalk phase for a benchmark and save a JSON with ``datasets``/``models`` keys.

    ``keep_aggregates=True`` keeps benchmark aggregate columns (HELM's
    ``Mean win rate``) as entries of each *model's* score vector when comparing
    models.  Dataset comparison never includes them.  This reproduces the
    paper's Table 2 numbers for HELM exactly; the default (dropping them) is
    the cleaner choice and only changes HELM's model-comparison counts.
    """
    name, _ = resolve_benchmark(benchmark)
    path = stalk_result_path(output_dir, name, what)
    if path.exists() and not overwrite:
        logging.info("stalk: %s exists, skipping", path)
        return path
    data = load_benchmark(benchmark)
    results: Dict[str, Any] = {}
    if what in ("datasets", "both"):
        results["datasets"] = analyze_relationships(data, none_threshold, "datasets")
    if what in ("models", "both"):
        model_data = load_benchmark(benchmark, drop_aggregates=False) if keep_aggregates else data
        results["models"] = analyze_relationships(model_data, none_threshold, "models")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    for key, value in results.items():
        logging.info("stalk %s %s: %s", name, key, relationship_counts(value))
    return path


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the stalk phase."""
    parser = argparse.ArgumentParser(description="SimBA stalk: dataset & model comparison")
    parser.add_argument("--benchmark", required=True, help=f"one of {sorted(BENCHMARKS)} or a CSV path")
    parser.add_argument("--what", default="both", choices=["datasets", "models", "both"])
    parser.add_argument("--none-threshold", type=float, default=DEFAULT_NONE_THRESHOLD,
                        help="R^2 below which a pair is labelled 'none' (paper: 0.5)")
    parser.add_argument("--keep-aggregates", action="store_true",
                        help="keep aggregate columns (HELM 'Mean win rate') in model vectors when comparing "
                             "models; reproduces the paper's HELM Table 2 counts exactly")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None) -> None:
    """Entry point: ``python -m simba.stalk ...``."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    path = run_and_save(args.benchmark, args.output_dir, args.what, args.none_threshold,
                        args.keep_aggregates, args.overwrite)
    print(f"stalk results written to {path}")


if __name__ == "__main__":
    main()
