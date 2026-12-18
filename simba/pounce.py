"""Phase 3 — pounce: performance prediction (paper §4, §7, Tables 4-5, Figure 3).

Given the dataset ordering found by prowl, pounce trains a regressor on the
*training* models that maps their scores on the first ``k`` datasets to their
scores on all remaining datasets, and measures the mean squared error of that
prediction on the held-out *test* models.  Doing this for ``k = 1 .. d-1``
traces an MSE curve whose normalized area is AUC-MSE (lower is better).

Two robustness analyses from the paper are included:

* noise (§7.1): Gaussian noise ``N(0, noise_var)`` is added to the training
  matrix before fitting; repeat over many ``--noise-iteration`` draws and
  average;
* data splits (§7.2): ``--kfold K`` performs K-fold cross-validation over the
  training models (no test models are used) and reports the spread of AUC-MSE.

Run as ``python -m simba.pounce --benchmark helm --method l3 --regressor linear``.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.exceptions import ConvergenceWarning, DataConversionWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from .data import BENCHMARKS, DEFAULT_SEED, load_benchmark, resolve_benchmark, split_models
from .prowl import order_datasets, prowl_result_path
from .similarity import ALL_METHODS

REGRESSORS = ("knn", "linear", "mlp", "mlp2")
REGRESSOR_DISPLAY_NAMES = {"linear": "Ridge", "knn": "KNN", "mlp": "MLP (1 layer)", "mlp2": "MLP (2 layer)"}
KNN_NEIGHBORS = 5
RIDGE_ALPHA = 1.0
#: L2 penalty of the MLPs.  The original implementation reused the Ridge alpha
#: for the MLPs, so this (fairly strong) value is what produced the paper's numbers.
MLP_ALPHA = 1.0
MLP_HIDDEN = {"mlp": (12,), "mlp2": (12, 12)}


def build_regressor(name: str, n_train: int, seed: int = DEFAULT_SEED):
    """Instantiate one of the four regressors of the paper.

    * ``knn``: K-nearest-neighbours with ``k = min(5, n_train)`` (Eq. 8);
    * ``linear``: ridge regression, ``alpha = 1``;
    * ``mlp`` / ``mlp2``: ReLU MLP with one hidden layer of 12 units or two of
      12 units, Adam, initial learning rate 1e-4 (adaptive), up to 1000 epochs.
    """
    if name == "knn":
        return KNeighborsRegressor(n_neighbors=min(KNN_NEIGHBORS, n_train))
    if name == "linear":
        return Ridge(alpha=RIDGE_ALPHA)
    if name in MLP_HIDDEN:
        return MLPRegressor(
            hidden_layer_sizes=MLP_HIDDEN[name],
            activation="relu",
            solver="adam",
            learning_rate_init=0.0001,
            learning_rate="adaptive",
            alpha=MLP_ALPHA,
            max_iter=1000,
            random_state=seed,
        )
    raise ValueError(f"Unknown regressor {name!r}; choose from {REGRESSORS}")


def add_noise(train: pd.DataFrame, noise_var: float, noise_seed: int) -> pd.DataFrame:
    """Return ``train + N(0, noise_var)`` (i.i.d. per cell) using a seeded legacy RNG.

    ``noise_var`` is a *variance*; the standard deviation is its square root.
    ``np.random.RandomState`` is used so that a seed reproduces the exact draws
    of the original experiments, which seeded the global numpy RNG.
    """
    if noise_var <= 0:
        return train
    rng = np.random.RandomState(noise_seed)
    return train + rng.normal(0.0, np.sqrt(noise_var), train.shape)


def mse_curve(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ordering: Sequence[str],
    regressor: str,
    seed: int = DEFAULT_SEED,
) -> list:
    """Test MSE when predicting the datasets outside ``S`` from those inside, for |S| = 1..d-1.

    For each prefix ``S`` of ``ordering`` a fresh regressor is fitted on the
    training models (features = scores on ``S``, targets = scores on the other
    datasets), predictions on the test models are clipped to [0, 1], and the MSE
    is averaged over every (test model, held-out dataset) cell.
    """
    all_datasets = list(train.columns)
    curve = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", DataConversionWarning)  # single-column targets at |S| = d-1
        for k in range(1, len(ordering)):
            inside = list(ordering[:k])
            outside = [d for d in all_datasets if d not in inside]
            model = build_regressor(regressor, n_train=train.shape[0], seed=seed)
            model.fit(train[inside], train[outside])
            preds = np.clip(model.predict(test[inside]), 0.0, 1.0).reshape(test.shape[0], -1)
            curve.append(float(np.mean((preds - test[outside].to_numpy()) ** 2)))
    return curve


def auc_mse(curve: Sequence[float]) -> float:
    """AUC-MSE: trapezoidal area under the MSE curve, normalized by the number of steps."""
    return float(trapezoid(curve) / (len(curve) - 1))


def run_pounce(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ordering: Sequence[str],
    regressor: str = "knn",
    seed: int = DEFAULT_SEED,
    noise_var: float = 0.0,
    noise_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the pounce phase for one regressor and return the MSE curve and its summaries.

    Noise (if ``noise_var > 0``) is added to the training matrix only; the test
    models are always evaluated against their clean scores.
    """
    noisy_train = add_noise(train, noise_var, seed if noise_seed is None else noise_seed)
    curve = mse_curve(noisy_train, test, ordering, regressor, seed)
    best = int(np.argmin(curve))
    return {
        "dataset_names_in_order": list(ordering),
        "incremental_mse": curve,
        "best_mse": float(curve[best]),
        "best_mse_datasets": list(ordering[: best + 1]),
        "mse_auc": auc_mse(curve),
    }


def run_pounce_kfold(
    train: pd.DataFrame,
    ordering: Sequence[str],
    regressor: str,
    k_folds: int,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """§7.2 split robustness: K-fold cross-validation of AUC-MSE over the training models.

    The training models are shuffled and split into ``k_folds`` folds; each
    fold in turn is the validation set.  Returns per-fold AUC-MSE values with
    their mean and standard deviation.  The paper uses 5 folds for HELM and 10
    for MMLU and BigBenchLite.
    """
    folds = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
    aucs, curves = [], []
    for fit_idx, val_idx in folds.split(train.index.to_numpy()):
        result = run_pounce(train.iloc[fit_idx], train.iloc[val_idx], ordering, regressor, seed)
        aucs.append(result["mse_auc"])
        curves.append(result["incremental_mse"])
    return {
        "dataset_names_in_order": list(ordering),
        "k_folds": k_folds,
        "fold_mse_auc": aucs,
        "fold_incremental_mse": curves,
        "mean_mse_auc": float(np.mean(aucs)),
        "std_mse_auc": float(np.std(aucs)),
    }


def pounce_result_path(
    output_dir: Path,
    benchmark: str,
    method: str,
    beam_width: int,
    iteration: int,
    regressor: str,
    noise_var: float = 0.0,
    noise_iteration: int = 0,
    k_folds: Optional[int] = None,
) -> Path:
    """Where pounce results are stored (layout shared with the original experiments)."""
    stem = f"beam_search_beamwidth={beam_width}_{method}_{iteration}_pouncemodel={regressor}"
    if k_folds is not None:
        name = f"{stem}_kfold={k_folds}_results.json"
    else:
        name = f"{stem}_noisevar={float(noise_var)}_noiseiter={noise_iteration}_results.json"
    return Path(output_dir) / "pounce" / benchmark / name


def get_ordering(
    train: pd.DataFrame,
    output_dir: Path,
    benchmark: str,
    method: str,
    beam_width: int,
    iteration: int,
    seed: int,
) -> list:
    """Dataset ordering for pounce: reuse the saved prowl result if present, else recompute it."""
    path = prowl_result_path(output_dir, benchmark, method, beam_width, iteration)
    if path.exists():
        with open(path) as f:
            return json.load(f)["dataset_names_in_order"]
    logging.info("pounce: no prowl result at %s; recomputing the ordering", path)
    return order_datasets(train, method, beam_width, seed, iteration)["dataset_names"]


def run_and_save(
    benchmark: str,
    output_dir: Path,
    method: str = "l3",
    regressor: str = "knn",
    beam_width: int = 1,
    iteration: int = 0,
    noise_var: float = 0.0,
    noise_iteration: int = 0,
    k_folds: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> Optional[Path]:
    """Run pounce for one configuration and save the JSON; returns the path (or None if skipped).

    A configuration with ``noise_var == 0`` and ``noise_iteration > 0`` is
    redundant (there is nothing random to repeat) and is skipped.
    """
    if noise_var == 0 and noise_iteration > 0 and k_folds is None:
        logging.info("pounce: noise_var=0 with noise_iteration>0 is redundant, skipping")
        return None
    name, _ = resolve_benchmark(benchmark)
    path = pounce_result_path(output_dir, name, method, beam_width, iteration, regressor, noise_var, noise_iteration, k_folds)
    if path.exists() and not overwrite:
        logging.info("pounce: %s exists, skipping", path)
        return path
    train, test = split_models(load_benchmark(benchmark), seed=seed)
    ordering = get_ordering(train, output_dir, name, method, beam_width, iteration, seed)
    if k_folds is not None:
        results = run_pounce_kfold(train, ordering, regressor, k_folds, seed)
    else:
        results = run_pounce(train, test, ordering, regressor, seed, noise_var, noise_seed=seed + noise_iteration)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logging.info("pounce %s %s %s: %s", name, method, regressor,
                 f"kfold mean AUC-MSE={results['mean_mse_auc']:.4f} std={results['std_mse_auc']:.4f}"
                 if k_folds is not None else f"AUC-MSE={results['mse_auc']:.4f}")
    return path


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the pounce phase."""
    parser = argparse.ArgumentParser(description="SimBA pounce: performance prediction")
    parser.add_argument("--benchmark", required=True, help=f"one of {sorted(BENCHMARKS)} or a CSV path")
    parser.add_argument("--method", default="l3", choices=ALL_METHODS,
                        help="prowl method whose ordering to use (paper: l3 = Minkowski p=3)")
    parser.add_argument("--regressor", default="knn", choices=REGRESSORS)
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--iteration", type=int, default=0, help="prowl iteration (only matters for --method random)")
    parser.add_argument("--noise-var", type=float, default=0.0,
                        help="variance of Gaussian noise added to the training matrix (paper: 0.05, 0.1)")
    parser.add_argument("--noise-iteration", type=int, default=0, help="noise draw index (seeded with seed + index)")
    parser.add_argument("--kfold", type=int, default=None,
                        help="instead of train/test, run K-fold CV over the training models (paper: 5 HELM, 10 others)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None) -> None:
    """Entry point: ``python -m simba.pounce ...``."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    path = run_and_save(args.benchmark, args.output_dir, args.method, args.regressor, args.beam_width,
                        args.iteration, args.noise_var, args.noise_iteration, args.kfold, args.seed, args.overwrite)
    print(f"pounce results written to {path}" if path else "nothing to do")


if __name__ == "__main__":
    main()
