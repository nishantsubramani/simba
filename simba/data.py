"""Loading benchmark performance matrices, splitting models, and win rates.

A benchmark is a matrix ``B`` with one row per model and one column per
dataset.  Every value is the *normalized* score of that model on that dataset:
``max(0, (x - x_random) / (1 - x_random))``, i.e. the fraction of the gap
between random-chance and perfect performance that the model closes (paper
Eq. 1).  The CSVs shipped in ``data/`` are already normalized this way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

#: Benchmarks analysed in the paper, keyed by the short name used on every CLI.
BENCHMARKS = {
    "helm": {"csv": DATA_DIR / "helm_core_normalized.csv", "title": "HELM"},
    "mmlu": {"csv": DATA_DIR / "mmlu_normalized.csv", "title": "MMLU"},
    "bigbenchlite": {"csv": DATA_DIR / "bb_lite_normalized.csv", "title": "BigBenchLite"},
}

#: Columns that are benchmark-level aggregates rather than datasets.  They are
#: dropped on load so that they never enter similarity matrices, win rates or
#: regressors.  (Matching is case-insensitive.)  Note that MMLU's
#: ``"MMLU All Subjects - EM"`` column is deliberately *not* listed: the paper
#: treats it as one of MMLU's 58 datasets.
AGGREGATE_COLUMNS = {"mean win rate"}

#: Default random seed used throughout the paper's experiments.
DEFAULT_SEED = 42

#: Fraction of models held out as the test split (paper §5: 80/20 split).
DEFAULT_TEST_SIZE = 0.2


def resolve_benchmark(name_or_path: str) -> Tuple[str, Path]:
    """Map a CLI benchmark argument to ``(short_name, csv_path)``.

    ``name_or_path`` may be one of the keys of :data:`BENCHMARKS` or a path to
    any CSV with a ``Model`` column followed by one numeric column per dataset.
    For a path, the short name is the file stem.
    """
    if name_or_path in BENCHMARKS:
        return name_or_path, Path(BENCHMARKS[name_or_path]["csv"])
    path = Path(name_or_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Unknown benchmark {name_or_path!r}. Use one of {sorted(BENCHMARKS)} "
            "or a path to a CSV file."
        )
    return path.stem, path


def benchmark_title(name: str) -> str:
    """Human-readable benchmark name for tables and figures."""
    return BENCHMARKS.get(name, {}).get("title", name)


def load_benchmark(name_or_path: str, drop_aggregates: bool = True) -> pd.DataFrame:
    """Load a normalized performance matrix as a ``models x datasets`` DataFrame.

    Steps: read the CSV, use the ``Model`` column (or the first column if it is
    named ``model``/``index``) as the row index, drop any model with a missing
    value, and drop aggregate columns listed in :data:`AGGREGATE_COLUMNS` unless
    ``drop_aggregates`` is False.
    """
    _, csv_path = resolve_benchmark(name_or_path)
    data = pd.read_csv(csv_path)
    if "Model" in data.columns:
        data = data.set_index("Model")
    elif str(data.columns[0]).lower() in {"model", "index"}:
        data = data.set_index(data.columns[0])
    data = data.dropna(axis=0, how="any")
    if drop_aggregates:
        keep = [c for c in data.columns if str(c).strip().lower() not in AGGREGATE_COLUMNS]
        data = data[keep]
    return data.astype(float)


def split_models(
    data: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the *models* (rows) into train and test sets.

    All datasets stay in both splits; only models are partitioned.  With the
    defaults this gives HELM 23/6, MMLU 63/16 and BigBenchLite 36/9 models.
    """
    train_idx, test_idx = train_test_split(
        data.index.tolist(), test_size=test_size, random_state=seed
    )
    return data.loc[train_idx], data.loc[test_idx]


def compute_win_rates(data: pd.DataFrame, columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Pairwise win-rate matrix between models.

    Entry ``(i, j)`` is the fraction of the selected ``columns`` (datasets) on
    which model ``i`` scores *strictly* higher than model ``j``; ties count as
    losses, the diagonal is 0, and cells where either score is missing are
    skipped.  Vectorized equivalent of the paper's original loop implementation.
    """
    cols = list(data.columns) if columns is None else list(columns)
    scores = data[cols].to_numpy(dtype=float)
    a, b = scores[:, None, :], scores[None, :, :]
    valid = ~np.isnan(a) & ~np.isnan(b)
    wins = ((a > b) & valid).sum(axis=2)
    total = valid.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(total > 0, wins / total, 0.0)
    np.fill_diagonal(rates, 0.0)
    return pd.DataFrame(rates, index=data.index, columns=data.index)


def mean_win_rates(data: pd.DataFrame, columns: Optional[Iterable[str]] = None) -> pd.Series:
    """Mean win rate (MWR, paper Eq. 6) of every model over the given datasets.

    This is the row mean of :func:`compute_win_rates`.  The mean is taken over
    all ``m`` entries of the row (including the zero self-comparison) rather
    than ``m - 1``; the constant factor does not affect the Pearson-based
    coverage metric that consumes it.
    """
    return compute_win_rates(data, columns).mean(axis=1)

