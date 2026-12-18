"""One-command reproduction of every experiment in the paper.

Runs, for each benchmark, the stalk phase, every prowl configuration
(nine similarity measures, two greedy baselines and ``--random-iterations``
random orderings), every pounce configuration for the paper's similarity
measure (four regressors, no noise plus ``--noise-iterations`` draws at each
noise variance, and K-fold cross-validation), then builds the report.

Work is distributed over ``--jobs`` processes.  Finished configurations are
skipped on re-runs, so the script can be interrupted and resumed.

    python -m simba.run_all --output-dir results --jobs 8

Fewer random / noise iterations (e.g. ``--random-iterations 100
--noise-iterations 10``) give a quick approximate replication.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from . import pounce, prowl, report, stalk
from .data import BENCHMARKS
from .pounce import REGRESSORS
from .similarity import SIMILARITY_FUNCTIONS

#: Folds used for the §7.2 split-robustness analysis, per benchmark.
DEFAULT_KFOLDS = {"helm": 5, "mmlu": 10, "bigbenchlite": 10}

Task = Tuple[str, Dict[str, Any]]
_RUNNERS: Dict[str, Callable[..., Any]] = {
    "stalk": stalk.run_and_save,
    "prowl": prowl.run_and_save,
    "pounce": pounce.run_and_save,
}


def _run_task(task: Task):
    """Execute one task in a worker process (module-level so it can be pickled)."""
    phase, kwargs = task
    return _RUNNERS[phase](**kwargs)


def stalk_tasks(benchmarks, output_dir, overwrite) -> List[Task]:
    """One stalk run (datasets and models) per benchmark."""
    return [("stalk", dict(benchmark=b, output_dir=output_dir, what="both", overwrite=overwrite)) for b in benchmarks]


def prowl_tasks(benchmarks, output_dir, beam_widths, random_iterations, overwrite) -> List[Task]:
    """All prowl runs: similarity measures x beam widths, greedy baselines, random draws."""
    tasks: List[Task] = []
    for b in benchmarks:
        for method in SIMILARITY_FUNCTIONS:
            for bw in beam_widths:
                tasks.append(("prowl", dict(benchmark=b, output_dir=output_dir, method=method, beam_width=bw, overwrite=overwrite)))
        for method in ("greedy-max", "greedy-min"):
            tasks.append(("prowl", dict(benchmark=b, output_dir=output_dir, method=method, beam_width=1, overwrite=overwrite)))
        for it in range(random_iterations):
            tasks.append(("prowl", dict(benchmark=b, output_dir=output_dir, method="random", beam_width=1, iteration=it, overwrite=overwrite)))
    return tasks


def pounce_tasks(benchmarks, output_dir, method, noise_vars, noise_iterations, kfolds, overwrite) -> List[Task]:
    """All pounce runs for one similarity method: regressors x (clean, noisy draws, k-fold)."""
    tasks: List[Task] = []
    for b in benchmarks:
        for regressor in REGRESSORS:
            common = dict(benchmark=b, output_dir=output_dir, method=method, regressor=regressor, beam_width=1, overwrite=overwrite)
            tasks.append(("pounce", dict(**common, noise_var=0.0, noise_iteration=0)))
            for var in noise_vars:
                for it in range(noise_iterations):
                    tasks.append(("pounce", dict(**common, noise_var=var, noise_iteration=it)))
            if kfolds.get(b):
                tasks.append(("pounce", dict(**common, k_folds=kfolds[b])))
    return tasks


def run_tasks(tasks: List[Task], jobs: int, label: str) -> None:
    """Run tasks (in a process pool if ``jobs > 1``), printing progress; a failure is re-raised."""
    if not tasks:
        return
    start, step = time.time(), max(1, len(tasks) // 10)
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else nullcontext() as pool:
        finished = map(_run_task, tasks) if pool is None else \
            (f.result() for f in as_completed([pool.submit(_run_task, t) for t in tasks]))
        for done, _ in enumerate(finished, start=1):
            if done % step == 0 or done == len(tasks):
                print(f"{label}: {done}/{len(tasks)} ({time.time() - start:.0f}s)", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the full reproduction."""
    parser = argparse.ArgumentParser(description="Reproduce every SimBA experiment")
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    parser.add_argument("--phases", nargs="+", default=["stalk", "prowl", "pounce", "report"],
                        choices=["stalk", "prowl", "pounce", "report"])
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[1],
                        help="prowl beam widths (paper ablation: 1 5 10 20)")
    parser.add_argument("--random-iterations", type=int, default=1000, help="random-baseline draws (paper: 1000)")
    parser.add_argument("--pounce-method", default="l3", choices=list(SIMILARITY_FUNCTIONS),
                        help="similarity measure whose ordering pounce uses (paper: l3)")
    parser.add_argument("--noise-vars", type=float, nargs="+", default=[0.05, 0.1])
    parser.add_argument("--noise-iterations", type=int, default=100, help="noise draws per variance (paper: 100)")
    parser.add_argument("--no-kfold", action="store_true", help="skip the k-fold split-robustness runs")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv=None) -> None:
    """Entry point: ``python -m simba.run_all ...``."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    out = args.output_dir
    if "stalk" in args.phases:
        run_tasks(stalk_tasks(args.benchmarks, out, args.overwrite), args.jobs, "stalk")
    if "prowl" in args.phases:
        run_tasks(prowl_tasks(args.benchmarks, out, args.beam_widths, args.random_iterations, args.overwrite), args.jobs, "prowl")
    if "pounce" in args.phases:
        kfolds = {} if args.no_kfold else DEFAULT_KFOLDS
        run_tasks(pounce_tasks(args.benchmarks, out, args.pounce_method, args.noise_vars, args.noise_iterations, kfolds, args.overwrite),
                  args.jobs, "pounce")
    if "report" in args.phases:
        path = report.write_report(out, args.benchmarks, args.pounce_method)
        print(path.read_text())
        print(f"(written to {path})")


if __name__ == "__main__":
    main()
