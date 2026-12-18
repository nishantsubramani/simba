"""Build the paper's tables and figures from saved results.

Reads the JSON files written by :mod:`simba.stalk`, :mod:`simba.prowl` and
:mod:`simba.pounce` under a results directory and produces

* Tables 1 & 2 – relationship-type counts between datasets / models (stalk),
* Table 3      – SCAUC and ``|S*|`` per method and benchmark (prowl),
* Table 6      – proportion of random runs each method beats (prowl),
* beam-width ablation – SCAUC / ``|S*|`` per beam width, when available,
* Table 4 & 5  – AUC-MSE per regressor without / with training noise (pounce),
* k-fold table – mean ± std AUC-MSE over folds (pounce ``--kfold``), when available,
* Figure 2     – coverage curves (``figures/coverage_curves.pdf``),
* Figure 3     – MSE curves under noise (``figures/pounce_mse_curves.pdf``).

Everything is printed as Markdown and written to ``<report-dir>/tables.md``
(default ``<results-dir>/report``); figures go to ``<report-dir>/figures``.
Run as ``python -m simba.report --results-dir results``.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.integrate import trapezoid  # noqa: E402

from .data import BENCHMARKS, benchmark_title  # noqa: E402
from .pounce import REGRESSOR_DISPLAY_NAMES, REGRESSORS, pounce_result_path  # noqa: E402
from .prowl import prowl_result_path  # noqa: E402
from .similarity import DISPLAY_NAMES, SIMILARITY_FUNCTIONS  # noqa: E402
from .stalk import relationship_counts  # noqa: E402

#: Method order of the paper's Table 3.
TABLE3_METHODS = ["greedy-min", "greedy-max"] + list(SIMILARITY_FUNCTIONS)
#: Fixed colours per method so a method keeps its colour across every figure.
METHOD_COLORS = {
    "pearson": "#4477AA", "spearman": "#66CCEE", "kendall-tau": "#228833", "cosine": "#CCBB44",
    "euclidean": "#EE6677", "l1": "#AA3377", "l3": "#BB5566", "wasserstein": "#EE8866",
    "jensen-shannon": "#44AA99", "greedy-max": "#555555", "greedy-min": "#999999", "random": "#000000",
}
REGRESSOR_COLORS = {"knn": "#4477AA", "linear": "#EE6677", "mlp": "#228833", "mlp2": "#AA3377"}
REGRESSOR_MARKERS = {"knn": "o", "linear": "s", "mlp": "^", "mlp2": "D"}


def _save_figure(fig, out_path: Path) -> Path:
    """Save a figure as the requested file and as a PNG sibling (for quick viewing)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Load a JSON file, returning None if it does not exist or is unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _format_cell(value, floatfmt: str) -> str:
    """Format one table cell: NaN/None as '-', floats with ``floatfmt``, everything else as text."""
    if value is None:
        return "-"
    if isinstance(value, (float, np.floating)):
        return "-" if np.isnan(value) else floatfmt.format(value)
    return str(value)


def _format_count(value) -> str:
    """Format a subset size: integers as integers, means (e.g. the random baseline) with one decimal."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return f"{int(value)}" if float(value).is_integer() else f"{value:.1f}"


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra dependencies).

    Columns whose name contains ``|S*|`` are formatted as counts.
    """
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [_format_count(v) if "|S*|" in str(c) else _format_cell(v, floatfmt) for c, v in row.items()]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- stalk
def stalk_tables(results_dir: Path, benchmarks: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """Tables 1 and 2: counts of relationship types between datasets and between models."""
    tables = {}
    for what in ("datasets", "models"):
        table: Dict[str, Dict[str, int]] = {}
        for b in benchmarks:
            data = _read_json(results_dir / "stalk" / f"{b}_both_results.json") or \
                _read_json(results_dir / "stalk" / f"{b}_{what}_results.json")
            if not data or what not in data:
                continue
            table[benchmark_title(b)] = relationship_counts(data[what])
        if table:
            df = pd.DataFrame(table)
            df.index = [i.upper() if i != "total" else "Total" for i in df.index]
            df.index.name = f"Relationships ({what})"
            tables[what] = df
    return tables


# --------------------------------------------------------------------------- prowl
def load_random_runs(results_dir: Path, benchmark: str, max_runs: int = 1000) -> List[Dict[str, Any]]:
    """All saved RANDOM-baseline prowl runs of a benchmark (iteration 0.., at most ``max_runs``)."""
    pattern = str(prowl_result_path(results_dir, benchmark, "random", 1, "*"))
    runs = []
    for path in sorted(glob.glob(pattern), key=lambda p: int(re.search(r"_(\d+)_results\.json$", p).group(1))):
        data = _read_json(Path(path))
        if data:
            runs.append(data)
        if len(runs) >= max_runs:
            break
    return runs


def truncated_scauc(curve: Sequence[float], size: int) -> float:
    """SCAUC restricted to the first ``size`` subset sizes (the "Max2" metric of Table 6)."""
    return float(trapezoid(curve[:size]) / size)


def prowl_tables(results_dir: Path, benchmarks: Sequence[str], beam_width: int = 1) -> Dict[str, pd.DataFrame]:
    """Table 3 (SCAUC, |S*|) and Table 6 (proportion of random runs beaten) for a beam width."""
    rows3: Dict[str, Dict[str, Any]] = {}
    rows6: Dict[str, Dict[str, Any]] = {}
    for b in benchmarks:
        title = benchmark_title(b)
        randoms = load_random_runs(results_dir, b)
        rand_auc = np.array([r["subset_coverage_auc"] for r in randoms]) if randoms else None
        rand_curves = np.array([r["incremental_coverage"] for r in randoms]) if randoms else None
        if randoms:
            label = f"Random (n={len(randoms)})"
            rows3.setdefault(label, {})[f"{title} SCAUC"] = float(rand_auc.mean())
            rows3[label][f"{title} |S*|"] = float(np.mean([r["size_of_S_star_0.95_coverage"] for r in randoms]))
        for method in TABLE3_METHODS:
            bw = 1 if method.startswith("greedy") else beam_width
            res = _read_json(prowl_result_path(results_dir, b, method, bw, 0))
            if not res:
                continue
            name = DISPLAY_NAMES[method]
            rows3.setdefault(name, {})[f"{title} SCAUC"] = res["subset_coverage_auc"]
            rows3[name][f"{title} |S*|"] = res["size_of_S_star_0.95_coverage"]
            if randoms:
                curve = res["incremental_coverage"]
                size = max(2, res["size_of_S_star_0.95_coverage"] or 2)
                rows6.setdefault(name, {})[f"{title} AUC"] = float(np.mean(res["subset_coverage_auc"] >= rand_auc))
                rows6[name][f"{title} Max2"] = float(np.mean(
                    truncated_scauc(curve, size) >= trapezoid(rand_curves[:, :size], axis=1) / size))
    out = {}
    if rows3:
        df = pd.DataFrame(rows3).T
        df.index.name = f"Method (beam width {beam_width})"
        out["table3"] = df
    if rows6:
        df = pd.DataFrame(rows6).T
        df.index.name = "Method vs. random"
        out["table6"] = df
    return out


def beam_width_table(results_dir: Path, benchmarks: Sequence[str], beam_widths=(1, 5, 10, 20)) -> Optional[pd.DataFrame]:
    """Ablation: SCAUC / |S*| for every similarity method and beam width that has results."""
    rows = {}
    for b in benchmarks:
        for method in SIMILARITY_FUNCTIONS:
            for bw in beam_widths:
                res = _read_json(prowl_result_path(results_dir, b, method, bw, 0))
                if res:
                    row = rows.setdefault(f"{benchmark_title(b)} / {DISPLAY_NAMES[method]}", {})
                    row[f"SCAUC bw={bw}"] = res["subset_coverage_auc"]
                    row[f"|S*| bw={bw}"] = res["size_of_S_star_0.95_coverage"]
    if not rows or all(len(v) <= 2 for v in rows.values()):
        return None
    df = pd.DataFrame(rows).T
    df.index.name = "Benchmark / method"
    return df


def plot_coverage_curves(results_dir: Path, benchmarks: Sequence[str], out_path: Path, beam_width: int = 1) -> Optional[Path]:
    """Figure 2: coverage eta versus |S| for every method, one panel per benchmark."""
    panels = []
    for b in benchmarks:
        series = {}
        randoms = load_random_runs(results_dir, b)
        if randoms:
            series["random"] = np.mean([r["incremental_coverage"] for r in randoms], axis=0)
        for method in list(SIMILARITY_FUNCTIONS) + ["greedy-max", "greedy-min"]:
            res = _read_json(prowl_result_path(results_dir, b, method, 1 if method.startswith("greedy") else beam_width, 0))
            if res:
                series[method] = res["incremental_coverage"]
        if series:
            panels.append((b, series))
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.6), sharey=True, squeeze=False)
    for ax, (b, series) in zip(axes[0], panels):
        for method, curve in series.items():
            x = np.arange(1, len(curve) + 1)
            baseline = method in ("random", "greedy-max", "greedy-min")
            ax.plot(x, curve, color=METHOD_COLORS[method], linewidth=2, linestyle="--" if baseline else "-",
                    marker=None if baseline else "o", markersize=3, label=DISPLAY_NAMES[method])
        ax.set_title(benchmark_title(b), fontsize=14)
        ax.set_xlabel("Number of datasets in S", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.73, 1.02)
    axes[0][0].set_ylabel(r"Coverage ($\eta$)", fontsize=12)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    return _save_figure(fig, out_path)


# --------------------------------------------------------------------------- pounce
def load_noise_runs(results_dir: Path, benchmark: str, method: str, regressor: str, noise_var: float,
                    beam_width: int = 1, max_runs: int = 100) -> List[Dict[str, Any]]:
    """All saved pounce results for one (benchmark, method, regressor, noise variance), by noise iteration."""
    runs = []
    for it in range(max_runs):
        res = _read_json(pounce_result_path(results_dir, benchmark, method, beam_width, 0, regressor, noise_var, it))
        if res:
            runs.append(res)
    return runs


def pounce_tables(results_dir: Path, benchmarks: Sequence[str], method: str = "l3",
                  noise_vars=(0.05, 0.1), beam_width: int = 1) -> Dict[str, pd.DataFrame]:
    """Table 4 (no noise) and Table 5 (mean AUC-MSE over noise draws) for one similarity method."""
    tables = {}
    for noise_var in (0.0, *noise_vars):
        rows = {}
        draws = set()
        for regressor in REGRESSORS:
            for b in benchmarks:
                runs = load_noise_runs(results_dir, b, method, regressor, noise_var, beam_width,
                                       max_runs=1 if noise_var == 0 else 100)
                if runs:
                    rows.setdefault(REGRESSOR_DISPLAY_NAMES[regressor], {})[benchmark_title(b)] = \
                        float(np.mean([r["mse_auc"] for r in runs]))
                    draws.add(len(runs))
        if rows:
            df = pd.DataFrame(rows).T
            caption = f"AUC-MSE, {DISPLAY_NAMES[method]}"
            if noise_var:
                n = "/".join(str(x) for x in sorted(draws))
                caption += f", noise var {noise_var} (mean of {n} draws)"
            else:
                caption += ", no noise"
            df.index.name = caption
            tables[f"noise={noise_var}"] = df
    return tables


def kfold_table(results_dir: Path, benchmarks: Sequence[str], method: str = "l3", beam_width: int = 1) -> Optional[pd.DataFrame]:
    """§7.2: mean ± std of AUC-MSE across K folds for every regressor, when k-fold results exist."""
    rows = {}
    for regressor in REGRESSORS:
        for b in benchmarks:
            for path in glob.glob(str(pounce_result_path(results_dir, b, method, beam_width, 0, regressor, k_folds="*"))):
                res = _read_json(Path(path))
                if res:
                    rows.setdefault(REGRESSOR_DISPLAY_NAMES[regressor], {})[f"{benchmark_title(b)} (k={res['k_folds']})"] = \
                        f"{res['mean_mse_auc']:.4f} ± {res['std_mse_auc']:.4f}"
    if not rows:
        return None
    df = pd.DataFrame(rows).T
    df.index.name = f"K-fold AUC-MSE, {DISPLAY_NAMES[method]}"
    return df


def plot_pounce_curves(results_dir: Path, benchmarks: Sequence[str], out_path: Path, method: str = "l3",
                       noise_vars=(0.05, 0.1), beam_width: int = 1) -> Optional[Path]:
    """Figure 3: test MSE versus |S| per regressor; rows = noise level, columns = benchmark.

    Noisy rows show the mean over noise draws with a ±2 std band.
    """
    levels = [0.0, *noise_vars]
    fig, axes = plt.subplots(len(levels), len(benchmarks), figsize=(4.2 * len(benchmarks), 2.9 * len(levels)),
                             sharey=True, squeeze=False)
    drew = False
    for row, noise_var in enumerate(levels):
        for col, b in enumerate(benchmarks):
            ax = axes[row][col]
            for regressor in REGRESSORS:
                runs = load_noise_runs(results_dir, b, method, regressor, noise_var, beam_width,
                                       max_runs=1 if noise_var == 0 else 100)
                if not runs:
                    continue
                drew = True
                curves = np.array([r["incremental_mse"] for r in runs])
                mean, std = curves.mean(axis=0), curves.std(axis=0)
                x = np.arange(1, len(mean) + 1)
                ax.plot(x, mean, color=REGRESSOR_COLORS[regressor], marker=REGRESSOR_MARKERS[regressor],
                        markersize=3, linewidth=2, label=REGRESSOR_DISPLAY_NAMES[regressor])
                if noise_var and len(runs) > 1:
                    ax.fill_between(x, mean - 2 * std, mean + 2 * std, color=REGRESSOR_COLORS[regressor], alpha=0.15)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(-0.02, 0.17)
            if row == 0:
                ax.set_title(benchmark_title(b), fontsize=14)
            if row == len(levels) - 1:
                ax.set_xlabel("Number of datasets in S", fontsize=12)
            if col == 0:
                ax.set_ylabel("MSE (no noise)" if noise_var == 0 else f"MSE (noise var {noise_var})", fontsize=12)
    if not drew:
        plt.close(fig)
        return None
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return _save_figure(fig, out_path)


# --------------------------------------------------------------------------- driver
def build_report(results_dir: Path, benchmarks: Sequence[str], pounce_method: str = "l3",
                 report_dir: Optional[Path] = None) -> str:
    """Assemble every table and figure into one Markdown document and return it.

    Figures are written under ``report_dir / "figures"`` (default
    ``results_dir / "report"``); nothing else in ``results_dir`` is touched.
    """
    figures_dir = (report_dir or results_dir / "report") / "figures"
    sections = [f"# SimBA results report\n\nResults directory: `{results_dir}`\n"]

    stalk = stalk_tables(results_dir, benchmarks)
    if "datasets" in stalk:
        sections.append("## Table 1 — dataset comparison (stalk)\n\n" + to_markdown(stalk["datasets"], "{:.0f}"))
    if "models" in stalk:
        sections.append("## Table 2 — model comparison (stalk)\n\n" + to_markdown(stalk["models"], "{:.0f}"))

    prowl = prowl_tables(results_dir, benchmarks)
    if "table3" in prowl:
        sections.append("## Table 3 — representative subset discovery (prowl)\n\n"
                        "SCAUC = normalized area under the coverage curve (higher is better); "
                        "|S*| = smallest subset with coverage >= 0.95 (lower is better).\n\n" + to_markdown(prowl["table3"]))
    if "table6" in prowl:
        sections.append("## Table 6 — proportion of random runs matched or beaten (prowl)\n\n"
                        "AUC compares full SCAUC; Max2 compares SCAUC truncated at max(2, |S*|).\n\n" + to_markdown(prowl["table6"]))
    beams = beam_width_table(results_dir, benchmarks)
    if beams is not None:
        sections.append("## Beam-width ablation (prowl)\n\n" + to_markdown(beams))
    fig2 = plot_coverage_curves(results_dir, benchmarks, figures_dir / "coverage_curves.pdf")
    if fig2:
        sections.append(f"Figure 2 written to `{fig2}`.")

    pounce = pounce_tables(results_dir, benchmarks, pounce_method)
    if "noise=0.0" in pounce:
        sections.append("## Table 4 — performance prediction, AUC-MSE (pounce)\n\n" + to_markdown(pounce["noise=0.0"]))
    noisy = [k for k in pounce if k != "noise=0.0"]
    if noisy:
        sections.append("## Table 5 — AUC-MSE with training noise (pounce)\n\n" +
                        "\n\n".join(to_markdown(pounce[k]) for k in noisy))
    kfold = kfold_table(results_dir, benchmarks, pounce_method)
    if kfold is not None:
        sections.append("## K-fold split robustness, AUC-MSE mean ± std (pounce)\n\n" + to_markdown(kfold))
    fig3 = plot_pounce_curves(results_dir, benchmarks, figures_dir / "pounce_mse_curves.pdf", pounce_method)
    if fig3:
        sections.append(f"Figure 3 written to `{fig3}`.")
    return "\n\n".join(sections) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface for the report."""
    parser = argparse.ArgumentParser(description="SimBA: build the paper's tables and figures from saved results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    parser.add_argument("--pounce-method", default="l3", choices=list(SIMILARITY_FUNCTIONS),
                        help="similarity method whose pounce results to report (paper: l3)")
    parser.add_argument("--report-dir", type=Path, default=None,
                        help="where tables.md and figures/ are written (default: <results-dir>/report)")
    return parser


def write_report(results_dir: Path, benchmarks: Sequence[str], pounce_method: str = "l3",
                 report_dir: Optional[Path] = None) -> Path:
    """Build the report and write it to ``<report_dir>/tables.md``; returns that path."""
    report_dir = report_dir or results_dir / "report"
    text = build_report(results_dir, benchmarks, pounce_method, report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / "tables.md"
    out.write_text(text)
    return out


def main(argv=None) -> None:
    """Entry point: ``python -m simba.report ...``."""
    args = build_parser().parse_args(argv)
    out = write_report(args.results_dir, args.benchmarks, args.pounce_method, args.report_dir)
    print(out.read_text())
    print(f"(written to {out})")


if __name__ == "__main__":
    main()
