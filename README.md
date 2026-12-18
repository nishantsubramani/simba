# SimBA: Simplifying Benchmark Analysis Using Performance Matrices Alone

[![Paper](https://img.shields.io/badge/Findings%20of%20EMNLP-2025-blue)](https://aclanthology.org/2025.findings-emnlp.711/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)

This repository contains the code and data for our paper

> **SimBA: Simplifying Benchmark Analysis Using Performance Matrices Alone**<br>
> Nishant Subramani\*, Alfredo Gomez\*, Mona Diab (\*equal contribution)<br>
> *Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 13220–13233<br>
> [[Paper]](https://aclanthology.org/2025.findings-emnlp.711/) [[PDF]](https://aclanthology.org/2025.findings-emnlp.711.pdf) [[BibTeX]](#citation)

Modern language models are evaluated on large benchmarks that are hard to make sense of. SimBA analyses a benchmark
using only its **performance matrix**: one row per model, one column per dataset, one score per cell. SimBA has
three phases:

| Phase | Question | Paper | Code |
|---|---|---|---|
| **stalk** | How strongly do datasets (and models) relate to each other? | §2, Tables 1–2 | [`simba/stalk.py`](simba/stalk.py) |
| **prowl** | Which small subset of datasets *covers* the benchmark, i.e. preserves how models rank? | §3, Table 3, Fig. 2 | [`simba/prowl.py`](simba/prowl.py) |
| **pounce** | Can that subset predict how a new model scores on the other datasets? | §4, §7, Tables 4–5, Fig. 3 | [`simba/pounce.py`](simba/pounce.py) |

<p align="center">
  <img src="assets/simba_overview.png" alt="Overview of the three SimBA phases: stalk, prowl and pounce" width="850"><br>
  <em>Figure 1 of the paper: SimBA's three phases. stalk compares datasets and models, prowl discovers a
  representative subset S, and pounce uses S to predict held-out models' scores on the remaining datasets D \ S.</em>
</p>

On HELM, MMLU and BigBench-Lite, **1/16, 1/58 and 21/74 datasets** reach ≥95% coverage of the full benchmark.
Using just those subsets, ridge and KNN regressors predict held-out models' remaining scores with near-zero
error (AUC-MSE ≈ 0.002–0.005).

## Contents

1. [Installation](#installation)
2. [Data](#data)
3. [Quick start](#quick-start)
4. [Reproducing the paper](#reproducing-the-paper)
5. [Running each phase](#running-each-phase)
6. [Using SimBA on your own benchmark](#using-simba-on-your-own-benchmark)
7. [Expected results](#expected-results)
8. [Implementation notes](#implementation-notes)
9. [Repository structure](#repository-structure)
10. [Citation](#citation)

## Installation

```bash
git clone https://github.com/nishantsubramani/simba.git
cd simba
conda create -n simba python=3.10 -y && conda activate simba
pip install -r requirements.txt
```

The only dependencies are numpy, pandas, scipy, scikit-learn and matplotlib, and everything runs on CPU. The
paper's numbers were produced with Python 3.10.18, numpy 2.2.6, pandas 2.3.0, scipy 1.15.3, scikit-learn 1.7.0 and
matplotlib 3.10.3. Run every command from the repository root as `python -m simba.<module>`.

## Data

`data/` contains the three normalized performance matrices used in the paper. Each value is the share of the gap
between random-chance and perfect performance that a model closes, `max(0, (x − x_random) / (1 − x_random))`
(paper Eq. 1), so every score lies in [0, 1].

| Benchmark | File | Models | Datasets | Source |
|---|---|---|---|---|
| HELM (core scenarios) | `data/helm_core_normalized.csv` | 29 | 16 | [Liang et al., 2023](https://crfm.stanford.edu/helm/) |
| MMLU | `data/mmlu_normalized.csv` | 79 | 58 | [Hendrycks et al., 2020](https://arxiv.org/abs/2009.03300) |
| BigBench-Lite | `data/bb_lite_normalized.csv` | 45 | 74 | [Srivastava et al., 2022](https://github.com/google/BIG-bench) |

Each file has a `Model` column followed by one numeric column per dataset. The HELM file also has HELM's own
`Mean win rate` column, which is an aggregate rather than a dataset, so the loader drops it. MMLU's `MMLU All
Subjects - EM` column is kept as a 58th dataset, as in the paper.

The models (not the datasets) are split 80/20 with `train_test_split(random_state=42)`:

| | HELM | MMLU | BigBench-Lite |
|---|---|---|---|
| train / test models | 23 / 6 | 63 / 16 | 36 / 9 |

stalk uses all models, prowl uses the training models, and pounce trains on the training models and evaluates on
the test models.

## Quick start

```bash
# Which subset of BigBench-Lite covers the benchmark? (Algorithm 1 with Minkowski p=3 similarity)
python -m simba.prowl --benchmark bigbenchlite --method l3 --verbose
# -> prowl bigbenchlite l3 bw=1 it=0: SCAUC=0.950 |S*|=22

# How well does that subset predict held-out models' other scores?
python -m simba.pounce --benchmark bigbenchlite --method l3 --regressor linear --verbose
# -> pounce bigbenchlite l3 linear: AUC-MSE=0.0015
```

Results are written as JSON under `results/`. See [Running each phase](#running-each-phase) for what the JSON files
contain.

## Reproducing the paper

A single command runs every experiment and builds all tables and figures:

```bash
python -m simba.run_all --output-dir results --jobs 8
```

For HELM, MMLU and BigBench-Lite this runs:

* **stalk** on dataset pairs and model pairs (Tables 1–2);
* **prowl** with 9 similarity measures, the 2 greedy baselines and 1000 random orderings (Tables 3 and 6,
  Figure 2);
* **pounce** with the Minkowski (p = 3) ordering and 4 regressors, once without noise and with 100 noise draws at
  each of variance 0.05 and 0.1 (Tables 4–5, Figure 3), plus K-fold cross-validation (§7.2);
* the **report**: `results/report/tables.md` with every table, plus `results/report/figures/coverage_curves.pdf`
  (Figure 2) and `results/report/figures/pounce_mse_curves.pdf` (Figure 3).

Add `--beam-widths 1 5 10 20` to include the beam-search ablation (§3.2). With that option the full run (5,541
result files) takes about 40 minutes on 12 CPU cores. Nearly all of that time goes to the two MLP regressors. For a
quick approximate replication, use `--random-iterations 100 --noise-iterations 10`. Configurations that already
have a result file are skipped, so an interrupted run resumes where it stopped (`--overwrite` forces a recompute).

To rebuild the tables and figures from existing results without recomputing anything:

```bash
python -m simba.report --results-dir results
```

<details>
<summary>All <code>run_all</code> options</summary>

| Option | Default | Effect |
|---|---|---|
| `--benchmarks` | `helm mmlu bigbenchlite` | benchmarks to run |
| `--phases` | `stalk prowl pounce report` | phases to run |
| `--jobs` | 1 | worker processes |
| `--beam-widths` | `1` | prowl beam widths (paper ablation: `1 5 10 20`) |
| `--random-iterations` | 1000 | RANDOM-baseline draws |
| `--pounce-method` | `l3` | similarity measure whose ordering pounce uses |
| `--noise-vars` | `0.05 0.1` | noise variances for pounce |
| `--noise-iterations` | 100 | noise draws per variance |
| `--no-kfold` | off | skip the K-fold runs |
| `--overwrite` | off | recompute existing results |

</details>

## Running each phase

### stalk: dataset and model comparison

```bash
python -m simba.stalk --benchmark helm --what both
```

For every pair of datasets, six regressors are fitted: {linear, exponential `a·e^{bx}`, power-law `a·x^b`} ×
{predict j from i, predict i from j}. The pair is labelled with the type of the best fit, or `none` if the best R²
is below `--none-threshold` (default 0.5). `--what models` does the same for pairs of models.
Output: `results/stalk/<benchmark>_<what>_results.json`, with one record per pair (`r2`, `relationship_type`,
`direction`).

### prowl: representative subset discovery

```bash
python -m simba.prowl --benchmark mmlu --method wasserstein
python -m simba.prowl --benchmark mmlu --method random --iteration 7
```

`--method` is one of the nine similarity measures `pearson`, `spearman`, `kendall-tau`, `cosine`, `l1` (Manhattan),
`euclidean`, `l3` (Minkowski, p = 3), `wasserstein` and `jensen-shannon`, or one of the baselines `random`,
`greedy-max` and `greedy-min`.

* **Ordering (Algorithm 1).** Starting from the empty set, repeatedly add the dataset with the largest *coverage
  gain*. The *proxy coverage* of a set `S` is `δ(S) = (1/d) Σ_i λ_i`, where `λ_i = 1` if dataset `i ∈ S` and
  `λ_i = max_{j∈S} sim(i, j)` otherwise (Eq. 3–5). `--beam-width k` keeps the `k` best partial sets at each step;
  the paper uses the greedy `k = 1`.
* **Coverage.** For each prefix `S` of the ordering, `η(S)` is the Pearson correlation between each training model's
  mean win rate on the full benchmark and on `S` alone (Eq. 6–7).
* **Output** (`results/prowl/<benchmark>/beam_search_beamwidth=<k>_<method>_<iteration>_results.json`): the ordering
  (`dataset_names_in_order`), the coverage curve (`incremental_coverage`), its normalized area
  (`subset_coverage_auc`, **SCAUC** ↑) and the smallest prefix with `η ≥ 0.95` (`size_of_S_star_0.95_coverage`,
  **|S\*|** ↓). Random orderings are seeded with `seed + iteration`, so a given draw is the same on every machine.

### pounce: performance prediction

```bash
python -m simba.pounce --benchmark helm --method l3 --regressor linear
python -m simba.pounce --benchmark helm --method l3 --regressor knn --noise-var 0.05 --noise-iteration 3
python -m simba.pounce --benchmark helm --method l3 --regressor linear --kfold 5
```

pounce reads the prowl ordering for `--method` and recomputes it if the prowl result is missing. For each prefix
`S` of size 1 … d−1, it fits `--regressor` on the training models (inputs: scores on `S`; targets: scores on every
other dataset). It then predicts the test models, clips the predictions to [0, 1], and records the MSE. The
normalized area under this curve is **AUC-MSE** (`mse_auc`, ↓).

* **Regressors.** `linear` is ridge regression (α = 1); `knn` is K-nearest neighbours (k = 5); `mlp` has one hidden
  layer of 12 units; `mlp2` has two hidden layers of 12 units.
* `--noise-var v` adds Gaussian noise with variance `v` to the *training* matrix (§7.1); the draw is seeded with
  `seed + noise-iteration`.
* `--kfold K` runs K-fold cross-validation over the training models instead and reports the mean and standard
  deviation of AUC-MSE across folds (§7.2; the paper uses 5 folds for HELM and 10 for MMLU and BigBench-Lite).

## Using SimBA on your own benchmark

Any CSV with a `Model` column followed by one numeric column per dataset works. Normalize the scores to [0, 1]
first (paper Eq. 1). Models with missing values are dropped. Pass the CSV path in place of a benchmark name:

```bash
python -m simba.stalk  --benchmark path/to/my_benchmark.csv
python -m simba.prowl  --benchmark path/to/my_benchmark.csv --method l3
python -m simba.pounce --benchmark path/to/my_benchmark.csv --method l3 --regressor linear
```

Or call SimBA from Python:

```python
from simba.data import load_benchmark, split_models
from simba.stalk import analyze_relationships, relationship_counts
from simba.prowl import run_prowl
from simba.pounce import run_pounce

data = load_benchmark("path/to/my_benchmark.csv")      # or "helm", "mmlu", "bigbenchlite"
print(relationship_counts(analyze_relationships(data)))  # stalk: relationship types between datasets

train, test = split_models(data)                          # 80/20 split over models
prowl = run_prowl(train, method="l3")                     # prowl: Algorithm 1 + coverage curve
print(prowl["size_of_S_star_0.95_coverage"], prowl["dataset_names_in_order"][:5])

pounce = run_pounce(train, test, prowl["dataset_names_in_order"], regressor="linear")
print(pounce["mse_auc"])                                  # pounce: AUC-MSE on held-out models
```

## Expected results

Running `python -m simba.run_all` reproduces the paper's tables. The values below are from the paper (SCAUC ↑,
|S\*| ↓, AUC-MSE ↓); the notes after the tables list where this code's output differs.

**Tables 1–2: relationship types** (dataset pairs / model pairs)

| | HELM | MMLU | BigBench-Lite |
|---|---|---|---|
| Linear | 6 / 20 | 67 / 290 | 754 / 75 |
| Exponential | 25 / 72 | 649 / 1258 | 139 / 41 |
| Power-law | 44 / 294 | 810 / 1302 | 143 / 549 |
| None | 45 / 20 | 127 / 231 | 1665 / 325 |

**Table 3: representative subset discovery** (greedy, beam width 1)

| Method | HELM SCAUC / \|S\*\| | MMLU SCAUC / \|S\*\| | BigBench-Lite SCAUC / \|S\*\| |
|---|---|---|---|
| Random (n = 1000) | 0.980 / 2.5 | 0.994 / 2.3 | 0.928 / 25.2 |
| Greedy minimum | 0.967 / 4 | 0.980 / 8 | 0.607 / 51 |
| Greedy maximum | 0.957 / 4 | 0.988 / 4 | 0.933 / 33 |
| Pearson | 0.984 / 1 | 0.997 / 1 | 0.886 / 42 |
| Spearman | 0.975 / 1 | 0.992 / 1 | 0.884 / 41 |
| Kendall-tau | 0.983 / 1 | 0.994 / 1 | 0.899 / 40 |
| Cosine | 0.981 / 3 | 0.992 / 1 | 0.896 / 48 |
| Manhattan (L1) | 0.985 / 3 | 0.996 / 1 | 0.945 / 32 |
| Euclidean | 0.984 / 1 | 0.996 / 1 | 0.943 / 27 |
| Minkowski (p = 3) | 0.983 / 1 | 0.996 / 1 | 0.950 / 22 |
| Wasserstein | 0.983 / 3 | 0.997 / 1 | 0.943 / 21 |
| Jensen-Shannon | 0.980 / 3 | 0.991 / 1 | 0.903 / 36 |

**Tables 4–5: AUC-MSE with the Minkowski (p = 3) ordering** (no noise / noise variance 0.05 / variance 0.1)

| Regressor | HELM | MMLU | BigBench-Lite |
|---|---|---|---|
| Ridge | 0.005 / 0.010 / 0.013 | 0.002 / 0.004 / 0.007 | 0.002 / 0.004 / 0.006 |
| KNN | 0.004 / 0.017 / 0.027 | 0.002 / 0.012 / 0.021 | 0.002 / 0.013\* / 0.013 |
| MLP (1 layer) | 0.081 / 0.081 / 0.087 | 0.110 / 0.079 / 0.078 | 0.006 / 0.007 / 0.009 |
| MLP (2 layer) | 0.031 / 0.031 / 0.033 | 0.081 / 0.068 / 0.067 | 0.006 / 0.007 / 0.008 |

How this code's output compares with the tables above:

* **stalk:** dataset pairs (Table 1) match exactly. For HELM model pairs (Table 2), the paper's run included the
  `Mean win rate` aggregate column in each model's score vector. Pass `--keep-aggregates` to `simba.stalk` to
  reproduce 20 / 72 / 294 / 20 exactly. The default, which uses only the 16 real datasets, gives
  20 / 112 / 269 / 5. MMLU and BigBench-Lite match exactly.
* **prowl:** every |S\*| matches, and every SCAUC is within ±0.001. The small HELM differences come from leaving
  the aggregate column out of the reference win rates. The random-baseline means match to the printed precision.
  Table 6 (proportion of random runs beaten) agrees to within ±0.03 on HELM and exactly on MMLU and BigBench-Lite.
* **pounce:** every value is within ±0.001. \*For BigBench-Lite KNN at variance 0.05, the paper prints 0.013, but
  both this code and the original result files give 0.007; the paper's value is a transcription error.
* **K-fold (§7.2):** the across-fold standard deviation of AUC-MSE is below 0.01 for every regressor and benchmark
  except KNN on MMLU (0.010).

## Implementation notes

These are deliberate choices; each one reproduces the paper's results.

* **Mean win rate** (Eq. 6) divides by `m` rather than `m − 1`. Coverage is a Pearson correlation, so the constant
  factor has no effect.
* **Wasserstein similarity** is `exp(−W1)`, without the normalization by the maximum pairwise W1 in Appendix
  Eq. 14. **Jensen-Shannon similarity** is `1 − JSD` (natural log) rather than `1 − √JSD` (Eq. 15). Both are
  monotone transforms of the appendix formulas.
* **Algorithm 1 tie-breaking.** The first dataset is the one with the largest total absolute similarity to all
  others, and later ties go to the higher column index. Sums are accumulated sequentially so that floating-point
  ties resolve exactly as in the paper's runs.
* **MLPs** use Adam with learning rate 1e-4 (adaptive), at most 1000 epochs, an L2 penalty of α = 1.0 and
  `random_state = 42`.
* **Noise.** `--noise-var` is a *variance*: the standard deviations are √0.05 ≈ 0.22 and √0.1 ≈ 0.32. Table 5 of
  the paper labels these levels as σ.
* **K-fold** uses the same four regressors as Tables 4–5. The paper's original §7.2 analysis used plain linear
  regression and a (16, 8) MLP, so absolute k-fold numbers differ slightly; the paper reports only that the
  standard deviation stays below 0.01.

## Repository structure

```
assets/                overview figure used in this README
data/                  normalized performance matrices (HELM, MMLU, BigBench-Lite)
simba/
├── data.py            loading, model split, win rates
├── similarity.py      the nine dataset similarity measures (Appendix A)
├── coverage.py        proxy coverage and Algorithm 1 (greedy / beam search), baseline orderings
├── stalk.py           phase 1: dataset & model comparison
├── prowl.py           phase 2: representative subset discovery and coverage metrics
├── pounce.py          phase 3: performance prediction (noise and k-fold variants)
├── report.py          paper tables and figures from a results directory
└── run_all.py         one-command reproduction
```

Each function's docstring names the paper equation or table it implements.

## Citation

If you use SimBA, please cite:

```bibtex
@inproceedings{subramani-etal-2025-simba,
    title = "{S}im{BA}: Simplifying Benchmark Analysis Using Performance Matrices Alone",
    author = "Subramani, Nishant  and
      Gomez, Alfredo  and
      Diab, Mona T.",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.711/",
    doi = "10.18653/v1/2025.findings-emnlp.711",
    pages = "13220--13233",
    ISBN = "979-8-89176-335-7"
}
```

If you use the bundled data, please also cite HELM, MMLU and BIG-bench.

## License

The code is released under the [MIT License](LICENSE). The benchmark scores in `data/` are derived from the
public HELM, MMLU and BIG-bench results; their original licenses apply.

For questions, please open a GitHub issue or contact the authors (emails are listed in the paper).
