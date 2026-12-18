"""SimBA: Simplifying Benchmark Analysis using performance matrices alone.

The package implements the three phases of the SimBA framework
(Subramani, Gomez & Diab, Findings of EMNLP 2025):

* :mod:`simba.stalk`  – dataset & model comparison (relationship types),
* :mod:`simba.prowl`  – representative dataset discovery (coverage),
* :mod:`simba.pounce` – performance prediction on held-out models.

Supporting modules:

* :mod:`simba.data`       – loading benchmarks, model splits, win rates,
* :mod:`simba.similarity` – the nine dataset similarity measures,
* :mod:`simba.coverage`   – proxy coverage and Algorithm 1 (greedy / beam search),
* :mod:`simba.report`     – turns saved results into the paper's tables and figures,
* :mod:`simba.run_all`    – one-command driver that reproduces every experiment.
"""

__version__ = "1.0.0"
