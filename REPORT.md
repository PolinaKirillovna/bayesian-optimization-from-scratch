# Lab 1 — Bayesian optimization from scratch

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Supervised algorithm with many hyperparameters | LightGBM, 12-parameter space in `src/bo_scratch/space/lightgbm_space.py` | Done |
| 2 | Dataset and objective | OpenML 1169 airlines; 3-fold stratified CV ROC-AUC on a 60k stratified subsample (`objective/lightgbm_cv.py`) | Done |
| 3 | Own BO + random search (no library internals) | `optimizers/bayesian.py`, `optimizers/random_search.py` | Done |
| 4 | RF and GP surrogates with uncertainty, common interface | `surrogates/models.py` | Done |
| 5 | EI (ξ), PI, UCB (κ schedule) from formulas, unit-tested | `acquisition/functions.py`, `tests/test_acquisition.py` | Done |
| 6 | Mixed space: continuous/int/log/categorical/conditional + hypercube encoding; documented acquisition maximization | `space/`, `optimizers/bayesian.py` docstring | Done |
| 7 | Sobol initial design + lecture BO loop | `optimizers/bayesian.py` | Done |
| 8 | BO vs random, same budget, ≥5 seeds, mean ± CI, Wilcoxon | `cli.py analyze` | TODO: numbers after full run |
| 9 | Objective vs step plots (raw + best-so-far) | `visualization/plots.py` | TODO: figures after full run |
| 10 | Explored-space plots: PCA/t-SNE projections + pairwise | `visualization/plots.py` | TODO: figures after full run |
| 11 | Importance: permutation + mutual information, compared with fANOVA | `analysis/importance.py`, `cli.py optuna-figures` | TODO: numbers after full run |
| 12 | Optuna TPE vs RandomSampler, same budget/seeds, static plots | `optimizers/optuna_adapter.py`, `visualization/optuna_plots.py` | TODO: numbers after full run |
| — | Russian report | `docs/REPORT_RU.md` | TODO after results |

## 1. Problem and objective

Tune a LightGBM classifier on OpenML 1169 (*airlines*, 539,383 flights, 8 features,
binary "delayed" target) — predicting delay from schedule information. Business
framing: transport/logistics delay-risk scoring. Objective: mean 3-fold stratified CV
ROC-AUC on a fixed stratified 60,000-row tuning subsample (maximized); final winners
are re-fitted and checked once on a disjoint 100,000-row holdout.

*(Sections 2+ — methods, experiments, results — are completed with real numbers after
the full grid finishes; see README for the headline table.)*
