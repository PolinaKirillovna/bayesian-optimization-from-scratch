# Bayesian Optimization from Scratch

[![CI](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hyperparameter optimization of a LightGBM flight-delay classifier (OpenML 1169,
539k flights) with **Bayesian optimization implemented from the formulas up**: Gaussian
process and random-forest surrogates, EI/PI/UCB acquisition functions, Sobol initial
design, a mixed conditional search space encoded to the unit hypercube — compared
against random search and Optuna (TPE / RandomSampler) under an identical budget.

Подробный отчёт на русском: [docs/REPORT_RU.md](docs/REPORT_RU.md)

## Results

TODO(after full run): headline table (best CV ROC-AUC mean ± 95% CI per method,
holdout ROC-AUC, Wilcoxon p-values) and the best-so-far figure.

## How to reproduce

```bash
conda env create -f environment.yml && conda activate bo-lab
make data        # download OpenML 1169, build tuning/holdout split
make run-all     # full grid: 5 methods x 5 seeds x 80 evaluations (~hours)
make smoke       # tiny end-to-end check (~2 min)
make lint test   # quality gate
```

## Business takeaway

TODO(after full run).
