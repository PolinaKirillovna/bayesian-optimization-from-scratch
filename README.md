# Bayesian Optimization from Scratch

[![CI](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hyperparameter optimization of a LightGBM flight-delay classifier (OpenML 1169,
539k flights) with **Bayesian optimization implemented from the formulas up**: Gaussian
process and random-forest surrogates, EI/PI/UCB acquisition functions, Sobol initial
design, a mixed conditional search space encoded to the unit hypercube — compared
against random search and Optuna (TPE / RandomSampler) under an identical budget
(80 evaluations × 5 seeds each).

Подробный отчёт на русском: [docs/REPORT_RU.md](docs/REPORT_RU.md)

![Best-so-far curves](reports/figures/best_so_far.png)

## Results

Objective: 3-fold stratified CV ROC-AUC on a fixed 60,000-row tuning subsample.
Tables are generated from `results/` by `scripts/render_results.py`.

| Method | Best CV ROC-AUC (mean ± 95% CI) | Best over seeds |
|---|---|---|
| BO from scratch (GP surrogate, EI) | 0.7007 ± 0.0005 | 0.7012 |
| Optuna TPE | 0.7004 ± 0.0017 | 0.7016 |
| Optuna RandomSampler | 0.7000 ± 0.0006 | 0.7004 |
| BO from scratch (RF surrogate, EI) | 0.6995 ± 0.0011 | 0.7007 |
| Random search (ours) | 0.6990 ± 0.0008 | 0.7002 |

Paired Wilcoxon on final best values (5 seeds):

| Pair | Mean diff (final best) | p-value (two-sided, n=5) |
|---|---|---|
| BO-GP vs random search | +0.00164 | 0.0625 |
| BO-RF vs random search | +0.00051 | 0.3125 |
| TPE vs RandomSampler | +0.00046 | 0.6250 |
| BO-GP vs TPE | +0.00021 | 1.0000 |

BO-GP beat random search on *all five seeds*; p = 0.0625 is the smallest value a
two-sided Wilcoxon can produce at n = 5, i.e. the strongest evidence this sample size
can express (significant at α = 0.1, more seeds would be needed for α = 0.05).

One-shot check of each method's best configuration on a disjoint 100,000-row holdout:

| Method | Holdout ROC-AUC |
|---|---|
| BO from scratch (RF surrogate, EI) | 0.7067 |
| Optuna RandomSampler | 0.7066 |
| Optuna TPE | 0.7063 |
| BO from scratch (GP surrogate, EI) | 0.7049 |
| Random search (ours) | 0.7049 |
| LightGBM defaults (baseline) | 0.7016 |
| Naive majority baseline | 0.5000 |

Every tuned configuration beats default LightGBM (+0.003…+0.005 ROC-AUC); the small
reshuffling of methods between CV and holdout rankings is selection noise over
configurations whose true quality differs by less than the evaluation noise.

## How to reproduce

```bash
conda env create -f environment.yml && conda activate bo-lab
make data        # download OpenML 1169, build tuning/holdout split
make run-all     # full grid: 5 methods x 5 seeds x 80 evaluations (~2 h CPU)
make smoke       # tiny end-to-end check (~2 min)
make lint test   # quality gate
```

## Business takeaway

An airline operations team triages hundreds of potentially delayed flights per day;
the model's ROC-AUC is the probability that a genuinely-delayed flight is ranked above
an on-time one. Tuning lifts ROC-AUC from 0.702 (LightGBM defaults) to 0.707 on a
100k-flight holdout — about 0.5 percentage points of ranking accuracy. On OpenML
1169's scale (539k flights, ~45% delayed), that improvement correctly re-orders tens of
thousands of flight pairs per year, which translates directly into better-targeted
crew buffers, gate reassignments and passenger rebooking. The experiment also shows
*how* to buy that lift cheaply: a from-scratch GP-EI optimizer matches Optuna's TPE
within noise and reaches random search's 80-evaluation result in roughly half the
evaluations — each evaluation being a 3-fold CV fit that costs real compute.

## Repository map

| Path | What lives here |
|---|---|
| `src/bo_scratch/space/` | parameter types, conditions, unit-hypercube encode/decode |
| `src/bo_scratch/surrogates/` | GP (Matérn-5/2) and RF surrogates with uncertainty |
| `src/bo_scratch/acquisition/` | EI / PI / UCB from closed forms (unit-tested) |
| `src/bo_scratch/optimizers/` | ask/tell ABC, from-scratch BO, random search, Optuna adapter |
| `src/bo_scratch/objective/` | cached 3-fold CV LightGBM objective |
| `src/bo_scratch/analysis/` | permutation & mutual-information importance |
| `reports/figures/` | best-so-far, projections, pairwise, importance, Optuna plots |
| `REPORT.md`, `docs/` | full lab report, Russian report, defense notes |
