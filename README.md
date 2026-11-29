# Bayesian Optimization from Scratch

[![CI](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/PolinaKirillovna/bayesian-optimization-from-scratch/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hyperparameter optimization of a LightGBM flight-delay classifier (OpenML 1169,
539k flights) with **Bayesian optimization implemented from the formulas up**: Gaussian
process and random-forest surrogates, EI/PI/UCB acquisition functions, Sobol initial
design, a mixed conditional search space encoded to the unit hypercube — compared
against random search and Optuna (TPE / RandomSampler) under an identical budget
(80 evaluations × 10 seeds each; the optional RF-surrogate arm keeps 5 seeds).

Подробный отчёт на русском: [docs/REPORT_RU.md](docs/REPORT_RU.md)

![Best-so-far curves](reports/figures/best_so_far.png)

## Results

Objective: 3-fold stratified CV ROC-AUC on a fixed 60,000-row tuning subsample.
Tables are generated from `results/` by `scripts/render_results.py`.

| Method | Seeds | Best CV ROC-AUC (mean ± 95% CI) | Best over seeds |
|---|---|---|---|
| BO from scratch (GP surrogate, EI) | 10 | 0.7004 ± 0.0005 | 0.7012 |
| Optuna TPE | 10 | 0.6999 ± 0.0009 | 0.7016 |
| BO from scratch (RF surrogate, EI) | 5 | 0.6995 ± 0.0011 | 0.7007 |
| Optuna RandomSampler | 10 | 0.6993 ± 0.0008 | 0.7004 |
| Random search (ours) | 10 | 0.6993 ± 0.0004 | 0.7002 |

Paired Wilcoxon on final best values:

| Pair | n (paired seeds) | Mean diff (final best) | p-value (two-sided) |
|---|---|---|---|
| BO-GP vs random search | 10 | +0.00112 | 0.0059 |
| BO-RF vs random search | 5 | +0.00051 | 0.3125 |
| TPE vs RandomSampler | 10 | +0.00061 | 0.1309 |
| BO-GP vs TPE | 10 | +0.00050 | 0.6250 |

BO-GP beat random search on nine of ten seeds; p = 0.0059 is significant at α = 0.05.
The remaining pairs stay within noise: TPE's edge over its own RandomSampler
(7 of 10 seeds) does not reach significance, and BO-GP vs TPE is a draw.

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
make run-all     # full grid: 4 methods x 10 seeds + BO-RF x 5, 80 evals each (~4 h CPU)
make smoke       # tiny end-to-end check (~2 min)
make lint test   # quality gate
```

## Business takeaway

The model ranks flights by delay risk; ROC-AUC is the probability that a
genuinely-delayed flight is ranked above an on-time one. Tuning lifts holdout ROC-AUC
from 0.7016 (LightGBM defaults) to 0.7067 on a disjoint 100,000-flight holdout — a
stable, measured ranking improvement that an operations team consumes directly when
prioritising crew buffers, gate reassignments and rebooking. The experiment also shows
*how* to buy that lift cheaply: the from-scratch GP-EI optimizer significantly beats
random search (p = 0.006 over 10 paired seeds) and matches Optuna's TPE within noise,
and every number above comes from the committed result files — no extrapolated volumes
or money figures.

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
