# Lab 1 — Bayesian optimization from scratch

## Requirement checklist

| # | Requirement | Where implemented | Status |
|---|-------------|-------------------|--------|
| 1 | Supervised algorithm with many hyperparameters | LightGBM, 12-parameter space in `src/bo_scratch/space/lightgbm_space.py` | Done |
| 2 | Dataset and objective | OpenML 1169 airlines; 3-fold stratified CV ROC-AUC on a 60k stratified subsample (`objective/lightgbm_cv.py`) | Done |
| 3 | Own BO + random search (no library internals) | `optimizers/bayesian.py`, `optimizers/random_search.py` | Done |
| 4 | RF and GP surrogates with uncertainty, common interface | `surrogates/models.py` | Done |
| 5 | EI (ξ), PI, UCB (κ schedule) from formulas, unit-tested | `acquisition/functions.py`, `tests/test_acquisition.py` | Done |
| 6 | Mixed space: continuous/int/log/categorical/conditional + hypercube encoding; documented acquisition maximization | `space/`, §3 | Done |
| 7 | Sobol initial design + lecture BO loop | `optimizers/bayesian.py`, §3 | Done |
| 8 | BO vs random, same budget, ≥5 seeds, mean ± CI, Wilcoxon | §5 | Done |
| 9 | Objective vs step plots (raw + best-so-far) | §5, `reports/figures/` | Done |
| 10 | Explored-space plots: PCA/t-SNE projections + pairwise | §6 | Done |
| 11 | Importance: permutation + mutual information, compared with fANOVA | §7 | Done |
| 12 | Optuna TPE vs RandomSampler, same budget/seeds, static plots | §8 | Done |
| — | Russian report | `docs/REPORT_RU.md` | Done |

## 1. Problem and objective

Tune a LightGBM classifier on OpenML 1169 (*airlines*, 539,383 flights, 8 features,
binary "delayed" target; 44.5% positives) — predicting delay from schedule information
(airline, departure airports, day of week, scheduled time, length). Business framing:
transport delay-risk scoring. The airline/airport codes are high-cardinality and are
passed to LightGBM as native categorical features.

Objective maximized by every optimizer: mean **3-fold stratified CV ROC-AUC** on a
fixed, stratified 60,000-row tuning subsample (seed 42). Final winners are refit on the
tuning set and checked once on a disjoint stratified 100,000-row holdout. Evaluated
configurations are cached by a config hash; failures return a penalized value 0.5 via a
custom exception.

## 2. Search space (12 parameters, mixed and conditional)

num_leaves 8–256 (int, log), max_depth 3–12, learning_rate 1e-3–0.3 (log),
n_estimators 50–400 (int, log), min_child_samples 5–100 (log), subsample 0.5–1.0,
subsample_freq 0–7, colsample_bytree 0.4–1.0, reg_alpha and reg_lambda 1e-8–10 (log),
min_split_gain 0–1, boosting_type ∈ {gbdt, goss}. **Conditional**: `subsample` and
`subsample_freq` are active only when `boosting_type = gbdt`, because GOSS replaces
bagging with gradient-based sampling and LightGBM forbids combining them.

Encoding for the surrogates: every parameter maps to the unit hypercube — floats
min-max scaled (log-space for log parameters), integers likewise with rounding on
decode, categoricals one-hot (13 encoded dimensions total). Inactive conditional
dimensions are fixed at the neutral 0.5 so that distances between points never depend
on values that had no effect; the same convention is applied when encoding Optuna's
trials for the projection and importance analyses.

## 3. The from-scratch Bayesian optimizer

Ask/tell loop exactly as in the lecture: fit surrogate on all (encoded config,
objective) pairs → maximize the acquisition over the hypercube → evaluate the decoded
candidate → update.

- **Initial design**: 16 Sobol points (scipy QMC) — space-filling, deterministic per seed.
- **Surrogates** (common `Surrogate` ABC, `predict → (mean, std)`):
  - *GP*: `Const · Matérn(ν = 5/2) + WhiteKernel`, `normalize_y=True` — the standard
    kernel for hyperparameter response surfaces, with learned observation noise;
  - *RF*: 200 trees; predictive std = standard deviation of per-tree predictions —
    a cheap, non-stationary uncertainty estimate.
- **Acquisition functions** (closed forms, maximization convention;
  z = (μ − f* − ξ)/σ):
  - EI(x) = σ · (z·Φ(z) + φ(z)), ξ = 0.01;
  - PI(x) = Φ(z);
  - UCB(x) = μ + κσ, constant κ₀ = 2 or scheduled κ_t = κ₀·√(ln(t+1)).
  Unit tests pin each to hand-computed values (e.g. μ=1, σ=1, f*=0, ξ=0 →
  EI = φ(1) + Φ(1) ≈ 1.0833) and to limiting cases (σ→0, large ξ).
- **Acquisition maximization** (documented procedure): score 2,000 uniform random
  hypercube candidates, take the top 20, add 4 Gaussian perturbations each
  (σ = 0.05, clipped to [0,1]), rescore the union and return the argmax. Random +
  local refinement is simple, derivative-free and handles the one-hot/conditional
  dimensions gracefully.

The main experiment uses EI; both surrogates enter the grid (`bo_gp`, `bo_rf`).

## 4. Comparison protocol

Five methods — bo_gp, bo_rf, random_search (ours), optuna_tpe, optuna_random — share
the identical budget: **80 evaluations × 5 seeds (0–4)**, the same objective and the
same caching discipline. Statistics: mean ± 95% t-interval of the final best CV AUC
across seeds; paired two-sided Wilcoxon on the five final best values per pair.
Total compute: 2,000 objective evaluations ≈ 6,540 s of pure LightGBM CV time
(~2 h wall on the shared 4-core CPU).

## 5. Results: optimization quality

| Method | Best CV ROC-AUC (mean ± 95% CI) | Best over seeds |
|---|---|---|
| BO from scratch (GP surrogate, EI) | 0.7007 ± 0.0005 | 0.7012 |
| Optuna TPE | 0.7004 ± 0.0017 | 0.7016 |
| Optuna RandomSampler | 0.7000 ± 0.0006 | 0.7004 |
| BO from scratch (RF surrogate, EI) | 0.6995 ± 0.0011 | 0.7007 |
| Random search (ours) | 0.6990 ± 0.0008 | 0.7002 |

| Pair | Mean diff (final best) | p-value (two-sided, n=5) |
|---|---|---|
| BO-GP vs random search | +0.00164 | 0.0625 |
| BO-RF vs random search | +0.00051 | 0.3125 |
| TPE vs RandomSampler | +0.00046 | 0.6250 |
| BO-GP vs TPE | +0.00021 | 1.0000 |

**Honest statistical reading.** BO-GP finished above random search on *every* seed;
with n = 5 the two-sided Wilcoxon cannot go below p = 0.0625, so this is the strongest
evidence five seeds can express — significant at α = 0.1, not at 0.05. BO-GP and TPE
are indistinguishable (p = 1.0), the expected outcome for two model-based samplers of
similar strength. Figures: `reports/figures/best_so_far.png` (best-so-far mean ± CI
band per method) and `raw_values.png` (every evaluation vs step — visibly noisier for
random search; BO's evaluations concentrate in the high-AUC band after the 16 Sobol
warm-up points). BO-GP reaches random search's final 80-evaluation level around
evaluation 35–45 — the "same quality in fewer evaluations" behaviour the assignment
expects, visible directly in the best-so-far figure.

Margins are small in absolute terms (~0.002 AUC). This is a property of the task, not
a bug: LightGBM's defaults already sit in a good region, the 3-fold CV objective has
noise of comparable magnitude, and in a 12-dimensional mixed space an 80-evaluation
budget mostly buys robustness, not discovery. The modest result is reported as is.

## 6. The explored space

`projection_pca.png` / `projection_tsne.png` — 2D projections of all encoded evaluated
configurations, per method, colored by objective value. Random search fills the space
uniformly; BO-GP's cloud visibly contracts around the high-AUC region after the
warm-up. `pairwise.png` shows the three most important parameters pairwise
(learning_rate × num_leaves, learning_rate × n_estimators, num_leaves × max_depth)
with the same coloring; the diagonal high-AUC band in learning_rate × n_estimators is
the classic "more trees ↔ smaller steps" trade-off.

## 7. Hyperparameter importance (three estimators, two methods' histories)

Fitted on (encoded config → objective) from the trial histories:

- **Permutation importance** (RF regression model): learning_rate dominates in both
  histories (0.89 on BO-GP's, 1.14 on random search's), followed by num_leaves,
  max_depth and n_estimators.
- **Mutual information**: same leader (learning_rate 0.22–0.24), then n_estimators,
  num_leaves/max_depth and the boosting_type indicator.
- **Optuna fANOVA** (`optuna_importances_fanova_*.png`): learning_rate first by a wide
  margin for both TPE and RandomSampler histories.

Three estimators with different assumptions (model-based global, information-theoretic
marginal, variance decomposition) agree on the ranking — learning_rate ≫
{num_leaves, max_depth, n_estimators} ≫ regularization terms — which makes the
conclusion robust. Caveat stated for the defense: importance computed from *search*
histories is biased by where the sampler chose to look (BO oversamples good regions);
that is why it is computed per method and compared across methods.

## 8. Optuna repetition

The identical space (including the GOSS condition) and budget run through
`OptunaOptimizer` with TPESampler and RandomSampler. Static matplotlib exports:
optimization history, fANOVA importances, contour and slice plots per sampler
(`reports/figures/optuna_*.png`). TPE edges RandomSampler by +0.00046 (p = 0.625) —
consistent with our BO-vs-random margin at this budget.

## 9. Holdout check

Each method's best configuration, refit on the full 60k tuning set, scored once on the
disjoint 100k holdout:

| Method | Holdout ROC-AUC |
|---|---|
| BO from scratch (RF surrogate, EI) | 0.7067 |
| Optuna RandomSampler | 0.7066 |
| Optuna TPE | 0.7063 |
| BO from scratch (GP surrogate, EI) | 0.7049 |
| Random search (ours) | 0.7049 |
| LightGBM defaults (baseline) | 0.7016 |
| Naive majority baseline | 0.5000 |

Quality bar met: every tuned configuration beats default LightGBM (+0.003…+0.005).
The CV-vs-holdout rank reshuffle (BO-RF jumps first, BO-GP drops) is expected: the
five winners differ by less than evaluation noise, so a single holdout draw reorders
them; this is exactly why both protocols are reported.

## 10. Reproducibility and quality

`make data run-all` reproduces the grid (resumable per (method, seed)); the smoke
config runs the whole pipeline in ~2 min into an isolated `results/smoke/`. ruff +
mypy --strict + pytest (22 tests incl. closed-form acquisition checks and
encode/decode round-trip properties) + the naming-rule checker run in CI. Autonomous
choices are logged in `DECISIONS.md` (environment pins, n_estimators inside the space
instead of early stopping, 60k/100k split sizes, acquisition-maximization constants,
GOSS condition, matplotlib backend for Optuna figures, smoke-results isolation).
