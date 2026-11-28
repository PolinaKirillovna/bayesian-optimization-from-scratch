# Autonomous decisions log

Decisions taken without user input (user away), with alternatives and reasons.

## 2026-11-28 — Environment pins
- **Decision**: Python 3.11 env `bo-lab`; `numpy==1.26.4`, `pandas==2.2.3`,
  `pyarrow==16.1.0` (newer pyarrow requires numpy>=2, which conflicts with the pinned
  scientific stack shared across the three labs); no torch (not needed here).
- **Why**: same constraints discovered in Lab 3; keeping all labs on one numpy line
  avoids ABI surprises on the Intel mac.

## 2026-11-28 — umap-learn skipped
- **Decision**: 2D projections use PCA and t-SNE (both in scikit-learn); umap-learn
  was not installed.
- **Alternatives**: umap-learn (extra numba/llvmlite dependency chain).
- **Why**: the assignment says "PCA and/or t-SNE/UMAP"; two projections already satisfy
  it and numba pins frequently clash with the pinned numpy line.

## 2026-11-28 — n_estimators as a search parameter, no early stopping inside CV
- **Decision**: `n_estimators` in [50, 400] (log) is part of the space; no early
  stopping inside the CV objective.
- **Alternatives**: early-stopped boosting rounds with a validation slice per fold.
- **Why**: keeps the objective a pure deterministic function of the configuration —
  cleaner for the BO comparison (identical budget semantics for all methods) and avoids
  donating an extra validation split inside each fold. The cost cap is enforced by the
  range's upper bound.

## 2026-11-28 — Tuning subsample 60,000 rows, holdout 100,000 rows
- **Decision**: stratified 60k tuning subsample (3-fold CV on it), disjoint stratified
  100k holdout for the final check; indices persisted to data/splits/.
- **Why**: full 539k-row CV per evaluation is minutes on CPU ×(5 methods × 5 seeds × 80
  evals = 2000 evaluations) — infeasible. 60k keeps one evaluation at seconds-level
  while preserving the high-cardinality airport structure; the 100k holdout gives a
  tight final estimate.

## 2026-11-28 — Acquisition maximization procedure
- **Decision**: 2000 uniform random candidates, re-score top 20 plus 10 Gaussian
  perturbations each (sigma 0.05, clipped to [0,1]); argmax wins.
- **Alternatives**: L-BFGS multi-start on the acquisition (undefined gradients across
  one-hot/categorical dims), CMA-ES (heavier dependency).
- **Why**: derivative-free, trivially correct for mixed encodings, and cheap relative
  to one LightGBM CV evaluation.

## 2026-11-28 — GOSS condition
- **Decision**: `subsample`/`subsample_freq` are conditional on `boosting_type == gbdt`;
  with `goss` LightGBM forbids bagging, so the parameters are inactive and encoded at
  the neutral coordinate 0.5.
- **Why**: assignment requires conditional parameters; this is the natural real
  dependency in LightGBM's own parameter rules.

## 2026-11-28 — Optuna figures via matplotlib backend
- **Decision**: `optuna.visualization.matplotlib` for static PNGs.
- **Alternatives**: plotly + kaleido (kaleido ships a headless Chromium that is flaky
  on macOS x86).
- **Why**: assignment needs static images; the matplotlib backend has no extra deps.

## 2026-11-28 — Review fixes: 10 seeds for the compared methods, bo_rf stays at 5
- **Decision**: extend bo_gp, random_search, optuna_tpe, optuna_random to seeds 0–9
  (10 runs × 80 evaluations each); keep bo_rf at seeds 0–4.
- **Why**: the statistical claims (Wilcoxon, CIs) are made for BO-GP vs random and
  TPE vs random; at n=5 the two-sided Wilcoxon p-value cannot go below 0.0625. With
  n=10 the floor is ≈0.002, so a consistent advantage can reach conventional
  significance. bo_rf is a secondary arm (the review marked it optional); its extra
  ~2 hours of CPU buy no claim we make.

## 2026-11-28 — Projection methodology reworked
- **Decision**: PCA/t-SNE inputs now exclude the one-hot boosting_type dimensions and
  are standardized; boosting_type is shown as marker shape; PCA axes annotated with top
  component loadings. Projections and permutation/MI importances now also cover both
  Optuna samplers (step-8 parity).
- **Why**: a binary one-hot axis dominates Euclidean distances and made the previous
  figures reflect the categorical split rather than the continuous landscape; axis
  loadings make the figure self-explanatory instead of requiring trust in the text.

## 2026-11-28 — Unsupported business volume claim removed
- **Decision**: the README claim "correctly re-orders tens of thousands of flight pairs
  per year" was removed; the business takeaway now only cites measured numbers
  (holdout 0.7016 → 0.7067).
- **Why**: the pair-reordering volume was an extrapolation never computed in this repo.
