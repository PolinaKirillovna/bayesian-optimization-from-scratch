# Defense notes (plain-language walkthrough)

## Key formulas

- **EI** (maximization): z = (mu - f_best - xi) / sigma;
  EI = sigma * (z * Phi(z) + phi(z)); 0 when sigma = 0.
- **PI**: Phi(z) — probability the point improves by at least xi.
- **UCB**: mu + kappa_t * sigma; scheduled kappa_t = kappa0 * sqrt(ln(t+1)).
- **t-interval**: mean ± t_{1-a/2, n-1} * s / sqrt(n).
- **Wilcoxon signed-rank**: paired, non-parametric; use because n=10 seeds is far from
  normality territory.

## Module walkthrough

- `space/`: parameters know their own encode/decode; SearchSpace composes them and
  resolves conditions (subsample only for gbdt). Inactive dims = 0.5 so the surrogate
  input has fixed width.
- `surrogates/`: GP = Const*Matern(2.5)+White, normalize_y; RF std = disagreement
  between trees (SMAC-style heuristic).
- `optimizers/bayesian.py`: Sobol init → fit surrogate → maximize acquisition
  (2000 random + local Gaussian refinement) → evaluate → repeat.
- `objective/`: 3-fold stratified CV ROC-AUC on the 60k tuning subsample, cached by
  config hash, failures → 0.5 penalty.

## Likely questions

- *Why encode to a hypercube?* GP kernels and RF splits need a fixed-size numeric
  vector; log-scaling makes the response surface roughly stationary.
- *Why is RF uncertainty "wrong" but useful?* It is not a posterior, just tree
  disagreement — but it is cheap, works with conditional dims, and SMAC built a career
  on it.
- *Why Wilcoxon and not a t-test?* 10 paired seeds (5 for the BO-RF arm), no
  normality assumption.
- *Why does TPE get the conditional space natively?* define-by-run: subsample is only
  suggested inside the gbdt branch, so TPE's density models condition on the branch.

## Headline numbers to remember

- Budget: 80 evaluations × 10 seeds × 4 methods + 80 × 5 seeds for the optional BO-RF
  arm = 3,600 CV evaluations (~11,930 s pure LightGBM time, ~4 h wall).
- Best CV AUC: BO-GP 0.7004 ± 0.0005 > TPE 0.6999 > BO-RF 0.6995 >
  RandomSampler ≈ random search 0.6993.
- Wilcoxon BO-GP vs random: +0.00112, p = 0.0059 — BO-GP won on 9 of 10 seeds,
  significant at α = 0.05.
- Holdout (100k): all tuned ≈ 0.705–0.707 > defaults 0.7016 > naive 0.5.
- Importance (all three estimators agree): learning_rate ≫ num_leaves/max_depth/
  n_estimators ≫ regularization.

## More likely defense questions

**Q: Why does the GP need the unit-hypercube encoding?** The Matérn kernel compares
points by Euclidean distance; raw scales (num_leaves 8–256 vs learning_rate 0.001–0.3)
would let one coordinate dominate the metric. Log-scaling first makes multiplicative
parameters behave additively; min-max then equalizes coordinate weights. One-hot puts
categories at equal pairwise distances, and fixing inactive conditional dims at 0.5
prevents phantom distance between configs that differ only in inert values.

**Q: Derive EI in one breath.** EI(x) = E[max(0, f(x) − f* − ξ)] under
f(x) ~ N(μ, σ²). Substitute t = (f − μ)/σ, integrate the positive part against the
Gaussian density: EI = (μ − f* − ξ)Φ(z) + σφ(z) with z = (μ − f* − ξ)/σ — the first
term is exploitation (how much better on average), the second exploration (how much
σ can surprise us).

**Q: Why was p = 0.0625 the floor at the original n = 5 (still true for the BO-RF
arm)?** Wilcoxon's two-sided p is 2 · P(all ranks one-sided) = 2/2⁵ = 0.0625 when all
five differences share a sign — the test statistic has only 2⁵ equally likely sign
patterns under H₀. At n = 10 the floor drops to 2/2¹⁰ ≈ 0.002, which is why BO-GP's
nine-of-ten win can reach p = 0.0059.

**Q: Why does the holdout ranking differ from the CV ranking?** The five winners'
true qualities differ by less than evaluation noise; a single 100k draw reorders them.
The stable conclusions are "every tuned config beats defaults" and "model-based
methods ≥ random", not the micro-ordering.

**Q: Why are subsample/subsample_freq conditional?** With boosting_type=goss LightGBM
raises an error if bagging is enabled — GOSS already subsamples by gradient magnitude.
The condition is encoded in the space (sample/encode/decode/validate) and mirrored in
the Optuna adapter's suggest logic.
