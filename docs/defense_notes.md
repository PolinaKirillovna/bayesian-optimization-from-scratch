# Defense notes (plain-language walkthrough)

## Key formulas

- **EI** (maximization): z = (mu - f_best - xi) / sigma;
  EI = sigma * (z * Phi(z) + phi(z)); 0 when sigma = 0.
- **PI**: Phi(z) — probability the point improves by at least xi.
- **UCB**: mu + kappa_t * sigma; scheduled kappa_t = kappa0 * sqrt(ln(t+1)).
- **t-interval**: mean ± t_{1-a/2, n-1} * s / sqrt(n).
- **Wilcoxon signed-rank**: paired, non-parametric; use because n=5 seeds is far from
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
- *Why Wilcoxon and not a t-test?* 5 paired seeds, no normality assumption.
- *Why does TPE get the conditional space natively?* define-by-run: subsample is only
  suggested inside the gbdt branch, so TPE's density models condition on the branch.

TODO(after full run): add observed numbers and figure commentary.
