"""Bayesian optimization: the lecture loop implemented from scratch.

Loop: (1) evaluate an initial space-filling design (Sobol); (2) fit the
surrogate on all encoded observations; (3) maximize the acquisition function
over the hypercube; (4) evaluate the winner; (5) repeat from (2).

Acquisition maximization (documented procedure): score ``n_candidates`` uniform
random points and take the ``n_top`` best. For a *smooth* acquisition (EI/PI/UCB)
the ``n_restarts`` best of those seed an **L-BFGS-B** multistart over the
continuous hypercube (bounds [0, 1] per coordinate), polishing to a local
optimum of the acquisition surface; the overall argmax is returned and decoded
(which rounds categorical/integer coordinates). For a non-smooth acquisition
(Thompson sampling) L-BFGS-B is skipped and the original random + local Gaussian
refinement is used instead.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from bo_scratch.acquisition.functions import AcquisitionFunction
from bo_scratch.arrays import FloatArray
from bo_scratch.optimizers.base import Optimizer
from bo_scratch.space.search_space import Config, SearchSpace
from bo_scratch.surrogates.models import Surrogate

DEFAULT_N_CANDIDATES = 2000
DEFAULT_N_TOP = 20
DEFAULT_N_LOCAL = 10
DEFAULT_LOCAL_SIGMA = 0.05
DEFAULT_N_RESTARTS = 3
LBFGS_MAX_ITER = 25


class BayesianOptimizer(Optimizer):
    """Surrogate + acquisition BO with a Sobol initial design."""

    def __init__(
        self,
        space: SearchSpace,
        seed: int,
        surrogate: Surrogate,
        acquisition: AcquisitionFunction,
        n_initial: int = 10,
        n_candidates: int = DEFAULT_N_CANDIDATES,
        n_top: int = DEFAULT_N_TOP,
        n_local: int = DEFAULT_N_LOCAL,
        local_sigma: float = DEFAULT_LOCAL_SIGMA,
        n_restarts: int = DEFAULT_N_RESTARTS,
        name: str = "bayesian",
    ) -> None:
        """Inject the surrogate and acquisition strategies (strategy pattern)."""
        super().__init__(space, seed, name=name)
        self.surrogate = surrogate
        self.acquisition = acquisition
        self.n_initial = n_initial
        self.n_candidates = n_candidates
        self.n_top = n_top
        self.n_local = n_local
        self.local_sigma = local_sigma
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)
        self.sobol = qmc.Sobol(d=space.n_dims, scramble=True, seed=seed)
        self.initial_points: list[FloatArray] = [
            np.asarray(point, dtype=np.float64) for point in self.sobol.random(n_initial)
        ]

    def ask(self) -> Config:
        """Initial design first; afterwards fit surrogate and maximize acquisition."""
        step = len(self.history.records)
        if step < self.n_initial:
            return self.space.decode(self.initial_points[step])
        X = np.stack([self.space.encode(record.config) for record in self.history.records])
        y = np.asarray(self.history.values, dtype=np.float64)
        self.surrogate.fit(X, y)
        best_point = self.maximize_acquisition(f_best=float(y.max()), step=step + 1)
        return self.space.decode(best_point)

    def maximize_acquisition(self, f_best: float, step: int) -> FloatArray:
        """Maximize acquisition: random candidates, then L-BFGS-B or local refine."""
        candidates = self.rng.uniform(size=(self.n_candidates, self.space.n_dims))
        mu, sigma = self.surrogate.predict(candidates)
        scores = self.acquisition.score(mu, sigma, f_best, step)
        top_indices = np.argsort(scores)[-self.n_top :]
        if self.acquisition.differentiable:
            return self.polish_lbfgs(candidates[top_indices], scores[top_indices], f_best, step)
        return self.refine_local(candidates[top_indices], f_best, step)

    def acquisition_at(self, point: FloatArray, f_best: float, step: int) -> float:
        """Scalar acquisition value at a single hypercube point."""
        mu, sigma = self.surrogate.predict(point.reshape(1, -1))
        return float(self.acquisition.score(mu, sigma, f_best, step)[0])

    def polish_lbfgs(
        self, seeds: FloatArray, seed_scores: FloatArray, f_best: float, step: int
    ) -> FloatArray:
        """L-BFGS-B multistart from the best random candidates (maximise acquisition)."""
        best_point = seeds[int(np.argmax(seed_scores))]
        best_value = float(np.max(seed_scores))
        bounds = [(0.0, 1.0)] * self.space.n_dims
        for start in seeds[-self.n_restarts :]:
            result = minimize(
                lambda point: -self.acquisition_at(point, f_best, step),
                start,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": LBFGS_MAX_ITER},
            )
            if -float(result.fun) > best_value:
                best_value = -float(result.fun)
                best_point = np.clip(result.x, 0.0, 1.0)
        return np.asarray(best_point, dtype=np.float64)

    def refine_local(self, seeds: FloatArray, f_best: float, step: int) -> FloatArray:
        """Random + local Gaussian refinement for non-smooth acquisitions (Thompson)."""
        local = seeds.repeat(self.n_local, axis=0)
        local = np.clip(local + self.rng.normal(scale=self.local_sigma, size=local.shape), 0.0, 1.0)
        pool = np.vstack([seeds, local])
        mu_pool, sigma_pool = self.surrogate.predict(pool)
        pool_scores = self.acquisition.score(mu_pool, sigma_pool, f_best, step)
        return np.asarray(pool[int(np.argmax(pool_scores))], dtype=np.float64)
