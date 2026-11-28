"""Bayesian optimization: the lecture loop implemented from scratch.

Loop: (1) evaluate an initial space-filling design (Sobol); (2) fit the
surrogate on all encoded observations; (3) maximize the acquisition function
over the hypercube; (4) evaluate the winner; (5) repeat from (2).

Acquisition maximization (documented procedure): score ``n_candidates``
uniform random points, take the ``n_top`` best, add ``n_local`` Gaussian
perturbations (sigma = ``local_sigma``) around each, re-score everything and
return the argmax. Random + local refinement is simple, derivative-free and
works for mixed/one-hot encodings where gradient ascent is not meaningful.
"""

from __future__ import annotations

import numpy as np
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
        """Random candidates + local Gaussian refinement of the top scorers."""
        candidates = self.rng.uniform(size=(self.n_candidates, self.space.n_dims))
        mu, sigma = self.surrogate.predict(candidates)
        scores = self.acquisition.score(mu, sigma, f_best, step)
        top_indices = np.argsort(scores)[-self.n_top :]
        local = candidates[top_indices].repeat(self.n_local, axis=0)
        local = local + self.rng.normal(scale=self.local_sigma, size=local.shape)
        local = np.clip(local, 0.0, 1.0)
        pool = np.vstack([candidates[top_indices], local])
        mu_pool, sigma_pool = self.surrogate.predict(pool)
        pool_scores = self.acquisition.score(mu_pool, sigma_pool, f_best, step)
        return np.asarray(pool[int(np.argmax(pool_scores))], dtype=np.float64)
