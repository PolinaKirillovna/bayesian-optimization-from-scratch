"""Surrogates: Gaussian process (Matérn 5/2) and random forest with tree variance.

Both implement the same interface: fit on encoded configurations in the unit
hypercube, predict a posterior mean and standard deviation per candidate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from bo_scratch.arrays import FloatArray

MATERN_NU = 2.5  # Matérn 5/2: twice differentiable, the standard BO kernel
RF_STD_FLOOR = 1e-6


class Surrogate(ABC):
    """Regression model with predictive uncertainty over the unit hypercube."""

    @abstractmethod
    def fit(self, X: FloatArray, y: FloatArray) -> None:
        """Fit on encoded configs X (n, d) and objective values y (n,)."""

    @abstractmethod
    def predict(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return (mean, std) arrays of shape (n,)."""


class GaussianProcessSurrogate(Surrogate):
    """GP with Constant * Matérn(5/2) + White kernel, y-normalisation on."""

    def __init__(self, seed: int = 0) -> None:
        """Build the sklearn GP with sensible BO defaults."""
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=MATERN_NU
        ) + WhiteKernel(noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1))
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=seed,
        )

    def fit(self, X: FloatArray, y: FloatArray) -> None:
        """Fit the GP; kernel hyperparameters are optimised by marginal likelihood."""
        self.model.fit(X, y)

    def predict(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Exact GP posterior mean and standard deviation."""
        mean, std = self.model.predict(X, return_std=True)
        return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


class RandomForestSurrogate(Surrogate):
    """Random forest; uncertainty = standard deviation across tree predictions.

    This is the SMAC-style surrogate: cheap, handles the one-hot/conditional
    encoding gracefully, but its uncertainty is a heuristic (disagreement
    between trees), not a calibrated posterior.
    """

    def __init__(self, n_estimators: int = 200, seed: int = 0) -> None:
        """Build the forest regressor."""
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )

    def fit(self, X: FloatArray, y: FloatArray) -> None:
        """Fit the forest on the observed points."""
        self.model.fit(X, y)

    def predict(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Mean and std over individual tree predictions, floored for stability."""
        per_tree = np.stack([tree.predict(X) for tree in self.model.estimators_])
        mean = per_tree.mean(axis=0)
        std = np.maximum(per_tree.std(axis=0), RF_STD_FLOOR)
        return mean, std
