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
from bo_scratch.errors import SurrogateError

MATERN_NU = 2.5  # Matérn 5/2: twice differentiable, the standard BO kernel
RF_STD_FLOOR = 1e-6
LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
NOISE_BOUNDS = (1e-10, 1e-1)
CONSTANT_BOUNDS = (1e-3, 1e3)
GP_RESTARTS = 2


class Surrogate(ABC):
    """Regression model with predictive uncertainty over the unit hypercube."""

    @abstractmethod
    def fit(self, X: FloatArray, y: FloatArray) -> None:
        """Fit on encoded configs X (n, d) and objective values y (n,)."""

    @abstractmethod
    def predict(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return (mean, std) arrays of shape (n,)."""


class GaussianProcessSurrogate(Surrogate):
    """GP with Constant * Matérn(5/2, ARD) + White kernel, y standardised.

    ARD (automatic relevance determination) gives every encoded coordinate its
    own length scale, so the marginal likelihood can down-weight irrelevant or
    inactive dimensions (e.g. one-hot categorical coordinates, conditional
    parameters pinned to their neutral 0.5). The kernel is sized to the data at
    fit time. Targets are standardised (``normalize_y``) so a single length-scale
    prior is scale-appropriate regardless of the objective's units.
    """

    def __init__(self, seed: int = 0, ard: bool = True) -> None:
        """Store settings; the kernel is built on the first :meth:`fit`."""
        self.seed = seed
        self.ard = ard
        self.model: GaussianProcessRegressor | None = None

    def build_model(self, n_dims: int) -> GaussianProcessRegressor:
        """Construct the GP with an ARD (per-dimension) or isotropic length scale."""
        length_scale = np.ones(n_dims) if self.ard else 1.0
        kernel = ConstantKernel(1.0, CONSTANT_BOUNDS) * Matern(
            length_scale=length_scale, length_scale_bounds=LENGTH_SCALE_BOUNDS, nu=MATERN_NU
        ) + WhiteKernel(noise_level=1e-6, noise_level_bounds=NOISE_BOUNDS)
        return GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=GP_RESTARTS,
            random_state=self.seed,
        )

    def fit(self, X: FloatArray, y: FloatArray) -> None:
        """Fit the GP; kernel hyperparameters are optimised by marginal likelihood."""
        self.model = self.build_model(X.shape[1])
        self.model.fit(X, y)

    def predict(self, X: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Exact GP posterior mean and standard deviation."""
        if self.model is None:
            raise SurrogateError("GaussianProcessSurrogate.predict called before fit")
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
