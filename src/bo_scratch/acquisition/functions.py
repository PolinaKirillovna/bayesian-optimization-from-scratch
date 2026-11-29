"""Closed-form acquisition functions for maximization problems.

Notation (documented math symbols): mu — surrogate posterior mean, sigma —
posterior standard deviation, f_best — best observed objective value so far,
z — standardised improvement, Phi — standard normal CDF, phi — its PDF.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
from scipy import stats

from bo_scratch.arrays import FloatArray

SIGMA_FLOOR = 1e-12


class AcquisitionFunction(ABC):
    """Score candidate points from the surrogate posterior (higher = better)."""

    @abstractmethod
    def score(self, mu: FloatArray, sigma: FloatArray, f_best: float, step: int) -> FloatArray:
        """Return acquisition values for candidates.

        Args:
            mu: Posterior means, shape (n,).
            sigma: Posterior standard deviations, shape (n,).
            f_best: Best objective value observed so far.
            step: 1-based iteration number (used by scheduled acquisitions).
        """

    @property
    def differentiable(self) -> bool:
        """Whether the score is a smooth function of the point (for L-BFGS-B polish).

        True for the closed-form acquisitions (EI/PI/UCB); False for Thompson
        sampling, whose per-call random draw is not a deterministic surface.
        """
        return True


class ExpectedImprovement(AcquisitionFunction):
    """EI(x) = sigma * (z * Phi(z) + phi(z)), z = (mu - f_best - xi) / sigma.

    ``xi`` >= 0 trades exploitation for exploration by demanding improvement of
    at least xi before a point is considered attractive.
    """

    def __init__(self, xi: float = 0.01) -> None:
        """Store the exploration margin xi."""
        self.xi = xi

    def score(self, mu: FloatArray, sigma: FloatArray, f_best: float, step: int) -> FloatArray:
        """Vectorised closed-form EI; zero where sigma is (numerically) zero."""
        sigma_safe = np.maximum(sigma, SIGMA_FLOOR)
        z = (mu - f_best - self.xi) / sigma_safe
        ei = sigma_safe * (z * stats.norm.cdf(z) + stats.norm.pdf(z))
        return np.where(sigma > SIGMA_FLOOR, ei, 0.0)


class ProbabilityOfImprovement(AcquisitionFunction):
    """PI(x) = Phi((mu - f_best - xi) / sigma)."""

    def __init__(self, xi: float = 0.01) -> None:
        """Store the exploration margin xi."""
        self.xi = xi

    def score(self, mu: FloatArray, sigma: FloatArray, f_best: float, step: int) -> FloatArray:
        """Vectorised closed-form PI; zero where sigma is (numerically) zero."""
        sigma_safe = np.maximum(sigma, SIGMA_FLOOR)
        z = (mu - f_best - self.xi) / sigma_safe
        pi = stats.norm.cdf(z)
        return np.where(sigma > SIGMA_FLOOR, pi, 0.0)


class UpperConfidenceBound(AcquisitionFunction):
    """UCB(x) = mu + kappa_t * sigma.

    Two modes:
    - constant: kappa_t = kappa0;
    - scheduled: kappa_t = kappa0 * sqrt(ln(t + 1)), the standard slowly
      growing schedule that keeps exploring as the run progresses.
    """

    def __init__(self, kappa0: float = 2.0, scheduled: bool = False) -> None:
        """Store the base kappa and the schedule mode."""
        self.kappa0 = kappa0
        self.scheduled = scheduled

    def kappa(self, step: int) -> float:
        """Exploration weight at a given 1-based step."""
        if self.scheduled:
            return self.kappa0 * math.sqrt(math.log(step + 1))
        return self.kappa0

    def score(self, mu: FloatArray, sigma: FloatArray, f_best: float, step: int) -> FloatArray:
        """Mu + kappa_t * sigma (f_best is unused by UCB)."""
        return mu + self.kappa(step) * sigma


class ThompsonSampling(AcquisitionFunction):
    """Thompson sampling: score each candidate by one posterior draw.

    Treating the marginal posterior at each candidate as independent Gaussian,
    a single sample ``g ~ N(mu, sigma)`` is drawn per candidate and used as the
    acquisition value; the argmax is the point to evaluate (lecture 3). The draw
    makes the surface non-smooth, so the optimizer skips the L-BFGS-B polish.
    """

    def __init__(self, seed: int = 0) -> None:
        """Seed the sampler so each BO step draws a fresh but reproducible sample."""
        self.rng = np.random.default_rng(seed)

    @property
    def differentiable(self) -> bool:
        """Thompson sampling is a random draw, not a smooth surface."""
        return False

    def score(self, mu: FloatArray, sigma: FloatArray, f_best: float, step: int) -> FloatArray:
        """One Gaussian posterior sample per candidate (f_best unused)."""
        return np.asarray(self.rng.normal(mu, np.maximum(sigma, SIGMA_FLOOR)), dtype=np.float64)
