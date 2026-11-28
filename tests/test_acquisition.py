"""Closed-form checks of EI, PI and UCB against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from bo_scratch.acquisition.functions import (
    ExpectedImprovement,
    ProbabilityOfImprovement,
    UpperConfidenceBound,
)


def test_expected_improvement_matches_closed_form() -> None:
    # mu=1, sigma=1, f_best=0, xi=0 -> z=1, EI = z*Phi(z) + phi(z)
    acquisition = ExpectedImprovement(xi=0.0)
    mu, sigma = np.array([1.0]), np.array([1.0])
    expected = 1.0 * stats.norm.cdf(1.0) + stats.norm.pdf(1.0)
    assert acquisition.score(mu, sigma, f_best=0.0, step=1)[0] == pytest.approx(expected)


def test_expected_improvement_with_xi_shifts_z() -> None:
    acquisition = ExpectedImprovement(xi=0.5)
    mu, sigma = np.array([1.0]), np.array([2.0])
    z = (1.0 - 0.0 - 0.5) / 2.0
    expected = 2.0 * (z * stats.norm.cdf(z) + stats.norm.pdf(z))
    assert acquisition.score(mu, sigma, f_best=0.0, step=1)[0] == pytest.approx(expected)


def test_expected_improvement_zero_at_zero_sigma() -> None:
    acquisition = ExpectedImprovement(xi=0.0)
    score = acquisition.score(np.array([10.0]), np.array([0.0]), f_best=0.0, step=1)
    assert score[0] == 0.0


def test_probability_of_improvement_matches_phi() -> None:
    acquisition = ProbabilityOfImprovement(xi=0.0)
    mu, sigma = np.array([1.0]), np.array([1.0])
    assert acquisition.score(mu, sigma, f_best=0.0, step=1)[0] == pytest.approx(stats.norm.cdf(1.0))


def test_ucb_constant_mode() -> None:
    acquisition = UpperConfidenceBound(kappa0=2.0, scheduled=False)
    score = acquisition.score(np.array([0.5]), np.array([0.1]), f_best=0.0, step=7)
    assert score[0] == pytest.approx(0.5 + 2.0 * 0.1)


def test_ucb_schedule_grows_with_step() -> None:
    acquisition = UpperConfidenceBound(kappa0=2.0, scheduled=True)
    assert acquisition.kappa(1) == pytest.approx(2.0 * math.sqrt(math.log(2)))
    assert acquisition.kappa(100) > acquisition.kappa(10) > acquisition.kappa(1)
