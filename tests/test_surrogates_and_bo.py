"""Surrogate sanity and the BO-beats-random smoke test on a synthetic function."""

from __future__ import annotations

import numpy as np
import pytest

from bo_scratch.acquisition.functions import ExpectedImprovement, ThompsonSampling
from bo_scratch.errors import SurrogateError
from bo_scratch.optimizers.bayesian import BayesianOptimizer
from bo_scratch.optimizers.random_search import RandomSearch
from bo_scratch.space.parameters import FloatParam
from bo_scratch.space.search_space import Config, SearchSpace
from bo_scratch.surrogates.models import GaussianProcessSurrogate, RandomForestSurrogate


def quadratic_objective(config: Config) -> float:
    """Smooth 2D bump with maximum 1.0 at (0.3, 0.7)."""
    x = float(config["x"])
    y = float(config["y"])
    return 1.0 - ((x - 0.3) ** 2 + (y - 0.7) ** 2)


@pytest.fixture()
def toy_space() -> SearchSpace:
    return SearchSpace(
        (FloatParam(name="x", low=0.0, high=1.0), FloatParam(name="y", low=0.0, high=1.0))
    )


def test_gp_surrogate_is_certain_at_observed_points() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(20, 2))
    y = 1.0 - ((X[:, 0] - 0.3) ** 2 + (X[:, 1] - 0.7) ** 2)
    surrogate = GaussianProcessSurrogate(seed=0)
    surrogate.fit(X, y)
    unused_mean, std_at_observed = surrogate.predict(X)
    unused_mean2, std_far_away = surrogate.predict(np.array([[0.999, 0.001]]))
    assert std_at_observed.mean() < std_far_away[0]


def test_gp_ard_learns_per_dimension_length_scales() -> None:
    # y depends only on dim 0; ARD should give dim 0 a much shorter length scale.
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(40, 3))
    y = np.sin(6.0 * X[:, 0])
    surrogate = GaussianProcessSurrogate(seed=0, ard=True)
    surrogate.fit(X, y)
    length_scales = surrogate.model.kernel_.k1.k2.length_scale
    assert np.ndim(length_scales) == 1
    assert len(length_scales) == 3
    assert length_scales[0] < length_scales[1]
    assert length_scales[0] < length_scales[2]


def test_gp_predict_before_fit_raises() -> None:
    with pytest.raises(SurrogateError):
        GaussianProcessSurrogate().predict(np.zeros((1, 2)))


def test_thompson_sampling_is_not_differentiable_and_varies() -> None:
    thompson = ThompsonSampling(seed=0)
    mu = np.array([0.5, 0.5, 0.5])
    sigma = np.array([0.2, 0.2, 0.2])
    first = thompson.score(mu, sigma, f_best=0.4, step=1)
    second = thompson.score(mu, sigma, f_best=0.4, step=2)
    assert thompson.differentiable is False
    assert not np.allclose(first, second)  # fresh draw each call


def test_bo_with_thompson_uses_local_refinement(toy_space: SearchSpace) -> None:
    bo = BayesianOptimizer(
        toy_space,
        seed=0,
        surrogate=GaussianProcessSurrogate(seed=0),
        acquisition=ThompsonSampling(seed=0),
        n_initial=6,
        n_candidates=200,
        n_top=10,
        n_local=5,
    )
    for unused_step in range(12):
        config = bo.ask()
        bo.tell(config, quadratic_objective(config), 0.0)
    assert len(bo.history.records) == 12


def test_rf_surrogate_returns_positive_std() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(30, 2))
    y = X[:, 0] + rng.normal(scale=0.01, size=30)
    surrogate = RandomForestSurrogate(n_estimators=50, seed=0)
    surrogate.fit(X, y)
    unused_mean, std = surrogate.predict(rng.uniform(size=(5, 2)))
    assert np.all(std > 0)


def test_bo_beats_random_on_smooth_function(toy_space: SearchSpace) -> None:
    budget = 20
    bo_wins = 0
    n_seeds = 5
    for seed in range(n_seeds):
        bo = BayesianOptimizer(
            toy_space,
            seed,
            surrogate=GaussianProcessSurrogate(seed=seed),
            acquisition=ExpectedImprovement(xi=0.01),
            n_initial=6,
            n_candidates=300,
            n_top=10,
            n_local=5,
        )
        random_search = RandomSearch(toy_space, seed)
        for optimizer in (bo, random_search):
            for unused_step in range(budget):
                config = optimizer.ask()
                optimizer.tell(config, quadratic_objective(config), 0.0)
        if bo.history.best_record.value >= random_search.history.best_record.value:
            bo_wins += 1
    assert bo_wins >= 3  # BO should win most seeds on a smooth 2D function


def test_ask_tell_history_bookkeeping(toy_space: SearchSpace) -> None:
    optimizer = RandomSearch(toy_space, seed=0)
    for unused_step in range(5):
        config = optimizer.ask()
        optimizer.tell(config, quadratic_objective(config), 0.1)
    assert len(optimizer.history.records) == 5
    assert optimizer.history.best_so_far == sorted(optimizer.history.best_so_far)
    assert optimizer.history.best_record.value == max(optimizer.history.values)
