"""Run the method x seed experiment grid and persist tidy results."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from bo_scratch.acquisition.functions import (
    AcquisitionFunction,
    ExpectedImprovement,
    ProbabilityOfImprovement,
    ThompsonSampling,
    UpperConfidenceBound,
)
from bo_scratch.config import ExperimentConfig
from bo_scratch.errors import SpaceDefinitionError
from bo_scratch.objective.lightgbm_cv import Objective
from bo_scratch.optimizers.base import Optimizer, TrialHistory
from bo_scratch.optimizers.bayesian import BayesianOptimizer
from bo_scratch.optimizers.optuna_adapter import OptunaOptimizer, OptunaSamplerType
from bo_scratch.optimizers.random_search import RandomSearch
from bo_scratch.space.search_space import SearchSpace
from bo_scratch.surrogates.models import (
    GaussianProcessSurrogate,
    RandomForestSurrogate,
    Surrogate,
)

logger = logging.getLogger(__name__)

METHOD_NAMES = ("bo_gp", "bo_rf", "random_search", "optuna_tpe", "optuna_random")
# Acquisition ablation (item 12): BO-GP with each acquisition. bo_gp itself is EI.
ACQUISITION_ABLATION = {
    "bo_gp_pi": "pi",
    "bo_gp_ucb": "ucb",
    "bo_gp_thompson": "thompson",
}
ABLATION_METHODS = tuple(ACQUISITION_ABLATION)


def build_surrogate(kind: str, seed: int) -> Surrogate:
    """Factory for the configured surrogate."""
    if kind == "gp":
        return GaussianProcessSurrogate(seed=seed)
    if kind == "rf":
        return RandomForestSurrogate(seed=seed)
    raise SpaceDefinitionError(f"Unknown surrogate {kind!r}")


def build_named_acquisition(kind: str, config: ExperimentConfig, seed: int) -> AcquisitionFunction:
    """Build an acquisition by explicit name (seed used by Thompson sampling)."""
    if kind == "ei":
        return ExpectedImprovement(xi=config.bo.xi)
    if kind == "pi":
        return ProbabilityOfImprovement(xi=config.bo.xi)
    if kind == "ucb":
        return UpperConfidenceBound(kappa0=config.bo.kappa0, scheduled=config.bo.kappa_scheduled)
    if kind == "thompson":
        return ThompsonSampling(seed=seed)
    raise SpaceDefinitionError(f"Unknown acquisition {kind!r}")


def build_acquisition(config: ExperimentConfig, seed: int) -> AcquisitionFunction:
    """Factory for the configured acquisition function."""
    return build_named_acquisition(config.bo.acquisition, config, seed)


def build_optimizer(
    method: str, space: SearchSpace, seed: int, config: ExperimentConfig
) -> Optimizer:
    """Instantiate one of the five compared optimizers."""
    if method == "random_search":
        return RandomSearch(space, seed)
    if method == "optuna_tpe":
        return OptunaOptimizer(space, seed, OptunaSamplerType.TPE)
    if method == "optuna_random":
        return OptunaOptimizer(space, seed, OptunaSamplerType.RANDOM)
    if method in {"bo_gp", "bo_rf"} or method in ACQUISITION_ABLATION:
        surrogate_kind = "rf" if method == "bo_rf" else "gp"
        acquisition = (
            build_named_acquisition(ACQUISITION_ABLATION[method], config, seed)
            if method in ACQUISITION_ABLATION
            else build_acquisition(config, seed)
        )
        return BayesianOptimizer(
            space,
            seed,
            surrogate=build_surrogate(surrogate_kind, seed),
            acquisition=acquisition,
            n_initial=config.budget.n_initial,
            n_candidates=config.bo.n_candidates,
            n_top=config.bo.n_top,
            n_local=config.bo.n_local,
            local_sigma=config.bo.local_sigma,
            name=method,
        )
    raise SpaceDefinitionError(f"Unknown method {method!r}")


def run_single(
    method: str,
    seed: int,
    space: SearchSpace,
    objective: Objective,
    config: ExperimentConfig,
    on_step: Callable[[int, float], None] | None = None,
) -> TrialHistory:
    """Run one optimizer for the configured number of evaluations."""
    optimizer = build_optimizer(method, space, seed, config)
    for step in range(config.budget.n_evaluations):
        suggested = optimizer.ask()
        start = time.perf_counter()
        value = objective(suggested)
        optimizer.tell(suggested, value, elapsed_seconds=time.perf_counter() - start)
        if on_step is not None:
            on_step(step + 1, value)
    best = optimizer.history.best_record
    logger.info("%s seed=%d done: best %.5f at step %d", method, seed, best.value, best.step)
    return optimizer.history
