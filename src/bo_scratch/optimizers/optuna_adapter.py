"""Adapter exposing Optuna samplers through the same ask/tell interface.

The LightGBM space is mirrored with ``suggest_*`` calls, including the
conditional structure: ``subsample``/``subsample_freq`` are only suggested when
``boosting_type == "gbdt"``, which lets TPE model the dependency natively.
"""

from __future__ import annotations

from enum import StrEnum

import optuna

from bo_scratch.optimizers.base import Optimizer
from bo_scratch.space.lightgbm_space import BoostingType
from bo_scratch.space.search_space import Config, SearchSpace

LEARNING_RATE_RANGE = (1e-3, 0.3)
NUM_LEAVES_RANGE = (8, 256)
MAX_DEPTH_RANGE = (3, 12)
N_ESTIMATORS_RANGE = (50, 400)
MIN_CHILD_SAMPLES_RANGE = (5, 100)
SUBSAMPLE_RANGE = (0.5, 1.0)
SUBSAMPLE_FREQ_RANGE = (0, 7)
COLSAMPLE_RANGE = (0.4, 1.0)
REG_RANGE = (1e-8, 10.0)
MIN_SPLIT_GAIN_RANGE = (0.0, 1.0)


class OptunaSamplerType(StrEnum):
    """Optuna samplers compared in the lab."""

    TPE = "tpe"
    RANDOM = "random"


def suggest_lightgbm_config(trial: optuna.trial.Trial) -> Config:
    """Mirror of :func:`build_lightgbm_space` using Optuna's suggest API."""
    config: Config = {
        "boosting_type": trial.suggest_categorical(
            "boosting_type", [BoostingType.GBDT.value, BoostingType.GOSS.value]
        ),
        "num_leaves": trial.suggest_int("num_leaves", *NUM_LEAVES_RANGE, log=True),
        "max_depth": trial.suggest_int("max_depth", *MAX_DEPTH_RANGE),
        "learning_rate": trial.suggest_float("learning_rate", *LEARNING_RATE_RANGE, log=True),
        "n_estimators": trial.suggest_int("n_estimators", *N_ESTIMATORS_RANGE, log=True),
        "min_child_samples": trial.suggest_int(
            "min_child_samples", *MIN_CHILD_SAMPLES_RANGE, log=True
        ),
        "colsample_bytree": trial.suggest_float("colsample_bytree", *COLSAMPLE_RANGE),
        "reg_alpha": trial.suggest_float("reg_alpha", *REG_RANGE, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", *REG_RANGE, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", *MIN_SPLIT_GAIN_RANGE),
    }
    if config["boosting_type"] == BoostingType.GBDT.value:
        config["subsample"] = trial.suggest_float("subsample", *SUBSAMPLE_RANGE)
        config["subsample_freq"] = trial.suggest_int("subsample_freq", *SUBSAMPLE_FREQ_RANGE)
    return config


class OptunaOptimizer(Optimizer):
    """Wrap an Optuna study so it shares TrialHistory with the scratch methods."""

    def __init__(self, space: SearchSpace, seed: int, sampler_type: OptunaSamplerType) -> None:
        """Create the study with the requested sampler."""
        sampler: optuna.samplers.BaseSampler
        if sampler_type is OptunaSamplerType.TPE:
            sampler = optuna.samplers.TPESampler(seed=seed)
        else:
            sampler = optuna.samplers.RandomSampler(seed=seed)
        super().__init__(space, seed, name=f"optuna_{sampler_type.value}")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self.pending: optuna.trial.Trial | None = None

    def ask(self) -> Config:
        """Open an Optuna trial and translate it to a plain config dict."""
        self.pending = self.study.ask()
        return suggest_lightgbm_config(self.pending)

    def tell(self, config: Config, value: float, elapsed_seconds: float) -> None:
        """Close the pending Optuna trial and record to the shared history."""
        if self.pending is not None:
            self.study.tell(self.pending, value)
            self.pending = None
        super().tell(config, value, elapsed_seconds)
