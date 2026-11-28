"""The LightGBM hyperparameter space used throughout the lab.

Twelve parameters: continuous, integer, log-scaled, one categorical
(``boosting_type``) and two conditional parameters (``subsample`` and
``subsample_freq`` are only meaningful for ``gbdt`` — GOSS replaces bagging
with gradient-based sampling and LightGBM forbids combining them).
"""

from __future__ import annotations

from enum import StrEnum

from bo_scratch.space.parameters import CategoricalParam, Condition, FloatParam, IntParam
from bo_scratch.space.search_space import SearchSpace


class BoostingType(StrEnum):
    """LightGBM boosting strategies included in the space."""

    GBDT = "gbdt"
    GOSS = "goss"


def build_lightgbm_space() -> SearchSpace:
    """Construct the 12-parameter mixed space for the LightGBM classifier."""
    gbdt_only = Condition(parent="boosting_type", value=BoostingType.GBDT.value)
    return SearchSpace(
        (
            CategoricalParam(
                name="boosting_type",
                choices=(BoostingType.GBDT.value, BoostingType.GOSS.value),
            ),
            IntParam(name="num_leaves", low=8, high=256, log=True),
            IntParam(name="max_depth", low=3, high=12),
            FloatParam(name="learning_rate", low=1e-3, high=0.3, log=True),
            IntParam(name="n_estimators", low=50, high=400, log=True),
            IntParam(name="min_child_samples", low=5, high=100, log=True),
            FloatParam(name="subsample", low=0.5, high=1.0, condition=gbdt_only),
            IntParam(name="subsample_freq", low=0, high=7, condition=gbdt_only),
            FloatParam(name="colsample_bytree", low=0.4, high=1.0),
            FloatParam(name="reg_alpha", low=1e-8, high=10.0, log=True),
            FloatParam(name="reg_lambda", low=1e-8, high=10.0, log=True),
            FloatParam(name="min_split_gain", low=0.0, high=1.0),
        )
    )
