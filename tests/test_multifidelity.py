"""Tests for the multi-fidelity (fold-intensified) objective (brief item 13)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bo_scratch.errors import ObjectiveEvaluationError
from bo_scratch.objective.multifidelity import MultiFidelityCVObjective


def make_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 150
    feature = rng.normal(size=n)
    frame = pd.DataFrame({"f0": feature, "f1": rng.normal(size=n)})
    labels = pd.Series((feature + 0.3 * rng.normal(size=n) > 0).astype(int))
    return frame, labels


def small_config() -> dict[str, object]:
    return {"n_estimators": 15, "num_leaves": 7, "max_depth": 3, "learning_rate": 0.2}


def test_requires_low_below_high() -> None:
    features, labels = make_data()
    with pytest.raises(ObjectiveEvaluationError):
        MultiFidelityCVObjective(features, labels, low_folds=3, high_folds=3)


def test_first_config_is_promoted_to_full_fidelity() -> None:
    features, labels = make_data()
    objective = MultiFidelityCVObjective(features, labels, low_folds=1, high_folds=3)

    score = objective(small_config())

    assert 0.0 <= score <= 1.0
    assert objective.n_promoted == 1  # gate is -inf on the first call
    assert objective.total_fold_fits == 3  # 1 low + 2 promoted folds


def test_fold_fits_stay_between_low_and_high_budgets() -> None:
    features, labels = make_data()
    objective = MultiFidelityCVObjective(features, labels, low_folds=1, high_folds=3)
    rng = np.random.default_rng(1)

    for unused_eval in range(8):
        config = small_config()
        config["learning_rate"] = float(rng.uniform(0.01, 0.3))
        objective(config)

    assert objective.n_evaluations == 8
    # Every eval costs >= low_folds and <= high_folds fold fits; intensification
    # means the total is strictly below the all-full-fidelity budget.
    assert objective.total_fold_fits >= 8 * objective.low_folds
    assert objective.total_fold_fits <= 8 * objective.high_folds
    assert objective.n_promoted < objective.n_evaluations
