"""Hyperparameter importance estimated from (config -> objective) history.

Two complementary estimators over the encoded trial history:
1. permutation importance of a RandomForestRegressor fitted on
   encoded configs vs objective values;
2. mutual information between each encoded coordinate and the objective.

The Optuna runs additionally report fANOVA importances
(``optuna.importance.FanovaImportanceEvaluator``) for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance

from bo_scratch.arrays import FloatArray
from bo_scratch.optimizers.base import TrialHistory
from bo_scratch.space.search_space import SearchSpace

RF_ESTIMATORS = 300
PERMUTATION_REPEATS = 10


@dataclass(frozen=True)
class ImportanceResult:
    """Per-encoded-dimension importances from both estimators."""

    dim_names: tuple[str, ...]
    permutation: FloatArray
    mutual_information: FloatArray

    def top(self, k: int = 3) -> list[str]:
        """Names of the k dimensions with the highest permutation importance."""
        order = np.argsort(self.permutation)[::-1][:k]
        return [self.dim_names[i] for i in order]


def compute_importances(
    space: SearchSpace, histories: list[TrialHistory], seed: int = 0
) -> ImportanceResult:
    """Fit RF on all encoded trials and compute both importance estimates."""
    X = np.stack(
        [space.encode(record.config) for history in histories for record in history.records]
    )
    y = np.asarray(
        [record.value for history in histories for record in history.records], dtype=np.float64
    )
    model = RandomForestRegressor(n_estimators=RF_ESTIMATORS, random_state=seed, n_jobs=2)
    model.fit(X, y)
    permutation = permutation_importance(
        model, X, y, n_repeats=PERMUTATION_REPEATS, random_state=seed, n_jobs=2
    )
    mutual_information = mutual_info_regression(X, y, random_state=seed)
    return ImportanceResult(
        dim_names=tuple(space.dim_names),
        permutation=np.asarray(permutation.importances_mean, dtype=np.float64),
        mutual_information=np.asarray(mutual_information, dtype=np.float64),
    )
