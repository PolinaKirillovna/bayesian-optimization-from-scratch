"""Multi-fidelity CV objective via fold intensification (brief item 13).

Lecture 3 / SMAC-style intensification: a configuration is first scored on a
single CV fold (cheap, low fidelity). Only configurations whose low-fidelity
score clears a promotion gate — the median low-fidelity score seen so far — are
evaluated on the remaining folds (full fidelity). Unpromising configurations
cost one fold instead of ``high_folds``, so the same evaluation budget buys more
exploration. ``total_fold_fits`` tracks the real compute (fold fits), the fair
wall-clock proxy for comparing against the full-fidelity objective.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bo_scratch.errors import ObjectiveEvaluationError
from bo_scratch.space.search_space import Config

logger = logging.getLogger(__name__)

PENALTY_VALUE = 0.5
LIGHTGBM_NUM_THREADS = 3
DEFAULT_LOW_FOLDS = 1
DEFAULT_HIGH_FOLDS = 3


class MultiFidelityCVObjective:
    """Fold-intensified CV ROC-AUC: 1 fold first, all folds only if promising."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        low_folds: int = DEFAULT_LOW_FOLDS,
        high_folds: int = DEFAULT_HIGH_FOLDS,
        seed: int = 42,
    ) -> None:
        """Store the data and the low/high fidelity fold counts.

        Args:
            X: Tuning features (categorical columns as pandas 'category').
            y: Binary target.
            low_folds: Folds evaluated at low fidelity (the cheap screen).
            high_folds: Total folds at full fidelity (must exceed ``low_folds``).
            seed: Fold-assignment seed, shared with the full-fidelity objective.
        """
        if not 0 < low_folds < high_folds:
            raise ObjectiveEvaluationError("require 0 < low_folds < high_folds")
        self.X = X
        self.y = y
        self.low_folds = low_folds
        self.high_folds = high_folds
        self.seed = seed
        self.folds = list(
            StratifiedKFold(n_splits=high_folds, shuffle=True, random_state=seed).split(X, y)
        )
        self.low_scores: list[float] = []
        self.total_fold_fits = 0
        self.n_promoted = 0
        self.n_evaluations = 0

    def fold_score(self, config: Config, fold_index: int) -> float:
        """Fit LightGBM on one fold's train part, return its validation ROC-AUC."""
        train_idx, valid_idx = self.folds[fold_index]
        params: dict[str, Any] = dict(config)
        model = lgb.LGBMClassifier(
            **params, n_jobs=LIGHTGBM_NUM_THREADS, random_state=self.seed, verbose=-1
        )
        try:
            model.fit(self.X.iloc[train_idx], self.y.iloc[train_idx])
            proba = np.asarray(model.predict_proba(self.X.iloc[valid_idx]))[:, 1]
        except Exception as error:
            raise ObjectiveEvaluationError(f"LightGBM failed for {config}: {error}") from error
        self.total_fold_fits += 1
        return float(roc_auc_score(self.y.iloc[valid_idx], proba))

    def promotion_gate(self) -> float:
        """Median low-fidelity score so far; everything passes until there is history."""
        if not self.low_scores:
            return -float(np.inf)
        return float(np.median(self.low_scores))

    def __call__(self, config: Config) -> float:
        """Screen on ``low_folds``; promote promising configs to ``high_folds``."""
        start = time.perf_counter()
        self.n_evaluations += 1
        try:
            low_fold_scores = [self.fold_score(config, index) for index in range(self.low_folds)]
        except ObjectiveEvaluationError as error:
            logger.warning("Penalised failing config: %s", error)
            return PENALTY_VALUE
        low_mean = float(np.mean(low_fold_scores))
        gate = self.promotion_gate()
        self.low_scores.append(low_mean)
        if low_mean < gate:
            logger.debug(
                "Not promoted (%.4f < gate %.4f) in %.1fs",
                low_mean,
                gate,
                time.perf_counter() - start,
            )
            return low_mean
        self.n_promoted += 1
        rest = [self.fold_score(config, index) for index in range(self.low_folds, self.high_folds)]
        return float(np.mean(low_fold_scores + rest))
