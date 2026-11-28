"""The tuning objective: 3-fold stratified CV ROC-AUC of a LightGBM classifier.

Failures (degenerate configurations that crash LightGBM) are converted to a
penalized objective value of 0.5 — the AUC of a random classifier — so the
optimizer learns to avoid that region instead of dying.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bo_scratch.errors import ObjectiveEvaluationError
from bo_scratch.space.search_space import Config

logger = logging.getLogger(__name__)

PENALTY_VALUE = 0.5  # ROC-AUC of random guessing
LIGHTGBM_NUM_THREADS = 3  # the CPU is shared with other experiments


class Objective(Protocol):
    """Maps a configuration to a scalar score (higher is better)."""

    def __call__(self, config: Config) -> float:
        """Evaluate one configuration."""
        ...


class LightGBMCVObjective:
    """Cross-validated ROC-AUC with per-config caching and failure handling."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_folds: int = 3,
        seed: int = 42,
    ) -> None:
        """Store the tuning data and the CV protocol.

        Args:
            X: Tuning features (categorical columns as pandas 'category').
            y: Binary target (y is the standard target symbol).
            n_folds: Stratified CV folds.
            seed: Fold assignment seed (fixed across all optimizers).
        """
        self.X = X
        self.y = y
        self.n_folds = n_folds
        self.seed = seed
        self.cache: dict[str, float] = {}
        self.n_evaluations = 0
        self.n_cache_hits = 0
        self.n_failures = 0

    def cache_key(self, config: Config) -> str:
        """Stable JSON key for an evaluated configuration."""
        return json.dumps(config, sort_keys=True, default=str)

    def __call__(self, config: Config) -> float:
        """Return mean CV ROC-AUC for the config (cached, penalised on failure)."""
        key = self.cache_key(config)
        if key in self.cache:
            self.n_cache_hits += 1
            return self.cache[key]
        start = time.perf_counter()
        try:
            value = self.evaluate(config)
        except ObjectiveEvaluationError as error:
            logger.warning("Penalised failing config: %s", error)
            self.n_failures += 1
            value = PENALTY_VALUE
        self.n_evaluations += 1
        self.cache[key] = value
        logger.debug("Objective %.4f in %.1fs", value, time.perf_counter() - start)
        return value

    def evaluate(self, config: Config) -> float:
        """One full stratified CV; raises ObjectiveEvaluationError on crash."""
        folds = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        scores: list[float] = []
        for train_idx, valid_idx in folds.split(self.X, self.y):
            params: dict[str, Any] = dict(config)
            model = lgb.LGBMClassifier(
                **params,
                n_jobs=LIGHTGBM_NUM_THREADS,
                random_state=self.seed,
                verbose=-1,
            )
            try:
                model.fit(self.X.iloc[train_idx], self.y.iloc[train_idx])
                proba = np.asarray(model.predict_proba(self.X.iloc[valid_idx]))[:, 1]
            except Exception as error:
                raise ObjectiveEvaluationError(f"LightGBM failed for {config}: {error}") from error
            scores.append(float(roc_auc_score(self.y.iloc[valid_idx], proba)))
        return float(np.mean(scores))
