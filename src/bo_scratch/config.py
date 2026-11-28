"""Experiment configuration loaded from YAML."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset partitions used for tuning and the final holdout check."""

    n_tuning: int = 60_000
    n_holdout: int = 100_000
    split_seed: int = 42
    raw_dir: Path = Path("data/raw")
    splits_dir: Path = Path("data/splits")


@dataclass(frozen=True)
class BudgetConfig:
    """Evaluation budget shared by every optimizer."""

    n_evaluations: int = 80
    n_initial: int = 10
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_folds: int = 3


@dataclass(frozen=True)
class BoConfig:
    """From-scratch BO settings (acquisition maximization procedure)."""

    surrogate: str = "gp"
    acquisition: str = "ei"
    xi: float = 0.01
    kappa0: float = 2.0
    kappa_scheduled: bool = True
    n_candidates: int = 2000
    n_top: int = 20
    n_local: int = 10
    local_sigma: float = 0.05


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    bo: BoConfig = field(default_factory=BoConfig)
    results_dir: Path = Path("results")
    figures_dir: Path = Path("reports/figures")
    seed: int = 42

    @staticmethod
    def from_yaml(path: Path | str) -> ExperimentConfig:
        """Load a config from YAML, applying defaults for absent keys."""
        with Path(path).open(encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle) or {}
        data_section = dict(raw.get("data", {}))
        for key in ("raw_dir", "splits_dir"):
            if key in data_section:
                data_section[key] = Path(data_section[key])
        budget_section = dict(raw.get("budget", {}))
        if "seeds" in budget_section:
            budget_section["seeds"] = tuple(budget_section["seeds"])
        return ExperimentConfig(
            data=DataConfig(**data_section),
            budget=BudgetConfig(**budget_section),
            bo=BoConfig(**raw.get("bo", {})),
            results_dir=Path(raw.get("results_dir", "results")),
            figures_dir=Path(raw.get("figures_dir", "reports/figures")),
            seed=int(raw.get("seed", 42)),
        )


def set_global_seed(seed: int) -> None:
    """Seed python and numpy global generators."""
    random.seed(seed)
    np.random.seed(seed)
