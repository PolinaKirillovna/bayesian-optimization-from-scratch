"""Optimizer interface (ask/tell) and the shared trial-history record."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bo_scratch.errors import OptimizerStateError
from bo_scratch.space.search_space import Config, SearchSpace


@dataclass(frozen=True)
class TrialRecord:
    """One evaluated configuration."""

    step: int
    config: Config
    value: float
    elapsed_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialHistory:
    """Ordered evaluation log shared by every optimizer."""

    method: str
    seed: int
    records: list[TrialRecord] = field(default_factory=list)

    def add(self, record: TrialRecord) -> None:
        """Append one finished trial."""
        self.records.append(record)

    @property
    def values(self) -> list[float]:
        """Objective values in evaluation order."""
        return [record.value for record in self.records]

    @property
    def best_so_far(self) -> list[float]:
        """Running maximum of the objective (maximization convention)."""
        best: list[float] = []
        current = float("-inf")
        for value in self.values:
            current = max(current, value)
            best.append(current)
        return best

    @property
    def best_record(self) -> TrialRecord:
        """The record with the highest objective value."""
        if not self.records:
            raise OptimizerStateError("History is empty")
        return max(self.records, key=lambda record: record.value)

    def save(self, path: Path) -> None:
        """Serialise the full history to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": self.method,
            "seed": self.seed,
            "records": [asdict(record) for record in self.records],
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    @staticmethod
    def load(path: Path) -> TrialHistory:
        """Reload a history written by :meth:`save`."""
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        history = TrialHistory(method=payload["method"], seed=payload["seed"])
        for raw in payload["records"]:
            history.add(TrialRecord(**raw))
        return history


class Optimizer(ABC):
    """ask/tell optimizer over a :class:`SearchSpace` (maximization)."""

    def __init__(self, space: SearchSpace, seed: int, name: str) -> None:
        """Store the space, seed and reporting name."""
        self.space = space
        self.seed = seed
        self.name = name
        self.history = TrialHistory(method=name, seed=seed)

    @abstractmethod
    def ask(self) -> Config:
        """Propose the next configuration to evaluate."""

    def tell(self, config: Config, value: float, elapsed_seconds: float) -> None:
        """Record the result of evaluating ``config``."""
        self.history.add(
            TrialRecord(
                step=len(self.history.records) + 1,
                config=config,
                value=value,
                elapsed_seconds=elapsed_seconds,
            )
        )
