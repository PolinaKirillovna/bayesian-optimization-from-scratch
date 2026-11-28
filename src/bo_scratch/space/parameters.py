"""Parameter types: continuous, integer and categorical, optionally conditional.

Each parameter knows how to sample itself, and how to encode/decode its value
to/from the unit interval(s) used by the surrogate models. Log-scaled
parameters are encoded in log space so the surrogate sees a roughly uniform
response surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bo_scratch.errors import EncodingError, SpaceDefinitionError

# Value used for the encoded coordinates of inactive conditional parameters:
# the centre of the unit interval is the least-informative constant.
NEUTRAL_COORDINATE = 0.5
# Numerical slack for values sitting exactly on a bound.
ENCODE_TOLERANCE = 1e-9
MIN_CATEGORICAL_CHOICES = 2


@dataclass(frozen=True)
class Condition:
    """Activate a parameter only when ``parent`` (categorical) equals ``value``."""

    parent: str
    value: str


@dataclass(frozen=True)
class Parameter:
    """Base class: name plus optional activation condition."""

    name: str
    condition: Condition | None = None

    @property
    def n_dims(self) -> int:
        """Number of unit-hypercube coordinates this parameter occupies."""
        raise NotImplementedError

    def sample(self, rng: np.random.Generator) -> object:
        """Draw a uniform random value from the parameter's domain."""
        raise NotImplementedError

    def encode(self, value: object) -> list[float]:
        """Map a concrete value to coordinates in [0, 1]^n_dims."""
        raise NotImplementedError

    def decode(self, coordinates: list[float]) -> object:
        """Map hypercube coordinates back to a concrete value."""
        raise NotImplementedError


@dataclass(frozen=True)
class FloatParam(Parameter):
    """Continuous parameter on [low, high], optionally log-scaled."""

    low: float = 0.0
    high: float = 1.0
    log: bool = False

    def __post_init__(self) -> None:
        """Validate bounds (log scale requires strictly positive low)."""
        if self.low >= self.high:
            raise SpaceDefinitionError(f"{self.name}: low must be < high")
        if self.log and self.low <= 0:
            raise SpaceDefinitionError(f"{self.name}: log scale requires low > 0")

    @property
    def n_dims(self) -> int:
        """One coordinate."""
        return 1

    def sample(self, rng: np.random.Generator) -> float:
        """Uniform in value space, or uniform in log space when log-scaled."""
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def encode(self, value: object) -> list[float]:
        """Linear (or log-linear) map of the value onto [0, 1]."""
        v = float(value)  # type: ignore[arg-type]
        if self.log:
            unit = (math.log(v) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        else:
            unit = (v - self.low) / (self.high - self.low)
        if not -ENCODE_TOLERANCE <= unit <= 1 + ENCODE_TOLERANCE:
            raise EncodingError(f"{self.name}: value {v} outside [{self.low}, {self.high}]")
        return [min(max(unit, 0.0), 1.0)]

    def decode(self, coordinates: list[float]) -> float:
        """Inverse of :meth:`encode`, clipping to the unit interval first."""
        unit = min(max(coordinates[0], 0.0), 1.0)
        if self.log:
            return float(
                math.exp(math.log(self.low) + unit * (math.log(self.high) - math.log(self.low)))
            )
        return float(self.low + unit * (self.high - self.low))


@dataclass(frozen=True)
class IntParam(Parameter):
    """Integer parameter on [low, high], optionally log-scaled."""

    low: int = 0
    high: int = 1
    log: bool = False

    def __post_init__(self) -> None:
        """Validate bounds (log scale requires strictly positive low)."""
        if self.low >= self.high:
            raise SpaceDefinitionError(f"{self.name}: low must be < high")
        if self.log and self.low <= 0:
            raise SpaceDefinitionError(f"{self.name}: log scale requires low > 0")

    @property
    def n_dims(self) -> int:
        """One coordinate."""
        return 1

    def sample(self, rng: np.random.Generator) -> int:
        """Uniform integer, or log-uniform rounded to the nearest integer."""
        if self.log:
            value = math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
            return int(min(max(round(value), self.low), self.high))
        return int(rng.integers(self.low, self.high + 1))

    def encode(self, value: object) -> list[float]:
        """Encode like a float; integers share the continuous embedding."""
        v = float(value)  # type: ignore[arg-type]
        if self.log:
            unit = (math.log(v) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        else:
            unit = (v - self.low) / (self.high - self.low)
        if not -ENCODE_TOLERANCE <= unit <= 1 + ENCODE_TOLERANCE:
            raise EncodingError(f"{self.name}: value {v} outside [{self.low}, {self.high}]")
        return [min(max(unit, 0.0), 1.0)]

    def decode(self, coordinates: list[float]) -> int:
        """Decode like a float, then round and clamp to the integer range."""
        unit = min(max(coordinates[0], 0.0), 1.0)
        if self.log:
            value = math.exp(math.log(self.low) + unit * (math.log(self.high) - math.log(self.low)))
        else:
            value = self.low + unit * (self.high - self.low)
        return int(min(max(round(value), self.low), self.high))


@dataclass(frozen=True)
class CategoricalParam(Parameter):
    """Categorical parameter encoded one-hot (one coordinate per choice)."""

    choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate that there are at least two distinct choices."""
        if len(self.choices) < MIN_CATEGORICAL_CHOICES:
            raise SpaceDefinitionError(f"{self.name}: need at least 2 choices")
        if len(set(self.choices)) != len(self.choices):
            raise SpaceDefinitionError(f"{self.name}: duplicate choices")

    @property
    def n_dims(self) -> int:
        """One one-hot coordinate per choice."""
        return len(self.choices)

    def sample(self, rng: np.random.Generator) -> str:
        """Uniform choice."""
        return str(rng.choice(list(self.choices)))

    def encode(self, value: object) -> list[float]:
        """One-hot encoding of the chosen category."""
        if value not in self.choices:
            raise EncodingError(f"{self.name}: unknown category {value!r}")
        return [1.0 if choice == value else 0.0 for choice in self.choices]

    def decode(self, coordinates: list[float]) -> str:
        """Argmax over the one-hot block (robust to perturbed coordinates)."""
        return self.choices[int(np.argmax(coordinates))]
