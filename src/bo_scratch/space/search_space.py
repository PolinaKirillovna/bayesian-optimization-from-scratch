"""The search space: sampling, validation and hypercube encoding of configs.

A configuration is a plain ``dict[str, float | int | str]`` containing only the
parameters that are *active* under its conditional structure. The encoded
representation always has the same dimensionality: inactive parameters occupy
their coordinates with the neutral constant 0.5, so surrogates see a fixed-size
vector.
"""

from __future__ import annotations

import numpy as np

from bo_scratch.arrays import FloatArray
from bo_scratch.errors import EncodingError, SpaceDefinitionError
from bo_scratch.space.parameters import (
    NEUTRAL_COORDINATE,
    CategoricalParam,
    Parameter,
)

Config = dict[str, float | int | str]


class SearchSpace:
    """Ordered collection of parameters with conditional activation."""

    def __init__(self, parameters: tuple[Parameter, ...]) -> None:
        """Validate names and conditional references."""
        names = [parameter.name for parameter in parameters]
        if len(set(names)) != len(names):
            raise SpaceDefinitionError("Duplicate parameter names")
        self.parameters = parameters
        self.by_name = {parameter.name: parameter for parameter in parameters}
        for parameter in parameters:
            condition = parameter.condition
            if condition is None:
                continue
            parent = self.by_name.get(condition.parent)
            if parent is None:
                raise SpaceDefinitionError(
                    f"{parameter.name}: condition references unknown parent {condition.parent!r}"
                )
            if not isinstance(parent, CategoricalParam):
                raise SpaceDefinitionError(
                    f"{parameter.name}: condition parent {condition.parent!r} must be categorical"
                )
            if condition.value not in parent.choices:
                raise SpaceDefinitionError(
                    f"{parameter.name}: condition value {condition.value!r} "
                    f"is not a choice of {condition.parent!r}"
                )

    @property
    def n_dims(self) -> int:
        """Total number of encoded coordinates."""
        return sum(parameter.n_dims for parameter in self.parameters)

    @property
    def dim_names(self) -> list[str]:
        """Human-readable name of every encoded coordinate (for importance plots)."""
        names: list[str] = []
        for parameter in self.parameters:
            if isinstance(parameter, CategoricalParam):
                names.extend(f"{parameter.name}={choice}" for choice in parameter.choices)
            else:
                names.append(parameter.name)
        return names

    def is_active(self, parameter: Parameter, config: Config) -> bool:
        """A parameter is active when it has no condition or the condition holds."""
        if parameter.condition is None:
            return True
        return config.get(parameter.condition.parent) == parameter.condition.value

    def sample(self, rng: np.random.Generator) -> Config:
        """Draw a random configuration; inactive parameters are omitted.

        Unconditional parameters are sampled first so conditions can be
        resolved regardless of declaration order.
        """
        config: Config = {}
        for parameter in self.parameters:
            if parameter.condition is None:
                config[parameter.name] = parameter.sample(rng)  # type: ignore[assignment]
        for parameter in self.parameters:
            if parameter.condition is not None and self.is_active(parameter, config):
                config[parameter.name] = parameter.sample(rng)  # type: ignore[assignment]
        return config

    def encode(self, config: Config) -> FloatArray:
        """Encode a configuration to the unit hypercube (fixed dimensionality)."""
        coordinates: list[float] = []
        for parameter in self.parameters:
            if self.is_active(parameter, config):
                if parameter.name not in config:
                    raise EncodingError(f"Active parameter {parameter.name!r} missing from config")
                coordinates.extend(parameter.encode(config[parameter.name]))
            else:
                coordinates.extend([NEUTRAL_COORDINATE] * parameter.n_dims)
        return np.asarray(coordinates, dtype=np.float64)

    def decode(self, point: FloatArray) -> Config:
        """Decode a hypercube point to a configuration (drops inactive params)."""
        if len(point) != self.n_dims:
            raise EncodingError(f"Expected {self.n_dims} coordinates, got {len(point)}")
        full: Config = {}
        offset = 0
        for parameter in self.parameters:
            block = [float(coordinate) for coordinate in point[offset : offset + parameter.n_dims]]
            full[parameter.name] = parameter.decode(block)  # type: ignore[assignment]
            offset += parameter.n_dims
        # Second pass: remove parameters whose condition does not hold.
        return {
            name: value for name, value in full.items() if self.is_active(self.by_name[name], full)
        }

    def validate(self, config: Config) -> None:
        """Raise :class:`EncodingError` when a config does not fit the space."""
        self.encode(config)
