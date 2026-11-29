"""Project-specific exception hierarchy."""

from __future__ import annotations


class BoScratchError(Exception):
    """Base class for all errors raised by this package."""


class SpaceDefinitionError(BoScratchError):
    """A parameter or search-space definition is invalid."""


class EncodingError(BoScratchError):
    """A configuration cannot be encoded to or decoded from the hypercube."""


class ObjectiveEvaluationError(BoScratchError):
    """The objective failed to evaluate a configuration (model fit crashed)."""


class DatasetMismatchError(BoScratchError):
    """The OpenML id resolved to a dataset with an unexpected name."""


class OptimizerStateError(BoScratchError):
    """ask/tell protocol misuse (e.g. tell before ask)."""


class SurrogateError(BoScratchError):
    """A surrogate was queried before being fitted, or failed to fit."""
