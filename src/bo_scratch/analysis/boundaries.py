"""Hyperparameter boundary analysis (instructor feedback: "check the bounds").

For the best configuration of every optimizer, report where each numeric
hyperparameter falls inside its search range as a normalised position in
[0, 1] (log-aware, reusing the parameter's own encoding). A position within
``margin`` of either end means the optimum is pressed against a bound and the
range should be widened and the search rerun. Categorical parameters have no
"bound" to hit and are reported separately as the chosen category.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import pandas as pd

from bo_scratch.space.parameters import FloatParam, IntParam
from bo_scratch.space.search_space import Config, SearchSpace

logger = logging.getLogger(__name__)

DEFAULT_MARGIN = 0.05


@dataclass(frozen=True)
class BoundaryRow:
    """Where one method's best value for one numeric parameter sits in range."""

    method: str
    parameter: str
    low: float
    high: float
    best_value: float
    position: float
    log_scaled: bool
    at_lower: bool
    at_upper: bool


def numeric_parameters(space: SearchSpace) -> list[FloatParam | IntParam]:
    """Return the space's continuous/integer parameters (bounds apply to these)."""
    return [p for p in space.parameters if isinstance(p, (FloatParam, IntParam))]


def boundary_report(
    space: SearchSpace, best_configs: dict[str, Config], margin: float = DEFAULT_MARGIN
) -> pd.DataFrame:
    """Build the per-method, per-numeric-parameter boundary table.

    Args:
        space: The shared search space.
        best_configs: Method name -> its best configuration.
        margin: A position within ``margin`` of 0 or 1 is flagged as at-bound.

    Returns:
        A tidy frame; empty when no method exposes a numeric parameter.
    """
    rows: list[BoundaryRow] = []
    for method, config in best_configs.items():
        for parameter in numeric_parameters(space):
            if parameter.name not in config:
                continue  # inactive (conditional) parameter for this config
            value = float(config[parameter.name])
            position = float(parameter.encode(value)[0])
            rows.append(
                BoundaryRow(
                    method=method,
                    parameter=parameter.name,
                    low=float(parameter.low),
                    high=float(parameter.high),
                    best_value=value,
                    position=position,
                    log_scaled=parameter.log,
                    at_lower=position <= margin,
                    at_upper=position >= 1.0 - margin,
                )
            )
    frame = pd.DataFrame([asdict(row) for row in rows])
    if not frame.empty:
        flagged = frame[frame["at_lower"] | frame["at_upper"]]
        logger.info("Boundary report: %d rows, %d at a bound", len(frame), len(flagged))
    return frame


def at_bound_parameters(report: pd.DataFrame) -> list[str]:
    """Distinct parameter names whose optimum hits a bound for some method."""
    if report.empty:
        return []
    flagged = report[report["at_lower"] | report["at_upper"]]
    return sorted(set(flagged["parameter"]))
