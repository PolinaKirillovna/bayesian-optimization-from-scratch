"""Tests for hyperparameter boundary analysis (instructor feedback)."""

from __future__ import annotations

from bo_scratch.analysis.boundaries import at_bound_parameters, boundary_report
from bo_scratch.space.parameters import CategoricalParam, FloatParam, IntParam
from bo_scratch.space.search_space import SearchSpace


def make_space() -> SearchSpace:
    return SearchSpace(
        (
            CategoricalParam(name="kind", choices=("a", "b")),
            FloatParam(name="lr", low=1e-3, high=1.0, log=True),
            IntParam(name="trees", low=50, high=400, log=True),
        )
    )


def test_boundary_report_flags_values_near_bounds() -> None:
    space = make_space()
    best = {
        "bo_gp": {"kind": "a", "lr": 0.9999, "trees": 200},  # lr pressed against the high bound
        "random": {"kind": "b", "lr": 0.03, "trees": 51},  # trees pressed against the low bound
    }

    report = boundary_report(space, best, margin=0.05)

    assert set(report["parameter"]) == {"lr", "trees"}  # categoricals excluded
    gp_lr = report[(report["method"] == "bo_gp") & (report["parameter"] == "lr")].iloc[0]
    assert gp_lr["at_upper"]
    assert not gp_lr["at_lower"]
    rand_trees = report[(report["method"] == "random") & (report["parameter"] == "trees")].iloc[0]
    assert rand_trees["at_lower"]
    assert set(at_bound_parameters(report)) == {"lr", "trees"}


def test_boundary_position_is_log_aware() -> None:
    space = make_space()
    # geometric midpoint of [1e-3, 1] is ~0.0316 -> position ~0.5 on a log axis.
    report = boundary_report(space, {"m": {"kind": "a", "lr": 0.0316, "trees": 140}})
    lr_position = report[report["parameter"] == "lr"].iloc[0]["position"]
    assert 0.45 < lr_position < 0.55
