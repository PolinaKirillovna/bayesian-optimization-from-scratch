"""Search-space sampling, encoding and conditional-activation tests."""

from __future__ import annotations

import numpy as np
import pytest

from bo_scratch.errors import SpaceDefinitionError
from bo_scratch.space.lightgbm_space import build_lightgbm_space
from bo_scratch.space.parameters import (
    CategoricalParam,
    Condition,
    FloatParam,
    IntParam,
)
from bo_scratch.space.search_space import SearchSpace


@pytest.fixture(scope="module")
def space() -> SearchSpace:
    return build_lightgbm_space()


def test_sample_respects_conditions(space: SearchSpace) -> None:
    rng = np.random.default_rng(0)
    saw_gbdt = saw_goss = False
    for unused_draw in range(200):
        config = space.sample(rng)
        if config["boosting_type"] == "gbdt":
            saw_gbdt = True
            assert "subsample" in config
            assert "subsample_freq" in config
        else:
            saw_goss = True
            assert "subsample" not in config
            assert "subsample_freq" not in config
    assert saw_gbdt and saw_goss


def test_encode_decode_round_trip_preserves_active_params(space: SearchSpace) -> None:
    rng = np.random.default_rng(1)
    for unused_draw in range(100):
        config = space.sample(rng)
        decoded = space.decode(space.encode(config))
        assert set(decoded) == set(config)
        for name, value in config.items():
            if isinstance(value, float):
                assert decoded[name] == pytest.approx(value, rel=1e-6)
            else:
                assert decoded[name] == value


def test_encoded_vector_has_fixed_dimensionality(space: SearchSpace) -> None:
    rng = np.random.default_rng(2)
    dims = {len(space.encode(space.sample(rng))) for unused_draw in range(50)}
    assert dims == {space.n_dims}


def test_log_params_encode_uniformly() -> None:
    parameter = FloatParam(name="lr", low=1e-3, high=0.3, log=True)
    midpoint = parameter.decode([0.5])
    # Geometric mean of the bounds, not the arithmetic one.
    assert midpoint == pytest.approx((1e-3 * 0.3) ** 0.5, rel=1e-6)


def test_int_param_decode_clamps_and_rounds() -> None:
    parameter = IntParam(name="leaves", low=8, high=256, log=True)
    assert parameter.decode([0.0]) == 8
    assert parameter.decode([1.0]) == 256
    assert isinstance(parameter.decode([0.37]), int)


def test_invalid_definitions_raise() -> None:
    with pytest.raises(SpaceDefinitionError):
        FloatParam(name="bad", low=1.0, high=0.5)
    with pytest.raises(SpaceDefinitionError):
        FloatParam(name="bad", low=0.0, high=1.0, log=True)
    with pytest.raises(SpaceDefinitionError):
        CategoricalParam(name="bad", choices=("only",))
    with pytest.raises(SpaceDefinitionError):
        SearchSpace(
            (
                FloatParam(name="x", low=0, high=1),
                FloatParam(
                    name="y", low=0, high=1, condition=Condition(parent="missing", value="a")
                ),
            )
        )
