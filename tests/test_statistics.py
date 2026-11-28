"""Confidence-interval and Wilcoxon math tests."""

from __future__ import annotations

import numpy as np
import pytest

from bo_scratch.evaluation.statistics import confidence_interval, wilcoxon_paired


def test_single_value_has_zero_half_width() -> None:
    mean, half_width = confidence_interval([0.75])
    assert mean == pytest.approx(0.75)
    assert half_width == 0.0


def test_matches_known_t_interval() -> None:
    # For [1..5]: mean 3, s = sqrt(2.5), t_{0.975,4} = 2.7764.
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, half_width = confidence_interval(values, confidence=0.95)
    assert mean == pytest.approx(3.0)
    assert half_width == pytest.approx(2.7764 * np.sqrt(2.5) / np.sqrt(5), rel=1e-3)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        confidence_interval([])


def test_wilcoxon_detects_consistent_difference() -> None:
    values_a = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95]
    values_b = [value - 0.01 for value in values_a]
    unused_statistic, p_value = wilcoxon_paired(values_a, values_b)
    assert p_value < 0.05


def test_wilcoxon_identical_samples_give_p_one() -> None:
    values = [0.5, 0.6, 0.7]
    unused_statistic, p_value = wilcoxon_paired(values, values)
    assert p_value == 1.0
