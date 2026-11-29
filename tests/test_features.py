"""Tests for the explicit time/route feature transformations (brief item 14)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bo_scratch.data.airlines import engineer_features


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Airline": pd.Series(["AA", "UA", "AA"], dtype="category"),
            "AirportFrom": pd.Series(["JFK", "SFO", "JFK"], dtype="category"),
            "AirportTo": pd.Series(["LAX", "JFK", "LAX"], dtype="category"),
            "DayOfWeek": pd.Series([1, 2, 3], dtype="category"),
            "Time": [10, 630, 1430],  # minutes past midnight: 00:10, 10:30, 23:50
        }
    )


def test_engineer_adds_hour_cyclic_and_route() -> None:
    out = engineer_features(make_frame())

    assert list(out["Hour"].astype(int)) == [0, 10, 23]
    assert str(out["Hour"].dtype) == "category"
    assert list(out["Route"]) == ["JFK_LAX", "SFO_JFK", "JFK_LAX"]
    assert str(out["Route"].dtype) == "category"
    # Cyclic encoding: 00:10 and 23:50 are 20 minutes apart on the clock.
    near_midnight = np.hypot(
        out["TimeSin"].iloc[0] - out["TimeSin"].iloc[2],
        out["TimeCos"].iloc[0] - out["TimeCos"].iloc[2],
    )
    across_day = np.hypot(
        out["TimeSin"].iloc[0] - out["TimeSin"].iloc[1],
        out["TimeCos"].iloc[0] - out["TimeCos"].iloc[1],
    )
    assert near_midnight < across_day


def test_engineer_does_not_mutate_input() -> None:
    frame = make_frame()
    engineer_features(frame)
    assert "Hour" not in frame.columns
    assert "Route" not in frame.columns
