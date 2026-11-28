"""OpenML 1169 (airlines): download, cache, and tuning/holdout split.

The full dataset has 539,383 rows. Tuning every configuration on it would be
hours per evaluation on CPU, so optimisation runs on a stratified subsample
(default 60,000 rows) and the winner of each method is finally checked on a
disjoint stratified holdout (default 100,000 rows). Airline and airport codes
are kept as pandas ``category`` columns — LightGBM handles them natively.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

from bo_scratch.arrays import IntArray
from bo_scratch.errors import DatasetMismatchError

logger = logging.getLogger(__name__)

OPENML_ID = 1169
EXPECTED_NAME = "airlines"
CATEGORICAL_COLUMNS = ("Airline", "AirportFrom", "AirportTo", "DayOfWeek")


@dataclass(frozen=True)
class AirlinesData:
    """Tuning and holdout partitions of the airlines dataset."""

    X_tuning: pd.DataFrame
    y_tuning: pd.Series
    X_holdout: pd.DataFrame
    y_holdout: pd.Series


def fetch_full_frame(raw_dir: Path) -> pd.DataFrame:
    """Download (or load cached) full airlines table with a 'target' column."""
    cache_path = raw_dir / f"openml_{OPENML_ID}.parquet"
    if cache_path.exists():
        logger.info("Loading cached dataset from %s", cache_path)
        return pd.read_parquet(cache_path)
    logger.info("Downloading OpenML dataset %d", OPENML_ID)
    dataset = openml.datasets.get_dataset(OPENML_ID, download_data=True, download_qualities=False)
    if EXPECTED_NAME not in dataset.name.lower():
        raise DatasetMismatchError(
            f"OpenML id {OPENML_ID} resolved to {dataset.name!r}, expected {EXPECTED_NAME!r}"
        )
    features, target, unused_mask, unused_names = dataset.get_data(
        target=dataset.default_target_attribute, dataset_format="dataframe"
    )
    if not isinstance(features, pd.DataFrame):
        raise DatasetMismatchError("OpenML did not return a dataframe payload")
    frame = features.copy()
    for column in CATEGORICAL_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype("category")
    frame["target"] = pd.Series(target).astype("category").cat.codes
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path)
    logger.info("Cached %d rows to %s", len(frame), cache_path)
    return frame


def make_or_load_indices(
    y: pd.Series, n_tuning: int, n_holdout: int, seed: int, splits_dir: Path
) -> tuple[IntArray, IntArray]:
    """Create (or reload) disjoint stratified tuning and holdout row indices."""
    path = splits_dir / f"split_tuning{n_tuning}_holdout{n_holdout}_seed{seed}.json"
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        return (
            np.asarray(payload["tuning"], dtype=np.int64),
            np.asarray(payload["holdout"], dtype=np.int64),
        )
    all_indices = np.arange(len(y))
    tuning_idx, rest_idx = train_test_split(
        all_indices, train_size=n_tuning, stratify=y, random_state=seed
    )
    holdout_idx, unused_remainder = train_test_split(
        rest_idx, train_size=n_holdout, stratify=y.iloc[rest_idx], random_state=seed
    )
    splits_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"tuning": sorted(tuning_idx.tolist()), "holdout": sorted(holdout_idx.tolist())}, handle
        )
    logger.info("Created split: tuning=%d holdout=%d (%s)", n_tuning, n_holdout, path)
    return np.sort(tuning_idx), np.sort(holdout_idx)


def load_airlines(
    raw_dir: Path, splits_dir: Path, n_tuning: int, n_holdout: int, seed: int
) -> AirlinesData:
    """Load the dataset and return the tuning/holdout partitions."""
    frame = fetch_full_frame(raw_dir)
    y = frame["target"].astype(int)
    X = frame.drop(columns=["target"])
    tuning_idx, holdout_idx = make_or_load_indices(y, n_tuning, n_holdout, seed, splits_dir)
    return AirlinesData(
        X_tuning=X.iloc[tuning_idx].reset_index(drop=True),
        y_tuning=y.iloc[tuning_idx].reset_index(drop=True),
        X_holdout=X.iloc[holdout_idx].reset_index(drop=True),
        y_holdout=y.iloc[holdout_idx].reset_index(drop=True),
    )
