"""Statistical helpers: t-intervals and the Wilcoxon signed-rank test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from bo_scratch.arrays import FloatArray


def confidence_interval(
    values: FloatArray | list[float] | pd.Series, confidence: float = 0.95
) -> tuple[float, float]:
    """Return (mean, half-width) of a two-sided Student-t interval.

    With a handful of seeds (n <= 30) the t-interval is appropriate; the
    half-width is t_{1-alpha/2, n-1} * s / sqrt(n). For n == 1 it is 0.
    """
    array = np.asarray(values, dtype=np.float64)
    n = len(array)
    if n == 0:
        raise ValueError("Need at least one value")
    mean = float(array.mean())
    if n == 1:
        return mean, 0.0
    standard_error = float(array.std(ddof=1) / np.sqrt(n))
    t_critical = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    return mean, t_critical * standard_error


def wilcoxon_paired(
    values_a: FloatArray | list[float], values_b: FloatArray | list[float]
) -> tuple[float, float]:
    """Wilcoxon signed-rank test on paired samples (same seeds, two methods).

    Returns (statistic, p_value). Appropriate for few paired seeds because it
    makes no normality assumption. Identical pairs raise in scipy; we treat an
    all-zero difference as p = 1.0 (no evidence of a difference).
    """
    differences = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    if np.allclose(differences, 0.0):
        return 0.0, 1.0
    statistic, p_value = stats.wilcoxon(differences)
    return float(statistic), float(p_value)
