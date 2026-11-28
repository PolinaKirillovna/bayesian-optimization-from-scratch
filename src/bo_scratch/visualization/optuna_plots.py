"""Static Optuna figures via the matplotlib backend (no browser, no kaleido)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the Agg backend must be set before this import
import optuna
from optuna.visualization.matplotlib import (
    plot_contour,
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
)

logger = logging.getLogger(__name__)

FIGURE_DPI = 150
CONTOUR_PARAMS = ["learning_rate", "num_leaves"]
SLICE_PARAMS = ["learning_rate", "num_leaves", "n_estimators", "min_child_samples"]


def save_optuna_figures(study: optuna.study.Study, out_dir: Path, label: str) -> None:
    """Save optimization history, fANOVA importances, contour and slice plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Callable[[], Any]] = {
        f"optuna_history_{label}.png": lambda: plot_optimization_history(study),
        f"optuna_importances_fanova_{label}.png": lambda: plot_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator()
        ),
        f"optuna_contour_{label}.png": lambda: plot_contour(study, params=CONTOUR_PARAMS),
        f"optuna_slice_{label}.png": lambda: plot_slice(study, params=SLICE_PARAMS),
    }
    for filename, builder in figures.items():
        try:
            axes: Any = builder()
            if hasattr(axes, "get_figure"):
                figure = axes.get_figure()
            else:  # plot_contour/plot_slice return an Axes grid
                figure = axes.flatten()[0].get_figure()
            if figure is None:
                continue
            figure.savefig(out_dir / filename, dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close(figure)
        except (ValueError, RuntimeError) as error:
            logger.warning("Skipping %s: %s", filename, error)
