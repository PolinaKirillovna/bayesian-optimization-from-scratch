"""Matplotlib figures: convergence, explored-space projections, importances."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the Agg backend must be set before this import
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from bo_scratch.analysis.importance import ImportanceResult
from bo_scratch.evaluation.statistics import confidence_interval
from bo_scratch.optimizers.base import TrialHistory
from bo_scratch.space.search_space import SearchSpace

COLOR_CYCLE: tuple[tuple[float, float, float], ...] = plt.get_cmap("tab10").colors  # type: ignore[attr-defined]
FIGURE_SIZE = (8, 5)
FIGURE_DPI = 150
TSNE_PERPLEXITY = 20.0


def save(figure: Figure, out_path: Path) -> None:
    """Tight-layout, save and close."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)


def plot_best_so_far(histories_by_method: dict[str, list[TrialHistory]], out_path: Path) -> None:
    """Best-so-far curves: mean ± 95% CI band across seeds, one line per method."""
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    for color, (method, histories) in zip(
        COLOR_CYCLE, sorted(histories_by_method.items()), strict=False
    ):
        curves = np.array([history.best_so_far for history in histories])
        steps = np.arange(1, curves.shape[1] + 1)
        mean = curves.mean(axis=0)
        half_widths = np.array(
            [confidence_interval(curves[:, step])[1] for step in range(curves.shape[1])]
        )
        axes.plot(steps, mean, label=method, color=color)
        axes.fill_between(steps, mean - half_widths, mean + half_widths, alpha=0.15, color=color)
    axes.set_xlabel("Evaluation")
    axes.set_ylabel("Best CV ROC-AUC so far")
    axes.set_title("Best-so-far objective (mean ± 95% CI over seeds)")
    axes.legend(loc="lower right")
    axes.grid(alpha=0.3)
    save(figure, out_path)


def plot_raw_values(histories_by_method: dict[str, list[TrialHistory]], out_path: Path) -> None:
    """Raw objective value at every step (seed 0 run), per method."""
    figure, axes = plt.subplots(figsize=FIGURE_SIZE)
    for color, (method, histories) in zip(
        COLOR_CYCLE, sorted(histories_by_method.items()), strict=False
    ):
        history = histories[0]
        steps = np.arange(1, len(history.values) + 1)
        axes.scatter(steps, history.values, s=14, alpha=0.6, label=method, color=color)
        axes.plot(steps, history.best_so_far, color=color, linewidth=1.0, alpha=0.8)
    axes.set_xlabel("Evaluation")
    axes.set_ylabel("CV ROC-AUC")
    axes.set_title("Raw objective values (dots) and best-so-far (lines), seed 0")
    axes.legend(loc="lower right")
    axes.grid(alpha=0.3)
    save(figure, out_path)


def plot_projection(
    space: SearchSpace,
    histories_by_method: dict[str, list[TrialHistory]],
    out_path: Path,
    kind: str = "pca",
    seed: int = 0,
) -> None:
    """2D projection (PCA or t-SNE) of encoded configs, colored by objective."""
    methods = sorted(histories_by_method.keys())
    figure, axes_grid = plt.subplots(
        1, len(methods), figsize=(4.2 * len(methods), 4.2), squeeze=False
    )
    for axes, method in zip(axes_grid[0], methods, strict=True):
        records = [record for history in histories_by_method[method] for record in history.records]
        X = np.stack([space.encode(record.config) for record in records])
        values = np.asarray([record.value for record in records])
        if kind == "tsne":
            projector = TSNE(
                n_components=2,
                perplexity=min(TSNE_PERPLEXITY, max(2.0, len(X) / 4)),
                random_state=seed,
                init="pca",
            )
            projected = projector.fit_transform(X)
        else:
            projected = PCA(n_components=2, random_state=seed).fit_transform(X)
        scatter = axes.scatter(
            projected[:, 0], projected[:, 1], c=values, cmap="viridis", s=12, alpha=0.8
        )
        axes.set_title(method)
        axes.set_xticks([])
        axes.set_yticks([])
    figure.colorbar(scatter, ax=axes_grid[0].tolist(), label="CV ROC-AUC", shrink=0.8)
    figure.suptitle(f"Explored configurations, {kind.upper()} projection")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def plot_pairwise(
    histories_by_method: dict[str, list[TrialHistory]],
    parameter_pairs: list[tuple[str, str]],
    out_path: Path,
    log_axes: set[str] | None = None,
) -> None:
    """Scatter of the most important parameter pairs, colored by objective."""
    methods = sorted(histories_by_method.keys())
    log_axes = log_axes or set()
    figure, axes_grid = plt.subplots(
        len(parameter_pairs),
        len(methods),
        figsize=(4.0 * len(methods), 3.4 * len(parameter_pairs)),
        squeeze=False,
    )
    for row, (param_x, param_y) in enumerate(parameter_pairs):
        for column, method in enumerate(methods):
            axes = axes_grid[row][column]
            records = [
                record
                for history in histories_by_method[method]
                for record in history.records
                if param_x in record.config and param_y in record.config
            ]
            x_values = [float(record.config[param_x]) for record in records]
            y_values = [float(record.config[param_y]) for record in records]
            values = [record.value for record in records]
            scatter = axes.scatter(x_values, y_values, c=values, cmap="viridis", s=12, alpha=0.8)
            if param_x in log_axes:
                axes.set_xscale("log")
            if param_y in log_axes:
                axes.set_yscale("log")
            if row == 0:
                axes.set_title(method)
            axes.set_xlabel(param_x)
            axes.set_ylabel(param_y)
    figure.colorbar(
        scatter, ax=[a for row_axes in axes_grid for a in row_axes], label="CV ROC-AUC", shrink=0.6
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def plot_importances(
    results_by_method: dict[str, ImportanceResult], out_path: Path, top_k: int = 10
) -> None:
    """Horizontal bars of permutation importance and mutual information."""
    methods = sorted(results_by_method.keys())
    figure, axes_grid = plt.subplots(
        len(methods), 2, figsize=(11, 3.2 * len(methods)), squeeze=False
    )
    for row, method in enumerate(methods):
        result = results_by_method[method]
        for column, (title, values) in enumerate(
            (
                ("Permutation importance", result.permutation),
                ("Mutual information", result.mutual_information),
            )
        ):
            axes = axes_grid[row][column]
            order = np.argsort(values)[::-1][:top_k][::-1]
            axes.barh(
                [result.dim_names[i] for i in order],
                values[order],
                color=COLOR_CYCLE[row % len(COLOR_CYCLE)],
            )
            axes.set_title(f"{method} — {title}")
            axes.tick_params(labelsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)
