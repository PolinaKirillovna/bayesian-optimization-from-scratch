"""Matplotlib figures: convergence, explored-space projections, importances."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # the Agg backend must be set before this import
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from bo_scratch.analysis.importance import ImportanceResult
from bo_scratch.arrays import FloatArray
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


def loading_label(component: FloatArray, dim_names: list[str], top_k: int = 2) -> str:
    """Human-readable top loadings of one PCA component, e.g. 'lr +0.7, depth -0.4'."""
    order = np.argsort(np.abs(component))[::-1][:top_k]
    return ", ".join(f"{dim_names[i]} {component[i]:+.2f}" for i in order)


def plot_projection(
    space: SearchSpace,
    histories_by_method: dict[str, list[TrialHistory]],
    out_path: Path,
    kind: str = "pca",
    seed: int = 0,
) -> None:
    """2D projection (PCA or t-SNE) of explored configs, colored by objective.

    ONE shared scaler and ONE shared projector are fitted on the pooled configs
    of ALL methods (item 16), then each method is drawn in that common space with
    shared axis limits — so the panels are directly comparable (a point at the
    same location means the same configuration in every panel). One-hot
    categorical dimensions (names containing '=') are excluded — a binary axis
    dominates distance structure; ``boosting_type`` is shown as marker shape
    (circle = gbdt, triangle = goss). PCA axes are annotated with their top
    loadings so any claim about the figure can be read off the figure itself.
    """
    methods = sorted(histories_by_method.keys())
    numeric_dims = [i for i, name in enumerate(space.dim_names) if "=" not in name]
    numeric_names = [space.dim_names[i] for i in numeric_dims]
    per_method_records = {
        method: [record for history in histories_by_method[method] for record in history.records]
        for method in methods
    }
    pooled = np.stack(
        [space.encode(record.config) for method in methods for record in per_method_records[method]]
    )[:, numeric_dims]
    counts = [len(per_method_records[method]) for method in methods]

    scaled = StandardScaler().fit_transform(pooled)
    pca: PCA | None = None
    if kind == "tsne":
        projector = TSNE(
            n_components=2,
            perplexity=min(TSNE_PERPLEXITY, max(2.0, len(scaled) / 4)),
            random_state=seed,
            init="pca",
        )
        projected_all = projector.fit_transform(scaled)
    else:
        pca = PCA(n_components=2, random_state=seed)
        projected_all = pca.fit_transform(scaled)

    all_values = np.asarray(
        [record.value for method in methods for record in per_method_records[method]]
    )
    vmin, vmax = float(all_values.min()), float(all_values.max())
    xlim = (float(projected_all[:, 0].min()), float(projected_all[:, 0].max()))
    ylim = (float(projected_all[:, 1].min()), float(projected_all[:, 1].max()))

    figure, axes_grid = plt.subplots(
        1, len(methods), figsize=(4.2 * len(methods), 4.6), squeeze=False
    )
    scatter = None
    offset = 0
    for axes, method, count in zip(axes_grid[0], methods, counts, strict=True):
        records = per_method_records[method]
        projected = projected_all[offset : offset + count]
        offset += count
        values = np.asarray([record.value for record in records])
        is_goss = np.asarray(
            [str(record.config.get("boosting_type", "gbdt")) == "goss" for record in records]
        )
        if pca is not None:
            axes.set_xlabel(f"PC1: {loading_label(pca.components_[0], numeric_names)}", fontsize=7)
            axes.set_ylabel(f"PC2: {loading_label(pca.components_[1], numeric_names)}", fontsize=7)
        for mask, marker, label in ((~is_goss, "o", "gbdt"), (is_goss, "^", "goss")):
            if mask.any():
                scatter = axes.scatter(
                    projected[mask, 0],
                    projected[mask, 1],
                    c=values[mask],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    s=14,
                    alpha=0.8,
                    marker=marker,
                    label=label,
                )
        axes.set_title(method)
        axes.set_xlim(xlim)
        axes.set_ylim(ylim)
        axes.set_xticks([])
        axes.set_yticks([])
        axes.legend(loc="upper right", fontsize=7, title="boosting", title_fontsize=7)
    if scatter is not None:
        figure.colorbar(scatter, ax=axes_grid[0].tolist(), label="CV ROC-AUC", shrink=0.8)
    figure.suptitle(
        f"Explored configurations, shared {kind.upper()} projection "
        "(one projector fitted on all methods; standardized numeric dims)"
    )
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


def plot_boundaries(report: pd.DataFrame, out_path: Path) -> None:
    """Plot each method's best value as a normalised position within every range.

    One row per numeric hyperparameter; the x-axis is the [0, 1] normalised
    (log-aware) position inside the search range. Points in the shaded 5% end
    zones mark optima pressed against a bound (instructor feedback).

    Args:
        report: Frame from :func:`bo_scratch.analysis.boundaries.boundary_report`.
        out_path: Destination PNG path.
    """
    if report.empty:
        return
    parameters = sorted(report["parameter"].unique())
    methods = sorted(report["method"].unique())
    positions = {name: index for index, name in enumerate(parameters)}
    figure, axes = plt.subplots(figsize=(8, 0.5 * len(parameters) + 2))
    axes.axvspan(0.0, 0.05, color="red", alpha=0.08)
    axes.axvspan(0.95, 1.0, color="red", alpha=0.08)
    for color, method in zip(COLOR_CYCLE, methods, strict=False):
        rows = report[report["method"] == method]
        axes.scatter(
            rows["position"],
            [positions[name] for name in rows["parameter"]],
            label=method,
            color=color,
            s=55,
            edgecolor="black",
            linewidth=0.3,
            zorder=3,
        )
    axes.set_yticks(range(len(parameters)))
    axes.set_yticklabels(parameters)
    axes.set_xlim(-0.02, 1.02)
    axes.set_xlabel("Normalised position in search range (0 = low bound, 1 = high bound)")
    axes.set_title("Best hyperparameter values vs search bounds (5% end zones shaded)")
    axes.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    axes.grid(axis="x", alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(figure)
