"""Command-line entry points for every experiment stage."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import roc_auc_score

from bo_scratch.analysis.boundaries import at_bound_parameters, boundary_report
from bo_scratch.analysis.importance import compute_importances
from bo_scratch.config import ExperimentConfig, set_global_seed
from bo_scratch.data.airlines import load_airlines
from bo_scratch.evaluation.statistics import confidence_interval, wilcoxon_paired
from bo_scratch.objective.lightgbm_cv import LightGBMCVObjective
from bo_scratch.optimizers.base import TrialHistory
from bo_scratch.optimizers.optuna_adapter import OptunaOptimizer
from bo_scratch.runner import ABLATION_METHODS, METHOD_NAMES, build_optimizer, run_single
from bo_scratch.space.lightgbm_space import build_lightgbm_space
from bo_scratch.visualization.optuna_plots import save_optuna_figures
from bo_scratch.visualization.plots import (
    plot_best_so_far,
    plot_boundaries,
    plot_importances,
    plot_pairwise,
    plot_projection,
    plot_raw_values,
)

app = typer.Typer(add_completion=False, help="Bayesian optimization from scratch")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONFIG_OPTION = typer.Option("configs/experiment.yaml", "--config", "-c")
LOG_SCALED_PARAMS = {"learning_rate", "num_leaves", "reg_alpha", "reg_lambda"}


def history_path(results_dir: Path, method: str, seed: int) -> Path:
    """Canonical location of one run's trial history."""
    return results_dir / "histories" / f"{method}_seed{seed}.json"


def load_histories(results_dir: Path, methods: tuple[str, ...]) -> dict[str, list[TrialHistory]]:
    """Load all persisted histories grouped by method."""
    grouped: dict[str, list[TrialHistory]] = {}
    for path in sorted((results_dir / "histories").glob("*.json")):
        history = TrialHistory.load(path)
        if history.method in methods:
            grouped.setdefault(history.method, []).append(history)
    return grouped


@app.command()
def download_data(config: str = CONFIG_OPTION) -> None:
    """Fetch OpenML 1169, cache it and build the tuning/holdout split."""
    experiment = ExperimentConfig.from_yaml(config)
    data = load_airlines(
        experiment.data.raw_dir,
        experiment.data.splits_dir,
        experiment.data.n_tuning,
        experiment.data.n_holdout,
        experiment.data.split_seed,
    )
    typer.echo(
        f"tuning={len(data.y_tuning)} holdout={len(data.y_holdout)} "
        f"positives={data.y_tuning.mean():.3f}"
    )


@app.command()
def run(
    config: str = CONFIG_OPTION,
    method: str = typer.Option("all", "--method"),
    seed: int = typer.Option(-1, "--seed", help="-1 = all configured seeds"),
) -> None:
    """Run the optimization grid (method x seed) and save trial histories."""
    experiment = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment.seed)
    data = load_airlines(
        experiment.data.raw_dir,
        experiment.data.splits_dir,
        experiment.data.n_tuning,
        experiment.data.n_holdout,
        experiment.data.split_seed,
    )
    space = build_lightgbm_space()
    methods = [*METHOD_NAMES, *ABLATION_METHODS] if method == "all" else [method]
    seeds = list(experiment.budget.seeds) if seed < 0 else [seed]
    for method_name in methods:
        for run_seed in seeds:
            out_path = history_path(experiment.results_dir, method_name, run_seed)
            if out_path.exists():
                logger.info("Skipping %s seed=%d (exists)", method_name, run_seed)
                continue
            objective = LightGBMCVObjective(
                data.X_tuning,
                data.y_tuning,
                n_folds=experiment.budget.n_folds,
                seed=experiment.data.split_seed,
            )
            start = time.perf_counter()
            history = run_single(method_name, run_seed, space, objective, experiment)
            history.save(out_path)
            typer.echo(
                f"{method_name} seed={run_seed}: best={history.best_record.value:.5f} "
                f"({time.perf_counter() - start:.0f}s, failures={objective.n_failures})"
            )


@app.command()
def optuna_figures(config: str = CONFIG_OPTION, seed: int = typer.Option(0, "--seed")) -> None:
    """Re-run the two Optuna samplers for one seed and save static figures."""
    experiment = ExperimentConfig.from_yaml(config)
    set_global_seed(experiment.seed)
    data = load_airlines(
        experiment.data.raw_dir,
        experiment.data.splits_dir,
        experiment.data.n_tuning,
        experiment.data.n_holdout,
        experiment.data.split_seed,
    )
    space = build_lightgbm_space()
    for method_name in ("optuna_tpe", "optuna_random"):
        objective = LightGBMCVObjective(
            data.X_tuning,
            data.y_tuning,
            n_folds=experiment.budget.n_folds,
            seed=experiment.data.split_seed,
        )
        optimizer = build_optimizer(method_name, space, seed, experiment)
        for unused_step in range(experiment.budget.n_evaluations):
            suggested = optimizer.ask()
            value = objective(suggested)
            optimizer.tell(suggested, value, elapsed_seconds=0.0)
        assert isinstance(optimizer, OptunaOptimizer)  # noqa: S101 - narrowing for mypy
        save_optuna_figures(optimizer.study, experiment.figures_dir, method_name)
        typer.echo(f"Saved Optuna figures for {method_name}")


@app.command()
def analyze(config: str = CONFIG_OPTION) -> None:
    """Best-so-far stats, Wilcoxon tests and hyperparameter importances."""
    experiment = ExperimentConfig.from_yaml(config)
    space = build_lightgbm_space()
    grouped = load_histories(experiment.results_dir, METHOD_NAMES)

    summary_rows = []
    for method_name, histories in sorted(grouped.items()):
        finals = [history.best_record.value for history in histories]
        mean, half_width = confidence_interval(finals)
        summary_rows.append(
            {
                "method": method_name,
                "n_seeds": len(finals),
                "best_cv_auc_mean": mean,
                "best_cv_auc_ci": half_width,
                "best_cv_auc_max": max(finals),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("best_cv_auc_mean", ascending=False)
    experiment.results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(experiment.results_dir / "optimization_summary.csv", index=False)
    typer.echo(summary.to_string(index=False))

    tests = {}
    pairs = [
        ("bo_gp", "random_search"),
        ("bo_rf", "random_search"),
        ("optuna_tpe", "optuna_random"),
        ("bo_gp", "optuna_tpe"),
    ]
    for method_a, method_b in pairs:
        if method_a in grouped and method_b in grouped:
            by_seed_a = {history.seed: history.best_record.value for history in grouped[method_a]}
            by_seed_b = {history.seed: history.best_record.value for history in grouped[method_b]}
            # Pair strictly on seeds both methods ran (bo_rf has fewer seeds).
            common_seeds = sorted(set(by_seed_a) & set(by_seed_b))
            finals_a = [by_seed_a[s] for s in common_seeds]
            finals_b = [by_seed_b[s] for s in common_seeds]
            statistic, p_value = wilcoxon_paired(finals_a, finals_b)
            tests[f"{method_a}_vs_{method_b}"] = {
                "n_seeds": len(common_seeds),
                "statistic": statistic,
                "p_value": p_value,
                "mean_diff": float(np.mean(finals_a) - np.mean(finals_b)),
            }
    with (experiment.results_dir / "wilcoxon_tests.json").open("w", encoding="utf-8") as handle:
        json.dump(tests, handle, indent=2)
    typer.echo(json.dumps(tests, indent=2))

    importances = {}
    for method_name in ("bo_gp", "bo_rf", "random_search", "optuna_tpe", "optuna_random"):
        if method_name in grouped:
            importances[method_name] = compute_importances(space, grouped[method_name])
            payload = {
                "dim_names": list(importances[method_name].dim_names),
                "permutation": importances[method_name].permutation.tolist(),
                "mutual_information": importances[method_name].mutual_information.tolist(),
            }
            with (experiment.results_dir / f"importance_{method_name}.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(payload, handle, indent=2)
            typer.echo(f"{method_name} top-3 dims: {importances[method_name].top(3)}")
    if importances:
        plot_importances(importances, experiment.figures_dir / "importances.png")


@app.command()
def plots(config: str = CONFIG_OPTION) -> None:
    """Generate the convergence, projection and pairwise figures."""
    experiment = ExperimentConfig.from_yaml(config)
    space = build_lightgbm_space()
    grouped = load_histories(experiment.results_dir, METHOD_NAMES)
    plot_best_so_far(grouped, experiment.figures_dir / "best_so_far.png")
    plot_raw_values(grouped, experiment.figures_dir / "raw_values.png")
    # Projections cover every method, including both Optuna samplers (step 8 of
    # the assignment repeats the analysis for them).
    plot_projection(space, grouped, experiment.figures_dir / "projection_pca.png", "pca")
    plot_projection(space, grouped, experiment.figures_dir / "projection_tsne.png", "tsne")
    scratch_methods = {
        name: histories
        for name, histories in grouped.items()
        if name in {"bo_gp", "bo_rf", "random_search"}
    }
    plot_pairwise(
        scratch_methods,
        [("learning_rate", "n_estimators"), ("num_leaves", "min_child_samples")],
        experiment.figures_dir / "pairwise.png",
        log_axes=LOG_SCALED_PARAMS,
    )
    typer.echo(f"Figures written to {experiment.figures_dir}")


@app.command()
def boundaries(config: str = CONFIG_OPTION) -> None:
    """Report where each method's best config sits inside the search bounds (item 16b)."""
    experiment = ExperimentConfig.from_yaml(config)
    space = build_lightgbm_space()
    grouped = load_histories(experiment.results_dir, (*METHOD_NAMES, *ABLATION_METHODS))
    best_configs = {
        method: max((r for h in histories for r in h.records), key=lambda r: r.value).config
        for method, histories in grouped.items()
        if histories
    }
    report = boundary_report(space, best_configs)
    experiment.results_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(experiment.results_dir / "boundary_report.csv", index=False)
    plot_boundaries(report, experiment.figures_dir / "boundaries.png")
    flagged = at_bound_parameters(report)
    typer.echo(
        f"Boundary report -> results/boundary_report.csv; "
        f"parameters at a bound (widen + rerun): {flagged or 'none'}"
    )


@app.command()
def holdout_eval(config: str = CONFIG_OPTION) -> None:
    """Fit each method's best config on the tuning set; evaluate on the holdout."""
    experiment = ExperimentConfig.from_yaml(config)
    data = load_airlines(
        experiment.data.raw_dir,
        experiment.data.splits_dir,
        experiment.data.n_tuning,
        experiment.data.n_holdout,
        experiment.data.split_seed,
    )
    grouped = load_histories(experiment.results_dir, METHOD_NAMES)
    rows = []
    candidates: dict[str, dict[str, Any]] = {
        "lightgbm_default": {},
    }
    for method_name, histories in sorted(grouped.items()):
        best = max((history.best_record for history in histories), key=lambda record: record.value)
        candidates[method_name] = dict(best.config)
    for name, params in candidates.items():
        model = lgb.LGBMClassifier(**params, random_state=experiment.seed, n_jobs=3, verbose=-1)
        model.fit(data.X_tuning, data.y_tuning)
        proba = np.asarray(model.predict_proba(data.X_holdout))[:, 1]
        rows.append(
            {"method": name, "holdout_roc_auc": float(roc_auc_score(data.y_holdout, proba))}
        )
    rows.append(
        {
            "method": "naive_majority",
            "holdout_roc_auc": 0.5,
        }
    )
    frame = pd.DataFrame(rows).sort_values("holdout_roc_auc", ascending=False)
    frame.to_csv(experiment.results_dir / "holdout_results.csv", index=False)
    typer.echo(frame.to_string(index=False))


if __name__ == "__main__":
    app()
