"""Render result tables for README/REPORT/REPORT_RU from the results files.

Reads results/optimization_summary.csv, results/wilcoxon_tests.json and
results/holdout_results.csv and prints ready-to-paste Markdown in English and
Russian, so every document quotes the same numbers from one source.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

METHOD_LABELS = {
    "bo_gp": ("BO from scratch (GP surrogate, EI)", "Байесовская оптимизация (GP-суррогат, EI)"),
    "bo_rf": ("BO from scratch (RF surrogate, EI)", "Байесовская оптимизация (RF-суррогат, EI)"),
    "random_search": ("Random search (ours)", "Случайный поиск (собственный)"),
    "optuna_tpe": ("Optuna TPE", "Optuna TPE"),
    "optuna_random": ("Optuna RandomSampler", "Optuna RandomSampler"),
    "lightgbm_default": ("LightGBM defaults (baseline)", "LightGBM по умолчанию (базовый уровень)"),
    "naive_majority": ("Naive majority baseline", "Наивный базовый уровень (мажоритарный класс)"),
}
PAIR_LABELS = {
    "bo_gp_vs_random_search": ("BO-GP vs random search", "BO-GP против случайного поиска"),
    "bo_rf_vs_random_search": ("BO-RF vs random search", "BO-RF против случайного поиска"),
    "optuna_tpe_vs_optuna_random": ("TPE vs RandomSampler", "TPE против RandomSampler"),
    "bo_gp_vs_optuna_tpe": ("BO-GP vs TPE", "BO-GP против TPE"),
}


def label(key: str, lang: int) -> str:
    """Pick the English (0) or Russian (1) label for a method key."""
    return METHOD_LABELS.get(key, (key, key))[lang]


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Format a Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def summary_table(lang: int, headers: list[str]) -> str:
    """Best-so-far CV ROC-AUC per method, mean ± CI and max over seeds."""
    frame = pd.read_csv(RESULTS_DIR / "optimization_summary.csv")
    rows = [
        [
            label(str(rec["method"]), lang),
            str(int(rec["n_seeds"])),
            f"{rec['best_cv_auc_mean']:.4f} ± {rec['best_cv_auc_ci']:.4f}",
            f"{rec['best_cv_auc_max']:.4f}",
        ]
        for rec in frame.to_dict("records")
    ]
    return table(headers, rows)


def wilcoxon_table(lang: int, headers: list[str]) -> str:
    """Paired Wilcoxon tests on final best values across seeds."""
    with (RESULTS_DIR / "wilcoxon_tests.json").open(encoding="utf-8") as handle:
        tests = json.load(handle)
    rows = [
        [
            PAIR_LABELS.get(pair, (pair, pair))[lang],
            str(res.get("n_seeds", "")),
            f"{res['mean_diff']:+.5f}",
            f"{res['p_value']:.4f}",
        ]
        for pair, res in tests.items()
    ]
    return table(headers, rows)


def holdout_table(lang: int, headers: list[str]) -> str:
    """Holdout ROC-AUC of each method's best configuration plus baselines."""
    frame = pd.read_csv(RESULTS_DIR / "holdout_results.csv")
    rows = [
        [label(str(rec["method"]), lang), f"{rec['holdout_roc_auc']:.4f}"]
        for rec in frame.to_dict("records")
    ]
    return table(headers, rows)


def main() -> None:
    """Print all tables in both languages."""
    print("### Optimization summary (EN)\n")
    print(
        summary_table(0, ["Method", "Seeds", "Best CV ROC-AUC (mean ± 95% CI)", "Best over seeds"])
    )
    print("\n### Wilcoxon (EN)\n")
    print(
        wilcoxon_table(
            0, ["Pair", "n (paired seeds)", "Mean diff (final best)", "p-value (two-sided)"]
        )
    )
    print("\n### Holdout (EN)\n")
    print(holdout_table(0, ["Method", "Holdout ROC-AUC"]))
    print("\n### Optimization summary (RU)\n")
    print(
        summary_table(
            1, ["Метод", "Зёрна", "Лучший CV ROC-AUC (среднее ± 95% ДИ)", "Максимум по зёрнам"]
        )
    )
    print("\n### Wilcoxon (RU)\n")
    print(
        wilcoxon_table(
            1, ["Пара", "n (парных зёрен)", "Средняя разница", "p-значение (двустороннее)"]
        )
    )
    print("\n### Holdout (RU)\n")
    print(holdout_table(1, ["Метод", "ROC-AUC на отложенной выборке"]))


if __name__ == "__main__":
    main()
