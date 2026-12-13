"""Графики для отчёта: ROC/PR, матрица ошибок, важность признаков, распределения."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без GUI: рендер в файл

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src import config  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
BLUE = "#1f77b4"
ORANGE = "#d62728"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def roc_curve_plot(y_true: np.ndarray, y_prob: np.ndarray, auc: float, path: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"ROC-AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="случайный классификатор")
    ax.set_xlabel("Доля ложноположительных (FPR)")
    ax.set_ylabel("Доля истинноположительных (TPR)")
    ax.set_title("ROC-кривая (тест 2018)")
    ax.legend(loc="lower right")
    return _save(fig, path)


def pr_curve_plot(y_true: np.ndarray, y_prob: np.ndarray, pr_auc: float, path: Path) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    base = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(recall, precision, color=ORANGE, lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    ax.axhline(base, ls="--", color="grey", lw=1, label=f"baseline = {base:.3f}")
    ax.set_xlabel("Полнота (recall)")
    ax.set_ylabel("Точность (precision)")
    ax.set_title("Precision-Recall (тест 2018)")
    ax.legend(loc="lower left")
    return _save(fig, path)


def confusion_plot(confusion: dict, path: Path) -> Path:
    matrix = np.array(
        [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]], dtype=float
    )
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(
            col,
            row,
            f"{int(value):,}".replace(",", " "),
            ha="center",
            va="center",
            fontsize=11,
            color="white" if value > matrix.max() / 2 else "black",
        )
    ax.set_xticks([0, 1], ["Fully Paid (0)", "Charged Off (1)"])
    ax.set_yticks([0, 1], ["Fully Paid (0)", "Charged Off (1)"])
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Факт")
    ax.set_title("Матрица ошибок (тест 2018)")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, path)


def importance_plot(importances: dict[str, float], path: Path, top: int = 25) -> Path:
    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top]
    names = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(names) + 1.6))
    ax.barh(names, values, color=BLUE, alpha=0.85)
    ax.set_xlabel("Важность (gain)")
    ax.set_title(f"Топ-{len(names)} признаков по важности")
    return _save(fig, path)


def probability_hist(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    bins = np.linspace(0, 1, 41)
    ax.hist(y_prob[y_true == 0], bins=bins, alpha=0.65, label="Fully Paid (0)", color=BLUE)
    ax.hist(y_prob[y_true == 1], bins=bins, alpha=0.65, label="Charged Off (1)", color=ORANGE)
    ax.set_yscale("log")
    ax.set_xlabel("Предсказанная вероятность дефолта")
    ax.set_ylabel("Число кредитов (log)")
    ax.set_title("Распределение вероятностей по классам (тест 2018)")
    ax.legend()
    return _save(fig, path)


def default_rate_by_year_plot(by_year: list[dict], path: Path) -> Path:
    years = [row["issue_year"] for row in by_year]
    rates = [row["default_rate"] * 100 for row in by_year]
    volumes = [row["rows"] for row in by_year]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(years, rates, marker="o", color=ORANGE, lw=2, label="доля дефолтов, %")
    ax.set_xlabel("Год выдачи кредита")
    ax.set_ylabel("Доля Charged Off, %")
    ax.set_title("Доля дефолтов по годам выдачи")
    ax2 = ax.twinx()
    ax2.bar(years, volumes, alpha=0.18, color=BLUE, label="число кредитов")
    ax2.set_ylabel("Число кредитов")
    ax2.grid(False)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper left")
    ax.set_xticks(years)
    return _save(fig, path)


def calibration_plot(y_true: np.ndarray, y_prob: np.ndarray, path: Path, bins: int = 10) -> Path:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(y_prob, edges) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        mask = idx == b
        if mask.sum() > 0:
            xs.append(float(y_prob[mask].mean()))
            ys.append(float(y_true[mask].mean()))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="идеальная калибровка")
    ax.plot(xs, ys, marker="o", color=BLUE, lw=2, label="модель")
    ax.set_xlabel("Средняя предсказанная вероятность")
    ax.set_ylabel("Фактическая доля дефолтов")
    ax.set_title("Калибровка вероятностей (тест 2018)")
    ax.legend(loc="upper left")
    return _save(fig, path)
