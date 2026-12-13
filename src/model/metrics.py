"""Метрики качества бинарного классификатора."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Порог, максимизирующий F1 на валидационной выборке."""
    grid = np.linspace(0.05, 0.95, 91)
    f1_scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
    idx = int(np.argmax(f1_scores))
    return float(grid[idx]), float(f1_scores[idx])


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 6),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 6),
        "confusion": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """KS-статистика (разделение распределений классов) — стандарт в скоринге."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return round(float(np.max(tpr - fpr)), 6)
