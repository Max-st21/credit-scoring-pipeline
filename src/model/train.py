"""Обучение модели вероятности дефолта (LightGBM) и оценка на отложенном годе.

Запуск:
    python -m src.model.train
    python -m src.model.train --max-train-rows 300000 --no-baseline

Схема валидации — честное разбиение по времени:
    train: issue_year <= 2016, valid: 2017 (выбор порога/early stopping), test: 2018.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, db
from src.model import data, metrics, plots

LGBM_PARAMS = {
    "objective": "binary",
    "metric": ["auc", "average_precision"],
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_cat_threshold": 64,
    "cat_smooth": 10.0,
    "min_data_per_group": 100,
    "num_threads": 0,
    "seed": config.RANDOM_STATE,
    "verbose": -1,
}


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return frame[config.FEATURES], frame[config.TARGET].to_numpy()


def train_lightgbm(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    num_boost_round: int = 1500,
    early_stopping: int = 80,
) -> lgb.Booster:
    x_train, y_train = _xy(train)
    x_valid, y_valid = _xy(valid)
    train_ds = lgb.Dataset(
        x_train,
        label=y_train,
        categorical_feature=config.CATEGORICAL_FEATURES,
        free_raw_data=False,
    )
    valid_ds = lgb.Dataset(x_valid, label=y_valid, reference=train_ds, free_raw_data=False)
    print(
        f"[model] lightgbm: train={len(x_train):,} valid={len(x_valid):,} "
        f"features={x_train.shape[1]}"
    )
    return lgb.train(
        LGBM_PARAMS,
        train_ds,
        num_boost_round=num_boost_round,
        valid_sets=[valid_ds],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=True), lgb.log_evaluation(100)],
    )


def build_baseline() -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                config.NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=True),
                config.CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("prep", pre),
            (
                "clf",
                LogisticRegression(
                    max_iter=300, solver="lbfgs", random_state=config.RANDOM_STATE
                ),
            ),
        ]
    )


def train_baseline(
    train: pd.DataFrame, valid: pd.DataFrame, max_rows: int = 200_000
) -> Pipeline:
    sample = train.sample(n=min(max_rows, len(train)), random_state=config.RANDOM_STATE)
    x_train, y_train = _xy(sample)
    x_valid, y_valid = _xy(valid)
    model = build_baseline()
    print(f"[model] baseline logistic regression: {len(x_train):,} строк")
    model.fit(x_train, y_train)
    prob = model.predict_proba(x_valid)[:, 1]
    auc = metrics.evaluate(y_valid, prob, 0.5)["roc_auc"]
    print(f"[model] baseline valid ROC-AUC = {auc:.4f}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение модели Lending Club")
    parser.add_argument("--max-train-rows", type=int, default=config.MAX_TRAIN_ROWS)
    parser.add_argument("--no-baseline", action="store_true", help="не обучать baseline-модель")
    parser.add_argument("--num-boost-round", type=int, default=1500)
    args = parser.parse_args()

    started = time.time()
    client = db.get_client()
    splits = data.load_splits(client, max_train_rows=args.max_train_rows)
    summary = [
        data.describe(splits["train"], "train"),
        data.describe(splits["valid"], "valid"),
        data.describe(splits["test"], "test"),
    ]
    for row in summary:
        print(
            f"[model] {row['split']}: rows={row['rows']:,} "
            f"default_rate={row['default_rate']:.4f}"
        )

    train, valid, test = splits["train"], splits["valid"], splits["test"]
    x_train, y_train = _xy(train)
    x_valid, y_valid = _xy(valid)
    x_test, y_test = _xy(test)

    booster = train_lightgbm(train, valid, num_boost_round=args.num_boost_round)
    best_iteration = booster.best_iteration or booster.current_iteration()
    print(f"[model] best_iteration = {best_iteration}")

    prob_valid = booster.predict(x_valid, num_iteration=best_iteration)
    threshold, f1_valid = metrics.best_threshold(y_valid, prob_valid)
    print(f"[model] threshold по valid: {threshold:.2f} (F1={f1_valid:.4f})")

    prob_test = booster.predict(x_test, num_iteration=best_iteration)

    results = {
        "valid": metrics.evaluate(y_valid, prob_valid, threshold),
        "test": metrics.evaluate(y_test, prob_test, threshold),
    }
    results["valid"]["ks"] = metrics.ks_statistic(y_valid, prob_valid)
    results["test"]["ks"] = metrics.ks_statistic(y_test, prob_test)
    print(
        f"[model] test ROC-AUC={results['test']['roc_auc']:.4f} "
        f"PR-AUC={results['test']['pr_auc']:.4f} F1={results['test']['f1']:.4f}"
    )

    baseline_model = None
    if not args.no_baseline:
        baseline_model = train_baseline(train, valid)
        prob_base_valid = baseline_model.predict_proba(x_valid)[:, 1]
        threshold_base, _ = metrics.best_threshold(y_valid, prob_base_valid)
        prob_base_test = baseline_model.predict_proba(x_test)[:, 1]
        results["baseline_test"] = metrics.evaluate(y_test, prob_base_test, threshold_base)
        print(f"[model] baseline test ROC-AUC={results['baseline_test']['roc_auc']:.4f}")

    importance = dict(
        sorted(
            zip(config.FEATURES, booster.feature_importance("gain")),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    total_gain = sum(importance.values()) or 1.0
    importance_share = {k: round(float(v) / total_gain, 6) for k, v in importance.items()}

    figures = {
        "roc_curve": plots.roc_curve_plot(
            y_test, prob_test, results["test"]["roc_auc"], config.FIGURES_DIR / "roc_curve.png"
        ),
        "pr_curve": plots.pr_curve_plot(
            y_test, prob_test, results["test"]["pr_auc"], config.FIGURES_DIR / "pr_curve.png"
        ),
        "confusion_matrix": plots.confusion_plot(
            results["test"]["confusion"], config.FIGURES_DIR / "confusion_matrix.png"
        ),
        "feature_importance": plots.importance_plot(
            importance, config.FIGURES_DIR / "feature_importance.png"
        ),
        "probability_hist": plots.probability_hist(
            y_test, prob_test, config.FIGURES_DIR / "probability_hist.png"
        ),
        "calibration": plots.calibration_plot(
            y_test, prob_test, config.FIGURES_DIR / "calibration.png"
        ),
    }

    etl_stats_path = config.ARTIFACTS_DIR / "etl_stats.json"
    if etl_stats_path.exists():
        etl_stats = json.loads(etl_stats_path.read_text(encoding="utf-8"))
        if etl_stats.get("by_year"):
            figures["default_rate_by_year"] = plots.default_rate_by_year_plot(
                etl_stats["by_year"], config.FIGURES_DIR / "default_rate_by_year.png"
            )

    model_path = config.MODELS_DIR / "lgbm_loan_status.txt"
    booster.save_model(str(model_path), num_iteration=best_iteration)
    meta = {
        "model": "LightGBM",
        "params": LGBM_PARAMS,
        "num_boost_round": args.num_boost_round,
        "best_iteration": int(best_iteration),
        "threshold": threshold,
        "features": config.FEATURES,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "categories": {c: list(train[c].cat.categories) for c in config.CATEGORICAL_FEATURES},
        "splits": summary,
        "lightgbm_version": lgb.__version__,
    }
    (config.MODELS_DIR / "lgbm_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if baseline_model is not None:
        joblib.dump(baseline_model, config.MODELS_DIR / "baseline_logreg.joblib")

    (config.REPORTS_DIR / "feature_importance.csv").write_text(
        "feature,gain,gain_share\n"
        + "\n".join(f"{k},{v},{importance_share[k]}" for k, v in importance.items()),
        encoding="utf-8",
    )

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "splits": summary,
        "threshold": threshold,
        "results": results,
        "feature_importance": importance_share,
        "figures": {k: config.rel(v) for k, v in figures.items()},
        "model_path": config.rel(model_path),
        "elapsed_sec": round(time.time() - started, 1),
    }
    report_path = config.REPORTS_DIR / "metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[model] model:   {model_path}")
    print(f"[model] metrics: {report_path}")
    print(f"[model] elapsed: {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
