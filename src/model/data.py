"""Выборка данных для обучения из ClickHouse.

Данные берём из аналитического хранилища (а не из Parquet) — так проверяется
вся цепочка CSV -> Spark -> Parquet -> ClickHouse -> модель.
"""
from __future__ import annotations

import pandas as pd

from src import config

# Разбиение по времени: прошлое -> обучение, 2017 -> валидация, 2018 -> тест.
TRAIN_WHERE = f"issue_year <= {config.TRAIN_LAST_YEAR}"
VALID_WHERE = f"issue_year = {config.VALID_YEAR}"
TEST_WHERE = f"issue_year = {config.TEST_YEAR}"


def _select_list() -> str:
    return ", ".join([f"`{c}`" for c in config.FEATURES] + [f"`{config.TARGET}`"])


def fetch(
    client,
    where: str,
    limit: int | None = None,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Забирает срез данных из ClickHouse в pandas."""
    sql = f"SELECT {_select_list()} FROM {config.CH_DATABASE}.{config.CH_TABLE} WHERE {where}"
    if limit:
        sql += f" ORDER BY rand({seed}) LIMIT {limit}"
    frame = client.query_df(sql)
    for name in config.NUMERIC_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
    frame[config.TARGET] = frame[config.TARGET].astype("int8")
    return frame


def _align_categories(train: pd.DataFrame, *others: pd.DataFrame) -> None:
    """Приводит категориальные колонки всех срезов к единому словарю категорий."""
    for name in config.CATEGORICAL_FEATURES:
        values: set[str] = set(train[name].astype(str))
        for other in others:
            values |= set(other[name].astype(str))
        # + запас на категории, которых не было в исторических данных
        dtype = pd.CategoricalDtype(categories=sorted(values) + ["UNKNOWN"], ordered=False)
        train[name] = train[name].astype(str).astype(dtype)
        for other in others:
            other[name] = other[name].astype(str).astype(dtype)


def load_splits(client, max_train_rows: int | None = None) -> dict[str, pd.DataFrame]:
    max_train_rows = max_train_rows if max_train_rows is not None else config.MAX_TRAIN_ROWS
    train = fetch(client, TRAIN_WHERE, limit=max_train_rows)
    valid = fetch(client, VALID_WHERE)
    test = fetch(client, TEST_WHERE)
    _align_categories(train, valid, test)
    return {"train": train, "valid": valid, "test": test}


def describe(frame: pd.DataFrame, name: str) -> dict:
    defaults = int(frame[config.TARGET].sum())
    return {
        "split": name,
        "rows": int(len(frame)),
        "defaults": defaults,
        "default_rate": round(defaults / len(frame), 6) if len(frame) else None,
    }
