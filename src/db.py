"""Подключение к ClickHouse и DDL аналитической таблицы."""
from __future__ import annotations

import time

import clickhouse_connect
from clickhouse_connect.driver.client import Client

from src import config

NUMERIC_TYPE = "Nullable(Float64)"


def table_columns() -> list[str]:
    return ["loan_id", "issue_year", "issue_month", "issue_date", config.TARGET] + config.FEATURES


def ddl(table: str | None = None) -> str:
    table = table or config.CH_TABLE
    cols = [
        "loan_id String",
        "issue_year UInt16",
        "issue_month UInt8",
        "issue_date Date",
        "target UInt8",
    ]
    cols += [f"{c} {NUMERIC_TYPE}" for c in config.NUMERIC_FEATURES]
    cols += [f"`{c}` LowCardinality(String)" for c in config.CATEGORICAL_FEATURES]
    body = ",\n    ".join(cols)
    return (
        f"CREATE TABLE IF NOT EXISTS {config.CH_DATABASE}.{table}\n"
        f"(\n    {body}\n)\n"
        "ENGINE = MergeTree\n"
        "PARTITION BY issue_year\n"
        "ORDER BY (issue_year, cityHash64(loan_id))\n"
        "SETTINGS index_granularity = 8192"
    )


def get_client(
    timeout: int | None = None,
    attempts: int | None = None,
    delay: float | None = None,
) -> Client:
    """Подключается к ClickHouse с ретраями (параметры по умолчанию — из config)."""
    timeout = timeout if timeout is not None else config.CH_SEND_RECEIVE_TIMEOUT
    attempts = attempts if attempts is not None else config.CH_CONNECT_ATTEMPTS
    delay = delay if delay is not None else config.CH_CONNECT_DELAY
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            client = clickhouse_connect.get_client(
                host=config.CH_HOST,
                port=config.CH_PORT,
                username=config.CH_USER,
                password=config.CH_PASSWORD,
                database=config.CH_DATABASE,
                connect_timeout=config.CH_CONNECT_TIMEOUT,
                send_receive_timeout=timeout,
            )
            client.command("SELECT 1")
            return client
        except Exception as exc:  # сервер мог ещё не подняться
            last_error = exc
            time.sleep(delay)
    raise RuntimeError(f"ClickHouse недоступен на {config.CH_URL}: {last_error}")


def ensure_schema(client: Client, drop: bool = False) -> None:
    client.command(f"CREATE DATABASE IF NOT EXISTS {config.CH_DATABASE}")
    if drop:
        client.command(f"DROP TABLE IF EXISTS {config.CH_DATABASE}.{config.CH_TABLE}")
    client.command(ddl())
