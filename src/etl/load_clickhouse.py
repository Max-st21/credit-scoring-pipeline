"""Загрузка очищенного Parquet в ClickHouse.

Запуск:
    python -m src.etl.load_clickhouse            # пересоздать таблицу и залить все данные
    python -m src.etl.load_clickhouse --append   # долить в существующую таблицу

Читаем Parquet батчами через pyarrow (память не зависит от объёма датасета),
пишем в ClickHouse пачками через clickhouse-connect.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import pyarrow.dataset as ds

from src import config, db

BATCH_ROWS = config.CH_BATCH_ROWS


def _to_ch_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Приводит батч к типам, которые ожидает схема ClickHouse."""
    frame = frame.loc[:, columns].copy()

    for name in config.NUMERIC_FEATURES:
        series = pd.to_numeric(frame[name], errors="coerce")
        # NaN -> None, чтобы в Nullable(Float64) попал NULL, а не nan.
        frame[name] = series.astype("object").where(series.notna(), None)

    for name in config.CATEGORICAL_FEATURES:
        frame[name] = frame[name].fillna("UNKNOWN").astype(str)

    frame["loan_id"] = frame["loan_id"].astype(str)
    frame["issue_date"] = pd.to_datetime(frame["issue_date"]).dt.date
    frame["issue_year"] = frame["issue_year"].astype("int64")
    frame["issue_month"] = frame["issue_month"].astype("int64")
    frame[config.TARGET] = frame[config.TARGET].astype("int64")
    return frame


def load(drop: bool = True, batch_rows: int = BATCH_ROWS) -> dict:
    columns = db.table_columns()
    client = db.get_client()
    db.ensure_schema(client, drop=drop)

    started = time.time()
    dataset = ds.dataset(str(config.PARQUET_DIR), format="parquet", partitioning="hive")
    scanner = dataset.scanner(columns=columns, batch_size=batch_rows)

    total_rows = 0
    batches = 0
    for arrow_batch in scanner.to_batches():
        frame = _to_ch_frame(arrow_batch.to_pandas(), columns)
        client.insert(config.CH_TABLE, frame, column_names=columns)
        total_rows += len(frame)
        batches += 1
        print(f"[ch] batch {batches}: +{len(frame):,} rows (total {total_rows:,})")

    elapsed = time.time() - started
    server_version = client.command("SELECT version()")
    stored = client.query(
        f"SELECT count() AS rows, sum({config.TARGET}) AS defaults "
        f"FROM {config.CH_DATABASE}.{config.CH_TABLE}"
    ).first_row
    by_year = [
        {"issue_year": row[0], "rows": int(row[1]), "defaults": int(row[2] or 0)}
        for row in client.query(
            f"SELECT issue_year, count() AS rows, sum({config.TARGET}) AS defaults "
            f"FROM {config.CH_DATABASE}.{config.CH_TABLE} "
            "GROUP BY issue_year ORDER BY issue_year"
        ).result_rows
    ]

    stats = {
        "clickhouse_version": server_version,
        "host": f"{config.CH_HOST}:{config.CH_PORT}",
        "database": config.CH_DATABASE,
        "table": config.CH_TABLE,
        "inserted_rows": total_rows,
        "batches": batches,
        "stored_rows": int(stored[0]),
        "stored_defaults": int(stored[1] or 0),
        "elapsed_sec": round(elapsed, 1),
        "rows_per_sec": round(total_rows / elapsed, 1) if elapsed else None,
        "by_year": by_year,
        "parquet_dir": config.rel(config.PARQUET_DIR),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Parquet -> ClickHouse loader")
    parser.add_argument(
        "--append",
        action="store_true",
        help="не удалять существующую таблицу перед загрузкой",
    )
    parser.add_argument("--batch-rows", type=int, default=BATCH_ROWS, help="размер батча")
    args = parser.parse_args()

    stats = load(drop=not args.append, batch_rows=args.batch_rows)

    out = config.ARTIFACTS_DIR / "load_stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    rate = stats["rows_per_sec"] or 0.0
    print(f"[ch] loaded {stats['inserted_rows']:,} rows into "
          f"{stats['database']}.{stats['table']} ({rate:,.1f} rows/s)")
    print(f"[ch] stored rows: {stats['stored_rows']:,}, defaults: {stats['stored_defaults']:,}")
    print(f"[ch] stats: {out}")


if __name__ == "__main__":
    main()
