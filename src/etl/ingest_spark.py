"""Spark-ETL: сырой CSV Lending Club -> очищенный Parquet, партиционированный по году выдачи.

Запуск:
    python -m src.etl.ingest_spark
"""
from __future__ import annotations

import json
import time

from pyspark.sql import DataFrame, functions as F

from src import config
from src.etl.spark_session import build_spark_session

MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

# Признаки, которых нет в сыром CSV: они вычисляются из term / emp_length / earliest_cr_line.
DERIVED_FEATURES = {"term_months", "emp_length_years", "credit_hist_months"}

READ_COLUMNS = sorted(
    set(
        ["id", "issue_d", "loan_status", "term", "emp_length", "earliest_cr_line"]
        + [c for c in config.NUMERIC_FEATURES if c not in DERIVED_FEATURES]
        + config.CATEGORICAL_FEATURES
    )
)


def _month_map():
    pairs = []
    for name, num in MONTHS.items():
        pairs.extend([F.lit(name), F.lit(num)])
    return F.create_map(*pairs)


def _parse_month_year(date_col: str) -> tuple[F.Column, F.Column]:
    parts = F.split(F.trim(F.col(date_col)), "-")
    month = F.element_at(_month_map(), F.upper(F.substring(parts[0], 1, 3))).cast("int")
    year = parts[1].cast("int")
    return month, year


def clean_frame(raw: DataFrame) -> DataFrame:
    df = raw

    numeric_cols = [c for c in config.NUMERIC_FEATURES if c in READ_COLUMNS]
    for col_name in numeric_cols:
        df = df.withColumn(col_name, F.col(col_name).cast("double"))

    df = (
        df.withColumn("term_months", F.regexp_extract(F.col("term"), r"(\d+)", 1).cast("double"))
        .withColumn(
            "emp_length_years",
            F.when(F.lower(F.col("emp_length")).contains("< 1"), F.lit(0.0))
            .when(F.col("emp_length").contains("10+"), F.lit(10.0))
            .otherwise(F.regexp_extract(F.col("emp_length"), r"(\d+)", 1).cast("double")),
        )
    )

    issue_month, issue_year = _parse_month_year("issue_d")
    df = (
        df.withColumn("issue_month", issue_month)
        .withColumn("issue_year", issue_year)
        .withColumn("issue_date", F.make_date(F.col("issue_year"), F.col("issue_month"), F.lit(1)))
    )

    cr_month, cr_year = _parse_month_year("earliest_cr_line")
    df = df.withColumn("earliest_cr_date", F.make_date(cr_year, cr_month, F.lit(1)))
    df = df.withColumn(
        "credit_hist_months",
        F.when(
            F.col("earliest_cr_date").isNotNull(),
            F.months_between(F.col("issue_date"), F.col("earliest_cr_date")).cast("double"),
        ),
    )

    df = (
        df.withColumn("loan_id", F.coalesce(F.col("id"), F.monotonically_increasing_id().cast("string")))
        .withColumn("grade", F.upper(F.trim(F.col("grade"))))
        .withColumn("sub_grade", F.upper(F.trim(F.col("sub_grade"))))
        .withColumn("home_ownership", F.upper(F.trim(F.col("home_ownership"))))
        .withColumn("verification_status", F.lower(F.trim(F.col("verification_status"))))
        .withColumn("purpose", F.lower(F.trim(F.col("purpose"))))
        .withColumn("addr_state", F.upper(F.trim(F.col("addr_state"))))
        .withColumn("initial_list_status", F.upper(F.trim(F.col("initial_list_status"))))
        .withColumn("application_type", F.lower(F.trim(F.col("application_type"))))
        .withColumn(
            "target",
            F.when(F.col("loan_status") == "Fully Paid", F.lit(0))
            .when(F.col("loan_status") == "Charged Off", F.lit(1)),
        )
    )

    for cat in config.CATEGORICAL_FEATURES:
        df = df.withColumn(cat, F.coalesce(F.col(cat), F.lit("UNKNOWN")))

    return df.select(*[F.col(c) for c in config.PARQUET_COLUMNS])


def main() -> None:
    started = time.time()
    spark = build_spark_session("-etl")
    print(f"[etl] source: {config.RAW_CSV}")

    raw = (
        spark.read.option("header", "true")
        .option("sep", ",")
        .option("quote", '"')
        .option("escape", '"')
        .option("multiLine", "true" if config.SPARK_CSV_MULTILINE else "false")
        .option("mode", "PERMISSIVE")
        .option("inferSchema", "false")
        .option("enforceSchema", "false")
        .option("ignoreLeadingWhiteSpace", "true")
        .option("ignoreTrailingWhiteSpace", "true")
        .csv(str(config.RAW_CSV))
        .select(*READ_COLUMNS)
    )

    status_table = [
        {"loan_status": r["loan_status"], "count": r["count"]}
        for r in raw.groupBy("loan_status").count().orderBy(F.desc("count")).collect()
    ]
    print(f"[etl] raw statuses: {len(status_table)} unique")

    cleaned = (
        clean_frame(raw)
        .filter(F.col("target").isNotNull())
        .filter(F.col("issue_year").between(2007, 2018))
        .filter(F.coalesce(F.col("loan_amnt"), F.lit(0)) > 0)
        .cache()
    )
    total = cleaned.count()
    print(f"[etl] rows after filtering: {total:,}")

    null_exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in config.FEATURES]
    null_row = cleaned.agg(*null_exprs).first()
    null_rates = {
        c: (round(int(null_row[c]) / total, 6) if total and null_row[c] is not None else None)
        for c in config.FEATURES
    }

    by_year = [
        {
            "issue_year": r["issue_year"],
            "rows": r["rows"],
            "defaults": int(r["defaults"]),
            "default_rate": round(r["defaults"] / r["rows"], 6),
        }
        for r in cleaned.groupBy("issue_year")
        .agg(F.count(F.lit(1)).alias("rows"), F.sum("target").alias("defaults"))
        .orderBy("issue_year")
        .collect()
    ]
    defaults = int(cleaned.agg(F.sum("target")).first()[0])

    stats = {
        "raw_status_counts": status_table,
        "rows_model": total,
        "defaults": defaults,
        "default_rate": round(defaults / total, 6),
        "by_year": by_year,
        "null_rates": null_rates,
        "source_csv": config.rel(config.RAW_CSV),
        "parquet_dir": config.rel(config.PARQUET_DIR),
    }

    (
        cleaned.write.mode("overwrite")
        .option("compression", "snappy")
        .partitionBy("issue_year")
        .parquet(str(config.PARQUET_DIR))
    )

    out = config.ARTIFACTS_DIR / "etl_stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[etl] parquet: {config.PARQUET_DIR}")
    print(f"[etl] stats:   {out}")
    print(f"[etl] elapsed: {time.time() - started:.1f}s")
    spark.stop()


if __name__ == "__main__":
    main()

