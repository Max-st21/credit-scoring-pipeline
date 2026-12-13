"""Создание локальной Spark-сессии.

Все параметры (master, память, JDK, Hadoop/winutils) берутся из src/config.py,
чтобы настройки Spark жили в одном месте и переопределялись через .env.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from src import config


def _prepend_path(directory: Path) -> None:
    os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


def _configure_platform_env() -> None:
    """Прописывает JAVA_HOME и (на Windows) HADOOP_HOME с winutils.exe в окружение."""
    if config.SPARK_JAVA_HOME:
        os.environ["JAVA_HOME"] = config.SPARK_JAVA_HOME
        _prepend_path(Path(config.SPARK_JAVA_HOME) / "bin")
    if sys.platform.startswith("win") and config.SPARK_HADOOP_HOME:
        os.environ["HADOOP_HOME"] = config.SPARK_HADOOP_HOME
        _prepend_path(Path(config.SPARK_HADOOP_HOME) / "bin")


def _java_options() -> str:
    """Опции JVM драйвера: UTF-8 для консоли плюс пользовательские добавки."""
    enc = config.SPARK_JAVA_ENCODING
    options = [
        f"-Dfile.encoding={enc}",
        f"-Dsun.stdout.encoding={enc}",
        f"-Dsun.stderr.encoding={enc}",
    ]
    if config.SPARK_EXTRA_JAVA_OPTIONS:
        options.append(config.SPARK_EXTRA_JAVA_OPTIONS)
    return " ".join(options)


def build_spark_session(app_suffix: str = "") -> SparkSession:
    _configure_platform_env()

    builder = (
        SparkSession.builder.appName(f"{config.SPARK_APP_NAME}{app_suffix}")
        .master(config.SPARK_MASTER)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.driver.extraJavaOptions", _java_options())
        .config("spark.sql.shuffle.partitions", str(config.SPARK_SHUFFLE_PARTITIONS))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .config("spark.sql.session.timeZone", config.SPARK_TIMEZONE)
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.host", config.SPARK_DRIVER_HOST)
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(config.SPARK_LOG_LEVEL)
    return spark

