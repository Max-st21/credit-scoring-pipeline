"""Единая конфигурация проекта.

Все пути и параметры подключения можно переопределить переменными окружения,
чтобы проект запускался и на другой машине без правки кода.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    """Подхватывает .env из корня проекта, если он есть.

    Приоритет: реальные переменные окружения > .env > дефолты в этом файле.
    python-dotenv не обязателен: если пакета нет, используется простой парсер,
    чтобы конфиг работал и в «голом» окружении, и в контейнере.
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def rel(path: str | Path) -> str:
    """Путь относительно корня проекта — для JSON-артефактов и отчётов.

    Абсолютные пути в артефактах ломают воспроизводимость на другой машине
    и выдают локальное окружение, поэтому всё, что попадает в git
    (`reports/metrics.json`, `artifacts/etl_stats.json`), пишется
    относительно ROOT. Пути вне проекта (переопределённые через env)
    возвращаются как есть.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


DATA_DIR = Path(os.getenv("AUTOML_DATA_DIR", ROOT / "data"))
RAW_CSV = Path(os.getenv("AUTOML_RAW_CSV", DATA_DIR / "loan.csv"))
PROCESSED_DIR = Path(os.getenv("AUTOML_PROCESSED_DIR", DATA_DIR / "processed"))
PARQUET_DIR = PROCESSED_DIR / "loans.parquet"

ARTIFACTS_DIR = Path(os.getenv("AUTOML_ARTIFACTS_DIR", ROOT / "artifacts"))
MODELS_DIR = Path(os.getenv("AUTOML_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("AUTOML_REPORTS_DIR", ROOT / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"

for _p in (PROCESSED_DIR, ARTIFACTS_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --- Имена артефактов: контракт между шагами пайплайна ---------------------
# Сами каталоги берутся из env (выше), поэтому в Docker/CI пути подменяются
# без правки кода — здесь только имена файлов внутри этих каталогов.
ETL_STATS = ARTIFACTS_DIR / "etl_stats.json"
LOAD_STATS = ARTIFACTS_DIR / "load_stats.json"
METRICS_JSON = REPORTS_DIR / "metrics.json"
MODEL_META = MODELS_DIR / "lgbm_meta.json"
REPORT_DOCX = Path(os.getenv("AUTOML_REPORT_DOCX", REPORTS_DIR / "report.docx"))
LAST_RUN = ARTIFACTS_DIR / "last_run.json"

# --- ClickHouse -----------------------------------------------------------
CH_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CH_PORT = int(os.getenv("CLICKHOUSE_PORT", "8123"))
CH_USER = os.getenv("CLICKHOUSE_USER", "default")
CH_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "")
CH_DATABASE = os.getenv("CLICKHOUSE_DB", "automl")
CH_TABLE = os.getenv("CLICKHOUSE_TABLE", "loans")

# Параметры загрузки и подключения (используются src/db.py и load_clickhouse.py).
CH_BATCH_ROWS = int(os.getenv("CLICKHOUSE_BATCH_ROWS", "200000"))
CH_CONNECT_TIMEOUT = int(os.getenv("CLICKHOUSE_CONNECT_TIMEOUT", "10"))
CH_SEND_RECEIVE_TIMEOUT = int(os.getenv("CLICKHOUSE_SEND_RECEIVE_TIMEOUT", "60"))
CH_CONNECT_ATTEMPTS = int(os.getenv("CLICKHOUSE_CONNECT_ATTEMPTS", "20"))
CH_CONNECT_DELAY = float(os.getenv("CLICKHOUSE_CONNECT_DELAY", "1.5"))
CH_URL = f"{CH_HOST}:{CH_PORT}"

# --- Spark ----------------------------------------------------------------
# Spark работает локально (JVM на хосте): отдельный контейнер для него не нужен,
# настройки ниже задают master, память драйвера и пути к JDK/Hadoop.
SPARK_APP_NAME = os.getenv("AUTOML_SPARK_APP_NAME", "lending-club-loan-status")
SPARK_MASTER = os.getenv("AUTOML_SPARK_MASTER", "local[*]")
SPARK_DRIVER_MEMORY = os.getenv("AUTOML_SPARK_DRIVER_MEMORY", "5g")
SPARK_SHUFFLE_PARTITIONS = int(os.getenv("AUTOML_SPARK_SHUFFLE_PARTITIONS", "96"))
SPARK_LOG_LEVEL = os.getenv("AUTOML_SPARK_LOG_LEVEL", "WARN")
SPARK_DRIVER_HOST = os.getenv("AUTOML_SPARK_DRIVER_HOST", "127.0.0.1")
SPARK_TIMEZONE = os.getenv("AUTOML_SPARK_TIMEZONE", "UTC")

# Кодировка JVM. При запуске из планировщика вывод Spark уходит в файл, и JDK 17
# на Windows начинает печатать в cp1251 — кириллица в логах превращается в мусор.
# Опции ниже фиксируют UTF-8 на уровне драйвера; доп. настройки JVM можно
# передать через AUTOML_SPARK_EXTRA_JAVA_OPTIONS.
SPARK_JAVA_ENCODING = os.getenv("AUTOML_SPARK_JAVA_ENCODING", "UTF-8")
SPARK_EXTRA_JAVA_OPTIONS = os.getenv("AUTOML_SPARK_EXTRA_JAVA_OPTIONS", "")

_JAVA_BIN = "java.exe" if os.name == "nt" else "java"


def _find_java_home() -> str | None:
    """JAVA_HOME из окружения либо портативный JDK в tools/ (jdk-17, jdk-*)."""
    env_home = os.getenv("JAVA_HOME")
    if env_home and (Path(env_home) / "bin" / _JAVA_BIN).exists():
        return env_home
    tools = ROOT / "tools"
    if tools.exists():
        candidates = sorted(tools.glob("jdk-17*")) + sorted(tools.glob("jdk*"))
        for candidate in candidates:
            if (candidate / "bin" / _JAVA_BIN).exists():
                return str(candidate)
    return None


def _find_hadoop_home() -> str | None:
    """HADOOP_HOME для Windows: нужен winutils.exe, иначе запись Parquet падает."""
    env_home = os.getenv("HADOOP_HOME")
    candidates = ([env_home] if env_home else []) + [str(ROOT / "tools" / "hadoop")]
    for candidate in candidates:
        if candidate and (Path(candidate) / "bin" / "winutils.exe").exists():
            return candidate
    return None


SPARK_JAVA_HOME = _find_java_home()
SPARK_HADOOP_HOME = _find_hadoop_home() if os.name == "nt" else os.getenv("HADOOP_HOME")

# --- Модель ---------------------------------------------------------------
RANDOM_STATE = int(os.getenv("AUTOML_RANDOM_STATE", "42"))
TRAIN_LAST_YEAR = int(os.getenv("AUTOML_TRAIN_LAST_YEAR", "2016"))
VALID_YEAR = int(os.getenv("AUTOML_VALID_YEAR", "2017"))
TEST_YEAR = int(os.getenv("AUTOML_TEST_YEAR", "2018"))
MAX_TRAIN_ROWS = int(os.getenv("AUTOML_MAX_TRAIN_ROWS", "700000"))

TARGET = "target"

# Признаки, известные на момент выдачи кредита (без утечки пост-фактум данных).
NUMERIC_FEATURES = [
    "loan_amnt",
    "funded_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "credit_hist_months",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "mort_acc",
    "pub_rec_bankruptcies",
    "tax_liens",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "num_actv_rev_tl",
    "num_op_rev_tl",
    "num_rev_tl_bal_gt_0",
    "pct_tl_nvr_dlq",
    "percent_bc_gt_75",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "num_tl_90g_dpd_24m",
    "num_accts_ever_120_pd",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mths_since_recent_inq",
    "all_util",
    "il_util",
]

CATEGORICAL_FEATURES = [
    "grade",
    "sub_grade",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "initial_list_status",
    "application_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Колонки, которые переносим в аналитическое хранилище.
PARQUET_COLUMNS = ["loan_id", "issue_year", "issue_month", "issue_date", TARGET] + FEATURES

# Статусы, которые остаются в бинарной постановке задачи.
TARGET_MAP = {"Fully Paid": 0, "Charged Off": 1}

# --- Чтение CSV (опции Spark reader) --------------------------------------
# multiLine=true нужен, если в файле есть поля с переводами строк (desc, title).
# На больших файлах он отключает разбиение на сплиты и заметно замедляет парсинг,
# поэтому вынесен в конфиг: при отсутствии таких колонок ставьте 0.
SPARK_CSV_MULTILINE = os.getenv("AUTOML_SPARK_CSV_MULTILINE", "1") not in ("0", "false", "False")


def describe() -> dict[str, object]:
    """Эффективные настройки без секретов — удобно смотреть перед запуском."""
    return {
        "paths": {
            "raw_csv": str(RAW_CSV),
            "parquet_dir": str(PARQUET_DIR),
            "artifacts_dir": str(ARTIFACTS_DIR),
            "reports_dir": str(REPORTS_DIR),
        },
        "clickhouse": {
            "url": CH_URL,
            "database": CH_DATABASE,
            "table": CH_TABLE,
            "user": CH_USER,
            "batch_rows": CH_BATCH_ROWS,
            "connect_timeout": CH_CONNECT_TIMEOUT,
            "send_receive_timeout": CH_SEND_RECEIVE_TIMEOUT,
            "connect_attempts": CH_CONNECT_ATTEMPTS,
        },
        "spark": {
            "master": SPARK_MASTER,
            "driver_memory": SPARK_DRIVER_MEMORY,
            "shuffle_partitions": SPARK_SHUFFLE_PARTITIONS,
            "log_level": SPARK_LOG_LEVEL,
            "java_home": SPARK_JAVA_HOME,
            "hadoop_home": SPARK_HADOOP_HOME,
            "java_encoding": SPARK_JAVA_ENCODING,
            "csv_multiline": SPARK_CSV_MULTILINE,
        },
        "model": {
            "random_state": RANDOM_STATE,
            "train_last_year": TRAIN_LAST_YEAR,
            "valid_year": VALID_YEAR,
            "test_year": TEST_YEAR,
            "max_train_rows": MAX_TRAIN_ROWS,
            "features": len(FEATURES),
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(describe(), ensure_ascii=False, indent=2))

