"""Оркестратор пайплайна: ETL -> ClickHouse -> модель -> отчёт.

Запуск:
    python scripts/run_pipeline.py                 # все шаги
    python scripts/run_pipeline.py --skip-etl      # без пересборки Parquet
    python scripts/run_pipeline.py --only etl      # один шаг (etl|ch|model|report)

Эту же команду вызывает планировщик (Windows Task Scheduler / cron), поэтому
скрипт неинтерактивен и возвращает 0 только при успехе всех шагов.

Каждый шаг запускается отдельным процессом: Spark завершает JVM, а pandas/LightGBM
живут в своём процессе — так шаги не мешают друг другу по памяти.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402  (нужен корень проекта в sys.path)

LOG_DIR = config.ARTIFACTS_DIR / "logs"


def _force_utf8_stdio() -> None:
    """Переводит stdout/stderr на UTF-8.

    Планировщик запускает скрипт с перенаправлением вывода в файл, и тогда
    Python берёт кодировку локали (cp1251 на Windows). Любая кириллическая
    строка из лога Spark валила бы print() с UnicodeEncodeError, роняя весь
    пайплайн из-за логирования. Здесь кодировка фиксируется один раз.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _child_env() -> dict[str, str]:
    """Окружение дочерних шагов: их print тоже должен быть в UTF-8."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _echo(text: str) -> None:
    """print, который не может уронить пайплайн из-за кодировки консоли."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"))


def _decode_line(raw: bytes) -> str:
    """Декодирует строку вывода дочернего процесса.

    Шаги пишут в UTF-8 (PYTHONIOENCODING), но нативные утилиты вроде
    winutils.exe на Windows используют кодировку консоли (cp866), поэтому
    сначала пробуем UTF-8, затем OEM/ANSI, и только потом — замену символов.
    """
    for encoding in ("utf-8", "cp866", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")

STEPS = {
    "etl": [sys.executable, "-m", "src.etl.ingest_spark"],
    "ch": [sys.executable, "-m", "src.etl.load_clickhouse"],
    "model": [sys.executable, "-m", "src.model.train"],
    "report": [sys.executable, str(ROOT / "scripts" / "build_report.py")],
}

# Порядок шагов по умолчанию: отчёт собирается из артефактов предыдущих шагов.
DEFAULT_PLAN = ("etl", "ch", "model", "report")


def run_step(name: str, extra: list[str] | None = None) -> tuple[bool, float]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    cmd = STEPS[name] + (extra or [])
    _echo(f"\n=== {name}: {' '.join(cmd)}")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=_child_env(),
        )
        assert process.stdout is not None
        for raw in process.stdout:
            line = _decode_line(raw).rstrip()
            log.write(line + "\n")
            log.flush()
            _echo(f"[{name}] {line}")
        code = process.wait()
    elapsed = time.time() - started
    status = "OK" if code == 0 else f"FAILED (exit={code})"
    _echo(f"=== {name}: {status} за {elapsed:.1f}s, лог: {log_path}")
    return code == 0, elapsed


def write_last_run(
    plan: list[str],
    results: dict[str, dict[str, object]],
    started_at: datetime,
    elapsed: float,
    exit_code: int,
) -> None:
    """Сохраняет машинно-читаемый итог прогона для планировщика и алертов."""
    payload = {
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(elapsed, 1),
        "exit_code": exit_code,
        "ok": exit_code == 0,
        "plan": plan,
        "steps": results,
    }
    config.LAST_RUN.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(description="Запуск пайплайна проекта")
    parser.add_argument("--skip-etl", action="store_true", help="не пересобирать Parquet")
    parser.add_argument("--skip-ch", action="store_true", help="не переливать данные в ClickHouse")
    parser.add_argument("--append", action="store_true", help="доливать в ClickHouse без пересоздания")
    parser.add_argument("--only", choices=sorted(STEPS), help="выполнить только один шаг")
    args = parser.parse_args()

    if args.only:
        plan = [args.only]
    else:
        plan = [
            s
            for s in DEFAULT_PLAN
            if not (args.skip_etl and s == "etl") and not (args.skip_ch and s == "ch")
        ]

    started = time.time()
    started_at = datetime.now()
    results: dict[str, dict[str, object]] = {}
    for step in plan:
        extra = ["--append"] if (step == "ch" and args.append) else None
        ok, elapsed = run_step(step, extra)
        results[step] = {"ok": ok, "elapsed_sec": round(elapsed, 1)}
        if not ok:
            _echo(f"!!! шаг {step} упал, останавливаюсь")
            break

    total = time.time() - started
    exit_code = 0 if results and all(step["ok"] for step in results.values()) else 1
    write_last_run(plan, results, started_at, total, exit_code)

    _echo("\n=== ИТОГ ===")
    for step, info in results.items():
        _echo(f"  {step}: {'OK' if info['ok'] else 'FAIL'} ({info['elapsed_sec']}s)")
    _echo(f"  всего: {total:.1f}s, код возврата: {exit_code}, итог: {config.LAST_RUN}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
