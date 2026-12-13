"""Диагностика окружения: версии библиотек, JDK, доступность ClickHouse."""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "pyspark", "clickhouse_connect", "pandas", "numpy", "pyarrow", "polars",
    "sklearn", "lightgbm", "matplotlib", "docx", "openpyxl",
]

print(f"python: {sys.version.split()[0]} ({sys.executable})")
for name in MODULES:
    try:
        module = importlib.import_module(name)
        print(f"OK  {name:<20}{getattr(module, '__version__', 'n/a')}")
    except Exception as exc:
        print(f"ERR {name:<20}{type(exc).__name__}: {exc}")

java_candidates = list((ROOT / "tools").glob("jdk*")) + list((ROOT / "tools").glob("jdk*/bin/java.exe"))
java = os.getenv("JAVA_HOME")
print(f"JAVA_HOME env: {java}")
for candidate in java_candidates:
    print(f"tools candidate: {candidate}")
exe = shutil.which("java")
print(f"java on PATH: {exe}")
for path in [exe, *(str(p / "bin" / "java.exe") for p in (ROOT / "tools").glob("jdk-17*"))]:
    if path and Path(path).exists():
        try:
            out = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=30)
            print(f"{path} -> {(out.stderr or out.stdout).strip().splitlines()[0]}")
        except Exception as exc:
            print(f"{path} -> ERROR {exc}")

try:
    import clickhouse_connect

    client = clickhouse_connect.get_client(host="localhost", port=8123, username="default", password="")
    print("CH ping:", client.command("SELECT 1"))
    print("CH version:", client.command("SELECT version()"))
    print("CH databases:", client.command("SHOW DATABASES"))
except Exception as exc:
    print(f"CH ERROR {type(exc).__name__}: {exc}")
