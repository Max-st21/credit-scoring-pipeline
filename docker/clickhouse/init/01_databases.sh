#!/bin/bash
# Создаёт БД витрины, имя берётся из переменной окружения контейнера
# (то же значение читает src/config.py через CLICKHOUSE_DB).
set -euo pipefail

DB="${CLICKHOUSE_DB:-automl}"
clickhouse-client --query "CREATE DATABASE IF NOT EXISTS \`${DB}\`"
