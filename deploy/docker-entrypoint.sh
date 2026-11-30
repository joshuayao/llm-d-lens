#!/usr/bin/env bash
set -euo pipefail

# Enforce container storage layout before sourcing hack/storage-env.sh so
# defaults remain pinned under /var/lib/lens even with a non-root $HOME.
export LENS_DATA_DIR="${LENS_DATA_DIR:-/var/lib/lens}"
export LENS_CACHE_DIR="${LENS_CACHE_DIR:-/var/cache/lens}"
export LENS_LOG_DIR="${LENS_LOG_DIR:-/var/log/lens}"

if [[ -f /app/hack/storage-env.sh ]]; then
  # shellcheck disable=SC1091
  source /app/hack/storage-env.sh
fi

export LLM_D_BENCH_DB_BOOTSTRAP_FILE="${LLM_D_BENCH_DB_BOOTSTRAP_FILE:-$LENS_DATA_DIR/db-bootstrap.json}"
export LLM_D_BENCH_EMBEDDED_DB_DIR="${LLM_D_BENCH_EMBEDDED_DB_DIR:-$LENS_DATA_DIR/db/data}"
export PATH="/opt/lens-venv/bin:$PATH"
export PYTHON_BIN="${PYTHON_BIN:-/opt/lens-venv/bin/python}"

# Unset blank optional pass-through variables injected by Compose interpolation
# so downstream Python/CLI libraries treat them as unset rather than empty paths.
for _var in \
  KUBECONFIG \
  SSL_CERT_FILE \
  REQUESTS_CA_BUNDLE \
  NODE_EXTRA_CA_CERTS \
  TLS_CA_FILE \
  TLS_CERT_FILE \
  TLS_KEY_FILE \
  HTTP_PROXY \
  HTTPS_PROXY \
  NO_PROXY \
  http_proxy \
  https_proxy \
  no_proxy \
  LENS_PUBLIC_HOST \
  LENS_DB_HOST \
  LENS_DB_PORT \
  LENS_MODEL_GATEWAY_AUTHZ_TLS_INSECURE \
  LENS_KUBECONFIG_EGRESS_ALLOWLIST \
  LLM_D_BENCH_DATABASE_URL \
  LLM_D_BENCH_DB_MODE; do
  if [[ -z "${!_var:-}" ]]; then
    unset "$_var"
  fi
done
unset _var

# Configure TLS paths when HTTPS is enabled (or certs are mounted by default).
if [[ "${ENABLE_HTTPS:-}" == "0" ]]; then
  unset TLS_CERT_FILE TLS_KEY_FILE
elif [[ "${ENABLE_HTTPS:-}" == "1" ]]; then
  export TLS_CERT_FILE="${TLS_CERT_FILE:-/etc/lens/certs/prism.crt}"
  export TLS_KEY_FILE="${TLS_KEY_FILE:-/etc/lens/certs/prism.key}"
elif [[ -s /etc/lens/certs/prism.crt && -s /etc/lens/certs/prism.key ]]; then
  export TLS_CERT_FILE="${TLS_CERT_FILE:-/etc/lens/certs/prism.crt}"
  export TLS_KEY_FILE="${TLS_KEY_FILE:-/etc/lens/certs/prism.key}"
fi

# Allow one-shot helper commands (e.g. lens CLI, cert generation, alembic) to
# run with the container storage and venv environment without starting uvicorn.
if [[ "$#" -gt 0 ]]; then
  exec "$@"
fi

mkdir -p "$LENS_DATA_DIR" "$LENS_CACHE_DIR" "$LENS_LOG_DIR" "$LENS_SCRATCH_DIR" "$LENS_RUNTIME_DIR" 2>/dev/null || true

if [[ "${ENABLE_HTTPS:-}" == "1" ]]; then
  if [[ ! -r "${TLS_CERT_FILE}" || ! -r "${TLS_KEY_FILE}" ]]; then
    echo "[lens] ERROR: ENABLE_HTTPS=1 but TLS certificate/key are missing or unreadable (${TLS_CERT_FILE}, ${TLS_KEY_FILE})." >&2
    exit 1
  fi
fi

# Warn in dev mode if bind-mounted Python manifests drifted from the image build.
if [[ "${BACKEND_RELOAD:-0}" == "1" || "${LENS_INSTALL_MODE:-}" == "dev" ]]; then
  if [[ -f /opt/lens-python-deps.sha256 ]] && ! sha256sum -c --status /opt/lens-python-deps.sha256 2>/dev/null; then
    echo "[lens] WARNING: Manifest changed (apps/backend/pyproject.toml or apps/lens/pyproject.toml) -- run 'lensctl rebuild backend' to refresh container dependencies." >&2
  fi
fi

default_db_port() {
  case "${1:-postgresql}" in
    postgresql) echo "5432" ;;
    mysql) echo "3306" ;;
    oracle) echo "1521" ;;
    mssql) echo "1433" ;;
    *) echo "5432" ;;
  esac
}

wait_for_db_tcp() {
  local host="$1"
  local port="$2"
  local timeout_s="${3:-30}"
  "$PYTHON_BIN" - "$host" "$port" "$timeout_s" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
port = int(sys.argv[2])
deadline = time.monotonic() + int(sys.argv[3])
last_err = None
while time.monotonic() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2):
            sys.exit(0)
    except OSError as exc:
        last_err = exc
        time.sleep(1)

print(f"[lens] ERROR: Timed out waiting for database TCP {host}:{port}: {last_err}", file=sys.stderr)
sys.exit(1)
PY
}

run_alembic() {
  (cd /app/apps/backend && /opt/lens-venv/bin/alembic -c alembic.ini "$@")
}

db_has_alembic_version() {
  "$PYTHON_BIN" - <<'PY'
import sys
from sqlalchemy import inspect
from llm_d_lens.db import engine as db_engine
from llm_d_lens.db.settings import DatabaseSettings, shutdown_embedded_postgres

settings = DatabaseSettings.from_environment()
eng = db_engine.build_engine(settings)
try:
    has_table = inspect(eng).has_table("alembic_version")
finally:
    eng.dispose()
    shutdown_embedded_postgres()

sys.exit(0 if has_table else 1)
PY
}

sync_alembic_after_bootstrap() {
  if ! db_has_alembic_version; then
    run_alembic stamp head
  elif [[ "${LENS_AUTO_MIGRATE:-0}" == "1" ]]; then
    run_alembic upgrade head
  fi
}

bootstrap_file="$LLM_D_BENCH_DB_BOOTSTRAP_FILE"
db_engine_name="${LENS_DB_ENGINE:-postgresql}"

if [[ -n "${LENS_DB_HOST:-}" && "$db_engine_name" != "postgresql" ]]; then
  echo "[lens] Note: PostgreSQL is the fully verified database dialect; '$db_engine_name' is experimental and requires the matching driver extra." >&2
fi

if [[ -n "${LLM_D_BENCH_DATABASE_URL:-}" ]]; then
  # Power-user direct DSN override: inspect database state before deciding
  # between initial schema creation + stamp vs migration upgrade.
  db_state="$("$PYTHON_BIN" - <<'PY'
from sqlalchemy import inspect
from llm_d_lens.db import engine as db_engine
from llm_d_lens.db.settings import DatabaseSettings

settings = DatabaseSettings.from_environment()
eng = db_engine.build_engine(settings)
try:
    tables = set(inspect(eng).get_table_names())
finally:
    eng.dispose()

if not tables:
    print("empty")
elif "alembic_version" in tables:
    print("migrated")
else:
    print("untracked")
PY
)"
  if [[ "$db_state" == "empty" ]]; then
    "$PYTHON_BIN" - <<'PY'
import llm_d_lens.db.models  # noqa: F401
from llm_d_lens.db import engine as db_engine
from llm_d_lens.db.base import Base
from llm_d_lens.db.settings import DatabaseSettings

settings = DatabaseSettings.from_environment()
eng = db_engine.build_engine(settings)
try:
    Base.metadata.create_all(eng)
finally:
    eng.dispose()
PY
    run_alembic stamp head
  elif [[ "${LENS_AUTO_MIGRATE:-0}" == "1" ]]; then
    run_alembic upgrade head
  fi
elif [[ ! -f "$bootstrap_file" ]]; then
  # First-time bootstrap-managed initialization: never export
  # LLM_D_BENCH_DATABASE_URL or LLM_D_BENCH_DB_MODE into the runtime env.
  if [[ -n "${LENS_DB_HOST:-}" ]]; then
    wait_port="${LENS_DB_PORT:-$(default_db_port "$db_engine_name")}"
    wait_for_db_tcp "$LENS_DB_HOST" "$wait_port" "${LENS_DB_WAIT_TIMEOUT:-30}"

    # Invoke bootstrap_cli.main in-process under umask 077 with --opt=val so
    # LENS_DB_PASSWORD never appears on argv, db-bootstrap.json is never 0644,
    # and leading-dash values cannot confuse argparse.
    (
      umask 077
      LENS_DB_PORT="$wait_port" "$PYTHON_BIN" - <<'PY'
import os
from llm_d_lens.db.bootstrap_cli import main

argv = [
    "--mode=external",
    f"--engine={os.environ.get('LENS_DB_ENGINE') or 'postgresql'}",
    f"--host={os.environ['LENS_DB_HOST']}",
    f"--port={os.environ['LENS_DB_PORT']}",
    f"--dbname={os.environ.get('LENS_DB_NAME') or 'lens'}",
    f"--username={os.environ.get('LENS_DB_USER') or 'lens'}",
    f"--password={os.environ.get('LENS_DB_PASSWORD') or ''}",
]
raise SystemExit(main(argv))
PY
    )
    chmod 0600 "$bootstrap_file"
    sync_alembic_after_bootstrap
  else
    # Standalone docker run fallback (neither LENS_DB_HOST nor LLM_D_BENCH_DATABASE_URL).
    if ! "$PYTHON_BIN" -c 'import pgserver' >/dev/null 2>&1; then
      echo "[lens] ERROR: Standalone embedded PostgreSQL (pgserver) is not available on $(uname -m)." >&2
      echo "[lens] Use Docker Compose with the 'bundled-db' profile (postgres:16-alpine), or set LENS_DB_HOST / LLM_D_BENCH_DATABASE_URL." >&2
      exit 1
    fi

    (
      umask 077
      "$PYTHON_BIN" - <<'PY'
import os
from llm_d_lens.db.bootstrap_cli import main
from llm_d_lens.db.settings import shutdown_embedded_postgres

argv = ["--mode=embedded"]
embedded_pw = os.environ.get("DB_EMBEDDED_PASSWORD") or ""
if embedded_pw:
    argv.append(f"--embedded-password={embedded_pw}")
try:
    raise SystemExit(main(argv))
finally:
    shutdown_embedded_postgres()
PY
    )
    chmod 0600 "$bootstrap_file"
    sync_alembic_after_bootstrap
  fi
else
  chmod 0600 "$bootstrap_file" 2>/dev/null || true
  if [[ "${LENS_AUTO_MIGRATE:-0}" == "1" ]]; then
    if [[ -n "${LENS_DB_HOST:-}" ]]; then
      wait_port="${LENS_DB_PORT:-$(default_db_port "$db_engine_name")}"
      wait_for_db_tcp "$LENS_DB_HOST" "$wait_port" "${LENS_DB_WAIT_TIMEOUT:-30}"
    fi
    run_alembic upgrade head
  fi
fi

unset LENS_DB_PASSWORD DB_EMBEDDED_PASSWORD
exec bash /app/hack/run-backend.sh
