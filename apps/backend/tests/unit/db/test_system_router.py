"""Tests for the "Step 0" system database setup API.

See docs/design/cluster-design.md#cluster-creation-wizard section 4.0.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from llm_d_lens.api.main import app
from llm_d_lens.db import system_router
from llm_d_lens.db.bootstrap_config import DatabaseBootstrapConfig

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_D_BENCH_DATABASE_URL", raising=False)
    monkeypatch.delenv("LLM_D_BENCH_DB_MODE", raising=False)
    monkeypatch.delenv("LLM_D_BENCH_DB_POOL_SIZE", raising=False)
    monkeypatch.delenv("LLM_D_BENCH_DB_MAX_OVERFLOW", raising=False)
    monkeypatch.delenv("LLM_D_BENCH_DB_POOL_TIMEOUT", raising=False)
    monkeypatch.setenv("LLM_D_BENCH_DB_BOOTSTRAP_FILE", str(tmp_path / "db-bootstrap.json"))
    yield
    # The POST handler under test mutates os.environ directly (that is the
    # feature under test); using monkeypatch.delenv here would only get
    # reverted by monkeypatch's own teardown (restoring the leaked value),
    # so pop straight from os.environ instead.
    os.environ.pop("LLM_D_BENCH_DATABASE_URL", None)
    os.environ.pop("LLM_D_BENCH_DB_MODE", None)


def test_status_reports_unconfigured_by_default():
    response = client.get("/api/v1/system/database")
    assert response.status_code == 200
    assert response.json() == {"configured": False, "mode": None, "engine": None, "displayTarget": None}


def test_status_reports_configured_via_env_var(monkeypatch):
    monkeypatch.setenv("LLM_D_BENCH_DATABASE_URL", "postgresql://user:secret@db.example.com:5432/prism")
    monkeypatch.setenv("LLM_D_BENCH_DB_MODE", "external")
    response = client.get("/api/v1/system/database")
    body = response.json()
    assert body["configured"] is True
    assert body["mode"] == "external"
    assert body["displayTarget"] == "db.example.com:5432/prism"
    assert "secret" not in body["displayTarget"]
    assert "user" not in body["displayTarget"]


def test_status_reports_configured_via_bootstrap_file(monkeypatch):
    from llm_d_lens.db import bootstrap_config

    bootstrap_config.save_bootstrap_config(
        DatabaseBootstrapConfig(mode="external", database_url="postgresql://a:b@127.0.0.1:6543/mydb")
    )
    response = client.get("/api/v1/system/database")
    body = response.json()
    assert body["configured"] is True
    assert body["mode"] == "external"
    assert body["displayTarget"] == "127.0.0.1:6543/mydb"


def test_status_reports_embedded_bootstrap_without_display_target():
    from llm_d_lens.db import bootstrap_config

    bootstrap_config.save_bootstrap_config(DatabaseBootstrapConfig(mode="embedded"))
    response = client.get("/api/v1/system/database")
    body = response.json()
    assert body == {"configured": True, "mode": "embedded", "engine": "postgresql", "displayTarget": None}


def test_post_rejects_external_mode_without_url():
    response = client.post("/api/v1/system/database", json={"mode": "external"})
    assert response.status_code == 422


def test_post_rejects_embedded_mode_with_url():
    response = client.post(
        "/api/v1/system/database",
        json={"mode": "embedded", "databaseUrl": "postgresql://a:b@localhost/db"},
    )
    assert response.status_code == 422


def test_post_rejects_embedded_mode_with_non_postgresql_engine():
    response = client.post("/api/v1/system/database", json={"mode": "embedded", "engine": "mysql"})
    assert response.status_code == 422


def test_post_rejects_external_url_without_explicit_port():
    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "databaseUrl": "postgresql://a:b@localhost/mydb"},
    )
    assert response.status_code == 422
    assert "explicit port" in response.json()["detail"]


def test_external_database_url_accepts_unix_socket_without_port():
    from llm_d_lens.db.settings import validate_external_database_url

    validate_external_database_url("postgresql://a:b@/mydb?host=/var/run/postgresql")


def test_post_rejects_engine_mismatched_with_url_scheme():
    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "engine": "mysql", "databaseUrl": "postgresql://a:b@localhost:5432/db"},
    )
    assert response.status_code == 422
    assert "does not match" in response.json()["detail"]


def test_post_external_defaults_engine_to_postgresql_when_omitted(monkeypatch):
    monkeypatch.setattr(system_router, "_probe_external_connection", lambda _url: None)
    monkeypatch.setattr(system_router, "_create_tables", lambda: None)
    monkeypatch.setattr(system_router.db_engine, "configure_engine", lambda _settings: None)

    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "databaseUrl": "postgresql://a:b@localhost:5432/mydb"},
    )
    assert response.status_code == 200
    assert response.json()["engine"] == "postgresql"


def test_post_external_mysql_success_reports_engine(monkeypatch):
    monkeypatch.setattr(system_router, "_probe_external_connection", lambda _url: None)
    monkeypatch.setattr(system_router, "_create_tables", lambda: None)
    monkeypatch.setattr(system_router.db_engine, "configure_engine", lambda _settings: None)

    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "engine": "mysql", "databaseUrl": "mysql://a:b@db.example.com:3306/mydb"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "mysql"
    assert body["displayTarget"] == "db.example.com:3306/mydb"

    status = client.get("/api/v1/system/database").json()
    assert status == {
        "configured": True,
        "mode": "external",
        "engine": "mysql",
        "displayTarget": "db.example.com:3306/mydb",
    }


def test_post_surfaces_connection_probe_failure(monkeypatch):
    def _boom(_url: str) -> None:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(system_router, "_probe_external_connection", _boom)
    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "databaseUrl": "postgresql://a:b@localhost:1/db"},
    )
    assert response.status_code == 422
    assert "connection refused" in response.json()["detail"]


def test_post_external_success_configures_and_persists(monkeypatch):
    monkeypatch.setattr(system_router, "_probe_external_connection", lambda _url: None)
    monkeypatch.setattr(system_router, "_create_tables", lambda: None)
    monkeypatch.setattr(system_router.db_engine, "configure_engine", lambda _settings: None)

    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "databaseUrl": "postgresql://a:b@localhost:5432/mydb"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["configured"] is True
    assert body["mode"] == "external"
    assert body["displayTarget"] == "localhost:5432/mydb"

    saved = system_router.load_bootstrap_config()
    assert saved is not None
    assert saved.mode == "external"
    assert saved.database_url == "postgresql://a:b@localhost:5432/mydb"


def test_post_embedded_success_configures_and_persists(monkeypatch):
    monkeypatch.setattr(system_router, "_create_tables", lambda: None)
    monkeypatch.setattr(system_router.db_engine, "configure_engine", lambda _settings: None)

    response = client.post("/api/v1/system/database", json={"mode": "embedded"})
    assert response.status_code == 200
    body = response.json()
    assert body == {"configured": True, "mode": "embedded", "engine": "postgresql", "displayTarget": None}

    saved = system_router.load_bootstrap_config()
    assert saved is not None
    assert saved.mode == "embedded"
    assert saved.database_url is None


def test_post_migration_failure_returns_409_and_does_not_persist(monkeypatch):
    monkeypatch.setattr(system_router, "_probe_external_connection", lambda _url: None)
    monkeypatch.setattr(system_router.db_engine, "configure_engine", lambda _settings: None)

    def _boom() -> None:
        raise RuntimeError("migration failed")

    monkeypatch.setattr(system_router, "_create_tables", _boom)

    response = client.post(
        "/api/v1/system/database",
        json={"mode": "external", "databaseUrl": "postgresql://a:b@localhost:5432/mydb"},
    )
    assert response.status_code == 409
    assert system_router.load_bootstrap_config() is None


def test_database_settings_pool_defaults_overrides_and_validation(monkeypatch, tmp_path):
    from llm_d_lens.db.settings import DatabaseSettings, DatabaseSettingsError

    monkeypatch.setenv("LLM_D_BENCH_DB_MODE", "embedded")
    monkeypatch.setenv("LLM_D_BENCH_EMBEDDED_DB_DIR", str(tmp_path))
    defaults = DatabaseSettings.from_environment()
    assert defaults.pool_size == 20
    assert defaults.max_overflow == 20
    assert defaults.pool_timeout == 30.0

    monkeypatch.setenv("LLM_D_BENCH_DB_POOL_SIZE", "32")
    monkeypatch.setenv("LLM_D_BENCH_DB_MAX_OVERFLOW", "0")
    monkeypatch.setenv("LLM_D_BENCH_DB_POOL_TIMEOUT", "12.5")
    overridden = DatabaseSettings.from_environment()
    assert overridden.pool_size == 32
    assert overridden.max_overflow == 0
    assert overridden.pool_timeout == 12.5

    for env_key, bad_value in (
        ("LLM_D_BENCH_DB_POOL_SIZE", "0"),
        ("LLM_D_BENCH_DB_POOL_SIZE", "-4"),
        ("LLM_D_BENCH_DB_POOL_SIZE", "not-an-int"),
        ("LLM_D_BENCH_DB_MAX_OVERFLOW", "-1"),
        ("LLM_D_BENCH_DB_MAX_OVERFLOW", "abc"),
        ("LLM_D_BENCH_DB_POOL_TIMEOUT", "0"),
        ("LLM_D_BENCH_DB_POOL_TIMEOUT", "-2.5"),
        ("LLM_D_BENCH_DB_POOL_TIMEOUT", "nan"),
        ("LLM_D_BENCH_DB_POOL_TIMEOUT", "inf"),
        ("LLM_D_BENCH_DB_POOL_TIMEOUT", "bad"),
    ):
        monkeypatch.setenv(env_key, bad_value)
        with pytest.raises(DatabaseSettingsError):
            DatabaseSettings.from_environment()
        monkeypatch.delenv(env_key, raising=False)


def test_build_engine_applies_pool_settings_only_to_non_sqlite(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from sqlalchemy import text
    from sqlalchemy.pool import QueuePool, StaticPool

    from llm_d_lens.db import engine as db_engine
    from llm_d_lens.db.settings import DatabaseSettings

    settings = DatabaseSettings(
        mode="external",
        external_url="postgresql+psycopg://user:pass@127.0.0.1:5432/lens",
        embedded_data_directory=tmp_path,
        pool_size=24,
        max_overflow=12,
        pool_timeout=15.0,
    )
    pg_engine = db_engine.build_engine(settings)
    try:
        assert isinstance(pg_engine.pool, QueuePool)
        assert pg_engine.pool.size() == 24
        assert pg_engine.pool._max_overflow == 12
        assert pg_engine.pool._timeout == 15.0
    finally:
        pg_engine.dispose()

    # In-memory SQLite omits QueuePool kwargs and uses StaticPool + check_same_thread=False.
    monkeypatch.setattr(db_engine, "resolve_database_url", lambda _settings: "sqlite:///:memory:")
    mem_engine = db_engine.build_engine(settings)
    try:
        assert isinstance(mem_engine.pool, StaticPool)
        with mem_engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar() == 1

        def _query_one() -> int | None:
            with mem_engine.connect() as thread_conn:
                return thread_conn.execute(text("SELECT 1")).scalar()

        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(_query_one).result() == 1
    finally:
        mem_engine.dispose()

    # File-backed SQLite omits PostgreSQL QueuePool sizing kwargs (retains SQLAlchemy defaults).
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(db_engine, "resolve_database_url", lambda _settings: f"sqlite:///{db_file}")
    file_engine = db_engine.build_engine(settings)
    try:
        assert file_engine.pool.size() != 24
        assert file_engine.pool._max_overflow != 12
        assert file_engine.pool._timeout != 15.0
    finally:
        file_engine.dispose()


def test_app_shutdown_stops_embedded_postgres_gracefully(monkeypatch):
    import asyncio

    from llm_d_lens.api import main as api_main

    calls: list[str] = []
    monkeypatch.setattr(api_main, "reset_collector", lambda: calls.append("reset_collector"))
    monkeypatch.setattr(api_main, "shutdown_embedded_postgres", lambda: calls.append("shutdown_embedded_postgres"))

    asyncio.run(api_main._auth_shutdown())
    assert calls == ["reset_collector", "shutdown_embedded_postgres"]

    def _fail_shutdown() -> None:
        calls.append("shutdown_failed")
        raise RuntimeError("cleanup error")

    monkeypatch.setattr(api_main, "shutdown_embedded_postgres", _fail_shutdown)
    asyncio.run(api_main._auth_shutdown())
    assert calls == ["reset_collector", "shutdown_embedded_postgres", "reset_collector", "shutdown_failed"]
