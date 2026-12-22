"""Root pytest configuration.

Gives every test its own isolated, empty database: a file-backed SQLite
engine (WAL journal, real connection pool) freshly created and torn down per
test with all tables in ``llm_d_lens.db.base.Base.metadata`` created before
the test runs. A shared single connection lets one Session's ``ROLLBACK``
discard another Session's flushed-but-uncommitted ``INSERT``, which breaks
tests whose ``TestClient`` lifespan starts background Sessions concurrently;
each test therefore gets a private file-backed database instead of one
in-memory connection.
"""

from __future__ import annotations

import shutil

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.pool import QueuePool


@pytest.fixture(autouse=True)
def _isolated_test_database(tmp_path_factory):
    # Imported lazily so modules that register ORM models (e.g.
    # llm_d_lens.db.models.cluster) are only loaded once pytest actually
    # starts running tests.
    # Default the whole suite to auth-disabled so existing API tests keep
    # working unauthenticated; auth-specific tests override this locally.
    from llm_d_lens.auth.settings import AuthSettings, reset_settings_override, set_settings_for_testing

    set_settings_for_testing(AuthSettings(auth_mode="disabled", allow_unauthenticated=True))

    import llm_d_lens.db.models  # noqa: F401  (registers every table on Base.metadata)
    from llm_d_lens.db import engine as db_engine
    from llm_d_lens.db.base import Base

    db_dir = tmp_path_factory.mktemp("lens-test-db")
    db_path = db_dir / "lens-test.sqlite3"
    test_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=QueuePool,
        isolation_level="SERIALIZABLE",
    )

    @event.listens_for(test_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(test_engine)
    db_engine.reset_engine_for_testing(test_engine)
    try:
        yield
    finally:
        test_engine.dispose()
        shutil.rmtree(db_dir, ignore_errors=True)
        reset_settings_override()
