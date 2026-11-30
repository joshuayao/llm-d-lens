"""SQLAlchemy Engine/Session construction.

Per docs/design/database-design.md#data-access-architecture section 6.7: a
single process-wide Engine + sessionmaker, explicit ``READ COMMITTED``
isolation (so nobody accidentally relies on a dialect's implicit default),
short-lived Sessions per DAO call (no long-held sessions), and a
SQLite compatibility shim (foreign keys + ``version_id`` optimistic locking
both need real per-row locking/constraint semantics that SQLite only gives
you with these pragmas) used exclusively by the test suite.
"""

from __future__ import annotations

import threading
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from llm_d_lens.db.settings import DatabaseSettings, resolve_database_url

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None
_epoch_lock = threading.Lock()
_model_authz_epoch = 0
_token_touch_reset_epoch = 0


def model_authz_epoch() -> int:
    """Return the current process-local model-authz cache invalidation epoch."""
    with _epoch_lock:
        return _model_authz_epoch


def invalidate_model_authz_cache() -> int:
    """Advance the process-local model-authz epoch."""
    with _epoch_lock:
        global _model_authz_epoch
        _model_authz_epoch += 1
        return _model_authz_epoch


def token_touch_reset_epoch() -> int:
    """Return the current process-local token-touch coalescer reset epoch."""
    with _epoch_lock:
        return _token_touch_reset_epoch


def invalidate_token_touch_cache() -> int:
    """Advance the token-touch coalescer reset epoch."""
    with _epoch_lock:
        global _token_touch_reset_epoch
        _token_touch_reset_epoch += 1
        return _token_touch_reset_epoch


def _is_sqlite(url: str) -> bool:
    return url.startswith("sqlite")


def build_engine(settings: DatabaseSettings | None = None) -> Engine:
    settings = settings or DatabaseSettings.from_environment()
    url = resolve_database_url(settings)
    is_sqlite = _is_sqlite(url)
    engine_kwargs: dict[str, Any] = {
        "isolation_level": "SERIALIZABLE" if is_sqlite else "READ COMMITTED",
        "pool_pre_ping": True,
    }
    if is_sqlite:
        engine_kwargs["connect_args"] = {"check_same_thread": False}
        if make_url(url).database in (None, "", ":memory:"):
            engine_kwargs["poolclass"] = StaticPool
    else:
        engine_kwargs["pool_size"] = settings.pool_size
        engine_kwargs["max_overflow"] = settings.max_overflow
        engine_kwargs["pool_timeout"] = settings.pool_timeout
    engine = create_engine(url, **engine_kwargs)
    if _is_sqlite(url):
        # SQLite defaults to foreign_keys=OFF and DEFERRED transactions; both
        # need to be corrected for it to be a faithful stand-in for
        # PostgreSQL in tests (see design doc section 6.7.6). Using
        # isolation_level="SERIALIZABLE" here is SQLAlchemy's documented way
        # to get pysqlite to emit "BEGIN IMMEDIATE" instead of its default
        # deferred (and slightly broken) autocommit-adjacent behavior.
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _session_factory


def reset_engine_for_testing(engine: Engine) -> None:
    """Point the module-level singletons at a caller-provided (test) engine."""
    global _engine, _session_factory
    _engine = engine
    _session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    invalidate_model_authz_cache()
    invalidate_token_touch_cache()


def configure_engine(settings: DatabaseSettings) -> Engine:
    """Rebuild the process-wide engine/session factory for freshly-changed settings.

    Used by the "Step 0" database setup endpoint (see
    ``llm_d_lens/db/system_router.py``) right after a user connects an
    external database or opts into the embedded one -- every DAO
    call made after this returns picks up the new connection, since
    ``BaseDao`` always resolves ``get_session_factory()`` fresh per
    call rather than caching it (see design doc section 6.7.1).
    """
    global _engine, _session_factory
    new_engine = build_engine(settings)
    old_engine = _engine
    _engine = new_engine
    _session_factory = sessionmaker(bind=new_engine, expire_on_commit=False)
    if old_engine is not None:
        old_engine.dispose()
    invalidate_model_authz_cache()
    invalidate_token_touch_cache()
    return new_engine
