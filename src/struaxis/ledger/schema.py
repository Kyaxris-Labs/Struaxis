"""SQLite schema and forward migrations for the Struaxis run ledger."""

from __future__ import annotations

import sqlite3
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime

from struaxis.core.errors import LedgerError


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string ending in ``Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class Migration:
    """One ordered, transactional schema migration."""

    version: int
    name: str
    statements: tuple[str, ...]


_INITIAL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        pipeline_name TEXT NOT NULL,
        pipeline_version TEXT NOT NULL DEFAULT '1',
        config_hash TEXT NOT NULL DEFAULT '',
        config_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'pending',
        git_commit TEXT,
        host TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_pipeline_created ON runs (pipeline_name, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_runs_status_created ON runs (status, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS node_runs (
        node_run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        node_name TEXT NOT NULL,
        cache_key TEXT NOT NULL,
        executor TEXT NOT NULL,
        resources_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'pending',
        cached_from_node_run_id INTEGER REFERENCES node_runs(node_run_id) ON DELETE SET NULL,
        selected_attempt INTEGER,
        error TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (run_id, node_name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_node_runs_run_order ON node_runs (run_id, node_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_node_runs_cache_lookup ON node_runs (cache_key, status, node_run_id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_node_runs_cached_from ON node_runs (cached_from_node_run_id)",
    """
    CREATE TABLE IF NOT EXISTS node_attempts (
        attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
        node_run_id INTEGER NOT NULL REFERENCES node_runs(node_run_id) ON DELETE CASCADE,
        attempt INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'running',
        exit_code INTEGER,
        error TEXT,
        duration_ms INTEGER,
        log_path TEXT,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        UNIQUE (node_run_id, attempt)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
        sha256 TEXT NOT NULL,
        size INTEGER NOT NULL DEFAULT 0,
        media_type TEXT NOT NULL DEFAULT '',
        logical_name TEXT NOT NULL,
        relative_path TEXT NOT NULL DEFAULT '',
        storage TEXT NOT NULL DEFAULT 'cas',
        meta_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE (sha256, logical_name, storage, relative_path)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS node_outputs (
        node_run_id INTEGER NOT NULL REFERENCES node_runs(node_run_id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        artifact_id INTEGER NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        PRIMARY KEY (node_run_id, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_node_outputs_artifact ON node_outputs (artifact_id)",
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        node_name TEXT,
        event_type TEXT NOT NULL,
        message TEXT,
        data_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_run ON events (run_id, event_id)",
    """
    CREATE TABLE IF NOT EXISTS usage (
        usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
        node_name TEXT,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0.0,
        cached INTEGER NOT NULL DEFAULT 0 CHECK (cached IN (0, 1)),
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_usage_run ON usage (run_id, usage_id)",
    "CREATE INDEX IF NOT EXISTS idx_usage_created ON usage (created_at)",
    """
    CREATE TABLE IF NOT EXISTS leases (
        lease_id TEXT PRIMARY KEY,
        provider TEXT NOT NULL,
        instance_id TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        hourly_cost REAL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        released_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_leases_provider_status ON leases (provider, status)",
    "CREATE INDEX IF NOT EXISTS idx_leases_active ON leases (released_at, status)",
    """
    CREATE TABLE IF NOT EXISTS llm_responses (
        request_hash TEXT PRIMARY KEY,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        response_json TEXT NOT NULL,
        usage_json TEXT NOT NULL DEFAULT '{}',
        cost_usd REAL,
        created_at TEXT NOT NULL,
        hit_count INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_llm_responses_created ON llm_responses (created_at)",
)

MIGRATIONS: tuple[Migration, ...] = (
    Migration(version=1, name="initial_schema", statements=_INITIAL_STATEMENTS),
)

SCHEMA_VERSION: int = MIGRATIONS[-1].version


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations in order and return the current schema version.

    The ledger opens in autocommit mode, so each migration is wrapped in its own
    ``BEGIN IMMEDIATE`` transaction. Concurrent openers re-check the applied
    versions under the write lock and skip migrations another process applied.
    """

    _ensure_migrations_table(conn)
    applied = {int(row[0]) for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
    if applied and max(applied) > SCHEMA_VERSION:
        raise LedgerError(
            f"ledger schema version {max(applied)} is newer than supported version {SCHEMA_VERSION}"
        )

    for migration in MIGRATIONS:
        if migration.version in applied:
            continue
        in_transaction = False
        try:
            conn.execute("BEGIN IMMEDIATE")
            in_transaction = True
            already = conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = ?", (migration.version,)
            ).fetchone()
            if already is None:
                for statement in migration.statements:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                    (migration.version, migration.name, utc_now()),
                )
            conn.execute("COMMIT")
            in_transaction = False
        except BaseException:
            if in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
            raise

    conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0])
