"""SQLite-backed run ledger for Struaxis runs, nodes, attempts and metadata."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from struaxis.core.errors import LedgerError
from struaxis.ledger.schema import MIGRATIONS, SCHEMA_VERSION, migrate, utc_now
from struaxis.redaction import redact_text, redact_value

BUSY_TIMEOUT_MS = 30_000

__all__ = ["Ledger", "SCHEMA_VERSION", "MIGRATIONS"]


def _dumps(value: Any) -> str:
    """Serialize to canonical JSON (sorted keys, compact separators)."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError) as exc:
        raise LedgerError(f"value is not JSON serializable: {exc}") from exc


def _loads(text: str | None, default: Any) -> Any:
    if text is None or text == "":
        return default
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise LedgerError(f"corrupt JSON stored in ledger: {exc}") from exc
    return default if value is None else value


def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "pipeline_name": row["pipeline_name"],
        "pipeline_version": row["pipeline_version"],
        "config_hash": row["config_hash"],
        "config": _loads(row["config_json"], {}),
        "status": row["status"],
        "git_commit": row["git_commit"],
        "host": row["host"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "error": row["error"],
    }


def _node_run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    resources = _loads(row["resources_json"], [])
    if not isinstance(resources, list):
        resources = []
    return {
        "node_run_id": row["node_run_id"],
        "run_id": row["run_id"],
        "node_name": row["node_name"],
        "cache_key": row["cache_key"],
        "status": row["status"],
        "executor": row["executor"],
        "resources": resources,
        "cached_from_node_run_id": row["cached_from_node_run_id"],
        "selected_attempt": row["selected_attempt"],
        "error": row["error"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


def _attempt_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "attempt_id": row["attempt_id"],
        "node_run_id": row["node_run_id"],
        "attempt": row["attempt"],
        "status": row["status"],
        "exit_code": row["exit_code"],
        "error": row["error"],
        "duration_ms": row["duration_ms"],
        "log_path": row["log_path"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


_OUTPUT_SELECT = """
SELECT no.name AS name,
       a.artifact_id AS artifact_id,
       a.sha256 AS sha256,
       a.size AS size,
       a.media_type AS media_type,
       a.logical_name AS logical_name,
       a.relative_path AS relative_path,
       a.storage AS storage,
       a.meta_json AS meta_json
FROM node_outputs AS no
JOIN artifacts AS a ON a.artifact_id = no.artifact_id
"""


def _artifact_mapping(ref: Any) -> Mapping[str, Any]:
    if isinstance(ref, Mapping):
        data: Any = ref
    else:
        to_dict = getattr(ref, "to_dict", None)
        if not callable(to_dict):
            raise LedgerError("artifact ref must be a mapping or provide to_dict()")
        data = to_dict()
    if not isinstance(data, Mapping):
        raise LedgerError("artifact ref must resolve to a mapping")
    return data


def _artifact_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "artifact_id": int(row["artifact_id"]),
        "sha256": row["sha256"],
        "size": int(row["size"]),
        "media_type": row["media_type"],
        "logical_name": row["logical_name"],
        "relative_path": row["relative_path"],
        "storage": row["storage"],
        "meta": _loads(row["meta_json"], {}),
        "created_at": row["created_at"],
    }


_UNREFERENCED_ARTIFACTS_SQL = """
SELECT a.*
FROM artifacts AS a
WHERE NOT EXISTS (
    SELECT 1 FROM node_outputs AS no WHERE no.artifact_id = a.artifact_id
)
ORDER BY a.artifact_id ASC
"""


def _output_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "name": row["name"],
        "artifact_id": row["artifact_id"],
        "sha256": row["sha256"],
        "size": row["size"],
        "media_type": row["media_type"],
        "logical_name": row["logical_name"],
        "relative_path": row["relative_path"],
        "storage": row["storage"],
        "meta": _loads(row["meta_json"], {}),
    }


def _event_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "event_id": row["event_id"],
        "run_id": row["run_id"],
        "node_name": row["node_name"],
        "event_type": row["event_type"],
        "message": row["message"],
        "data": _loads(row["data_json"], {}),
        "created_at": row["created_at"],
    }


def _usage_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "usage_id": row["usage_id"],
        "run_id": row["run_id"],
        "node_name": row["node_name"],
        "provider": row["provider"],
        "model": row["model"],
        "prompt_tokens": int(row["prompt_tokens"]),
        "completion_tokens": int(row["completion_tokens"]),
        "cost_usd": float(row["cost_usd"] or 0.0),
        "cached": bool(row["cached"]),
        "metadata": _loads(row["metadata_json"], {}),
        "created_at": row["created_at"],
    }


def _lease_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "lease_id": row["lease_id"],
        "provider": row["provider"],
        "instance_id": row["instance_id"],
        "status": row["status"],
        "hourly_cost": float(row["hourly_cost"]) if row["hourly_cost"] is not None else None,
        "metadata": _loads(row["metadata_json"], {}),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "released_at": row["released_at"],
    }


def _llm_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "request_hash": row["request_hash"],
        "provider": row["provider"],
        "model": row["model"],
        "response": _loads(row["response_json"], None),
        "usage": _loads(row["usage_json"], {}),
        "cost_usd": float(row["cost_usd"]) if row["cost_usd"] is not None else None,
        "created_at": row["created_at"],
        "hit_count": int(row["hit_count"]),
    }


class Ledger:
    """Thread-safe SQLite ledger with WAL, foreign keys and versioned migrations."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(
                str(self.path),
                timeout=BUSY_TIMEOUT_MS / 1000.0,
                check_same_thread=False,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise LedgerError(f"cannot open ledger {self.path}: {exc}") from exc
        conn.row_factory = sqlite3.Row
        self._conn = conn
        try:
            self._configure(conn)
            self.schema_version = migrate(conn)
        except sqlite3.Error as exc:
            self._discard_connection()
            raise LedgerError(f"cannot initialize ledger {self.path}: {exc}") from exc
        except BaseException:
            self._discard_connection()
            raise

    # -- lifecycle ---------------------------------------------------------

    @staticmethod
    def _configure(conn: sqlite3.Connection) -> None:
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")

    def _discard_connection(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            with suppress(sqlite3.Error):
                conn.close()

    def close(self) -> None:
        """Close the underlying SQLite connection. Safe to call repeatedly."""
        with self._lock:
            conn = self._conn
            if conn is None:
                return
            self._conn = None
            try:
                conn.close()
            except sqlite3.Error as exc:
                raise LedgerError(f"cannot close ledger {self.path}: {exc}") from exc

    def __enter__(self) -> Ledger:
        with self._lock:
            self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _require_open(self) -> sqlite3.Connection:
        if self._conn is None:
            raise LedgerError("ledger is closed")
        return self._conn

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        with suppress(sqlite3.Error):
            conn.execute("ROLLBACK")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._require_open()
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                self._safe_rollback(conn)
                raise LedgerError(f"cannot begin ledger transaction: {exc}") from exc
            try:
                yield conn
            except sqlite3.Error as exc:
                self._safe_rollback(conn)
                raise LedgerError(f"ledger write failed: {exc}") from exc
            except BaseException:
                self._safe_rollback(conn)
                raise
            else:
                try:
                    conn.execute("COMMIT")
                except sqlite3.Error as exc:
                    self._safe_rollback(conn)
                    raise LedgerError(f"cannot commit ledger transaction: {exc}") from exc

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            conn = self._require_open()
            try:
                return conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise LedgerError(f"ledger read failed: {exc}") from exc

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            conn = self._require_open()
            try:
                return conn.execute(sql, params).fetchone()
            except sqlite3.Error as exc:
                raise LedgerError(f"ledger read failed: {exc}") from exc

    # -- maintenance -------------------------------------------------------

    def check_integrity(self) -> bool:
        """Return True when ``PRAGMA integrity_check`` reports ``ok``."""
        rows = self._fetchall("PRAGMA integrity_check")
        return len(rows) == 1 and str(rows[0][0]).lower() == "ok"

    def vacuum(self) -> None:
        """Compact the ledger database file."""
        with self._lock:
            conn = self._require_open()
            try:
                conn.execute("VACUUM")
            except sqlite3.Error as exc:
                raise LedgerError(f"cannot vacuum ledger: {exc}") from exc

    # -- runs --------------------------------------------------------------

    def create_run(
        self,
        run_id: str,
        pipeline_name: str,
        pipeline_version: str = "1",
        config_hash: str = "",
        config: Any = None,
        git_commit: str | None = None,
        host: str | None = None,
        status: str = "pending",
    ) -> str:
        now = utc_now()
        stored_config = redact_value(config) if config is not None else {}
        config_json = _dumps(stored_config)
        with self._transaction() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, pipeline_name, pipeline_version, config_hash, config_json,
                        status, git_commit, host, started_at, finished_at, error,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                    """,
                    (
                        run_id,
                        pipeline_name,
                        pipeline_version,
                        config_hash,
                        config_json,
                        status,
                        git_commit,
                        host,
                        now,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"cannot create run {run_id!r}: {exc}") from exc
        return run_id

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        error: str | None = None,
        finished: bool = False,
    ) -> None:
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if error is not None:
            fields.append("error = ?")
            params.append(redact_text(str(error)))
        if finished:
            fields.append("finished_at = COALESCE(finished_at, ?)")
            params.append(utc_now())
        if not fields:
            return
        fields.append("updated_at = ?")
        params.append(utc_now())
        params.append(run_id)
        with self._transaction() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", params)

    def reopen_run(
        self,
        run_id: str,
        *,
        config_hash: str | None = None,
        config: Any = None,
    ) -> None:
        """Reopen a finished run for resume: running, error and finished_at cleared."""
        fields = ["status = 'running'", "error = NULL", "finished_at = NULL"]
        params: list[Any] = []
        if config_hash is not None:
            fields.append("config_hash = ?")
            params.append(config_hash)
        if config is not None:
            fields.append("config_json = ?")
            params.append(_dumps(redact_value(config)))
        fields.append("updated_at = ?")
        params.append(utc_now())
        params.append(run_id)
        with self._transaction() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", params)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return _run_from_row(row) if row is not None else None

    def list_runs(
        self,
        *,
        pipeline_name: str | None = None,
        status: str | None = None,
        limit: int | None = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if pipeline_name is not None:
            clauses.append("pipeline_name = ?")
            params.append(pipeline_name)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_value = int(limit)
            if limit_value <= 0:
                return []
            limit_sql = "LIMIT ?"
            params.append(limit_value)
        rows = self._fetchall(
            f"SELECT * FROM runs {where} ORDER BY created_at DESC, rowid DESC {limit_sql}",
            params,
        )
        return [_run_from_row(row) for row in rows]

    def latest_run(
        self,
        *,
        pipeline_name: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any] | None:
        runs = self.list_runs(pipeline_name=pipeline_name, status=status, limit=1)
        return runs[0] if runs else None

    def delete_run(self, run_id: str) -> bool:
        """Delete a run; node runs, attempts, outputs, events and usage cascade.

        Returns True when a run row was removed, False when it did not exist.
        """
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            return cursor.rowcount > 0

    # -- node runs ---------------------------------------------------------

    def create_node_run(
        self,
        run_id: str,
        node_name: str,
        cache_key: str,
        executor: str,
        resources: Sequence[str] | str = (),
        status: str = "pending",
    ) -> int:
        now = utc_now()
        if isinstance(resources, str):
            resource_list = [resources]
        elif resources is None:
            resource_list = []
        else:
            resource_list = list(resources)
        resources_json = _dumps(resource_list)
        with self._transaction() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO node_runs (
                        run_id, node_name, cache_key, executor, resources_json,
                        status, started_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, node_name, cache_key, executor, resources_json, status, now, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(
                    f"cannot create node run {node_name!r} for run {run_id!r}: {exc}"
                ) from exc
            return int(cursor.lastrowid or 0)

    def update_node_run(
        self,
        node_run_id: int,
        *,
        status: str | None = None,
        selected_attempt: int | None = None,
        error: str | None = None,
        cached_from_node_run_id: int | None = None,
        finished: bool = False,
    ) -> None:
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if selected_attempt is not None:
            fields.append("selected_attempt = ?")
            params.append(int(selected_attempt))
        if error is not None:
            fields.append("error = ?")
            params.append(redact_text(str(error)))
        if cached_from_node_run_id is not None:
            fields.append("cached_from_node_run_id = ?")
            params.append(int(cached_from_node_run_id))
        if finished:
            fields.append("finished_at = COALESCE(finished_at, ?)")
            params.append(utc_now())
        if not fields:
            return
        fields.append("updated_at = ?")
        params.append(utc_now())
        params.append(node_run_id)
        with self._transaction() as conn:
            conn.execute(f"UPDATE node_runs SET {', '.join(fields)} WHERE node_run_id = ?", params)

    def reset_node_run(
        self,
        node_run_id: int,
        *,
        cache_key: str | None = None,
        clear_outputs: bool = False,
    ) -> None:
        """Return a node run to pending for re-execution, keeping attempt history."""
        fields = [
            "status = 'pending'",
            "selected_attempt = NULL",
            "cached_from_node_run_id = NULL",
            "error = NULL",
            "finished_at = NULL",
        ]
        params: list[Any] = []
        if cache_key is not None:
            fields.append("cache_key = ?")
            params.append(cache_key)
        fields.append("updated_at = ?")
        params.append(utc_now())
        params.append(node_run_id)
        with self._transaction() as conn:
            conn.execute(f"UPDATE node_runs SET {', '.join(fields)} WHERE node_run_id = ?", params)
            if clear_outputs:
                conn.execute("DELETE FROM node_outputs WHERE node_run_id = ?", (node_run_id,))

    def get_node_run(self, run_id: str, node_name: str) -> dict[str, Any] | None:
        row = self._fetchone(
            "SELECT * FROM node_runs WHERE run_id = ? AND node_name = ?",
            (run_id, node_name),
        )
        return _node_run_from_row(row) if row is not None else None

    def get_node_run_by_id(self, node_run_id: int) -> dict[str, Any] | None:
        row = self._fetchone("SELECT * FROM node_runs WHERE node_run_id = ?", (node_run_id,))
        return _node_run_from_row(row) if row is not None else None

    def list_node_runs(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM node_runs WHERE run_id = ? ORDER BY node_run_id ASC",
            (run_id,),
        )
        return [_node_run_from_row(row) for row in rows]

    # -- attempts ----------------------------------------------------------

    def create_attempt(
        self,
        node_run_id: int,
        attempt: int,
        *,
        status: str = "running",
        log_path: str | None = None,
    ) -> int:
        now = utc_now()
        with self._transaction() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO node_attempts (node_run_id, attempt, status, log_path, started_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (node_run_id, attempt, status, log_path, now),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(
                    f"cannot create attempt {attempt} for node run {node_run_id}: {exc}"
                ) from exc
            return int(cursor.lastrowid or 0)

    def finish_attempt(
        self,
        attempt_id: int,
        *,
        status: str,
        exit_code: int | None = None,
        error: str | None = None,
        duration_ms: int | None = None,
        log_path: str | None = None,
    ) -> None:
        fields = ["status = ?"]
        params: list[Any] = [status]
        if exit_code is not None:
            fields.append("exit_code = ?")
            params.append(int(exit_code))
        if error is not None:
            fields.append("error = ?")
            params.append(redact_text(str(error)))
        if duration_ms is not None:
            fields.append("duration_ms = ?")
            params.append(duration_ms)
        if log_path is not None:
            fields.append("log_path = ?")
            params.append(log_path)
        fields.append("finished_at = COALESCE(finished_at, ?)")
        params.append(utc_now())
        params.append(attempt_id)
        with self._transaction() as conn:
            conn.execute(f"UPDATE node_attempts SET {', '.join(fields)} WHERE attempt_id = ?", params)

    def list_attempts(self, node_run_id: int) -> list[dict[str, Any]]:
        rows = self._fetchall(
            "SELECT * FROM node_attempts WHERE node_run_id = ? ORDER BY attempt ASC, attempt_id ASC",
            (node_run_id,),
        )
        return [_attempt_from_row(row) for row in rows]

    # -- node outputs and artifacts ---------------------------------------

    def record_output(self, run_id: str, node_run_id: int, name: str, ref: Any) -> None:
        """Upsert an artifact row and map ``(node_run_id, name)`` to it.

        ``ref`` may be an ``ArtifactRef``-like object exposing ``to_dict()`` or a
        mapping with sha256/size/media_type/logical_name/relative_path/storage/meta.
        """
        data = _artifact_mapping(ref)
        sha256 = data.get("sha256")
        if not isinstance(sha256, str) or not sha256:
            raise LedgerError("artifact ref requires a non-empty string 'sha256'")
        raw_size = data.get("size")
        try:
            size = int(raw_size) if raw_size is not None else 0
        except (TypeError, ValueError) as exc:
            raise LedgerError(f"artifact ref has invalid size: {raw_size!r}") from exc
        raw_media = data.get("media_type")
        media_type = str(raw_media) if raw_media is not None else ""
        raw_logical = data.get("logical_name")
        logical_name = str(raw_logical) if raw_logical not in (None, "") else str(name)
        raw_path = data.get("relative_path")
        relative_path = str(raw_path) if raw_path is not None else ""
        raw_storage = data.get("storage")
        storage = str(raw_storage) if raw_storage not in (None, "") else "cas"
        meta = data.get("meta")
        if meta is None:
            meta = {}
        meta_json = _dumps(meta)
        output_name = str(name)
        now = utc_now()
        with self._transaction() as conn:
            node_row = conn.execute(
                "SELECT run_id FROM node_runs WHERE node_run_id = ?", (node_run_id,)
            ).fetchone()
            if node_row is None:
                raise LedgerError(f"node run {node_run_id} does not exist")
            if run_id is not None and node_row["run_id"] != run_id:
                raise LedgerError(f"node run {node_run_id} does not belong to run {run_id!r}")
            conn.execute(
                """
                INSERT INTO artifacts (
                    sha256, size, media_type, logical_name, relative_path,
                    storage, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (sha256, logical_name, storage, relative_path) DO UPDATE SET
                    size = excluded.size,
                    media_type = excluded.media_type,
                    meta_json = excluded.meta_json
                """,
                (sha256, size, media_type, logical_name, relative_path, storage, meta_json, now),
            )
            artifact_row = conn.execute(
                """
                SELECT artifact_id FROM artifacts
                WHERE sha256 = ? AND logical_name = ? AND storage = ? AND relative_path = ?
                """,
                (sha256, logical_name, storage, relative_path),
            ).fetchone()
            if artifact_row is None:  # pragma: no cover - defensive
                raise LedgerError("failed to upsert artifact row")
            artifact_id = int(artifact_row["artifact_id"])
            conn.execute(
                """
                INSERT INTO node_outputs (node_run_id, name, artifact_id, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (node_run_id, name) DO UPDATE SET artifact_id = excluded.artifact_id
                """,
                (node_run_id, output_name, artifact_id, now),
            )

    def get_output(self, node_run_id: int, name: str) -> dict[str, Any] | None:
        row = self._fetchone(
            _OUTPUT_SELECT + " WHERE no.node_run_id = ? AND no.name = ?",
            (node_run_id, name),
        )
        return _output_from_row(row) if row is not None else None

    def list_outputs(self, node_run_id: int) -> list[dict[str, Any]]:
        rows = self._fetchall(
            _OUTPUT_SELECT + " WHERE no.node_run_id = ? ORDER BY no.name ASC",
            (node_run_id,),
        )
        return [_output_from_row(row) for row in rows]

    def copy_outputs(self, source_node_run_id: int, target_node_run_id: int) -> list[dict[str, Any]]:
        """Copy all output mappings from source to target; artifacts are shared, not duplicated."""
        now = utc_now()
        with self._transaction() as conn:
            source = conn.execute(
                "SELECT node_run_id FROM node_runs WHERE node_run_id = ?",
                (source_node_run_id,),
            ).fetchone()
            if source is None:
                raise LedgerError(f"source node run {source_node_run_id} does not exist")
            target = conn.execute(
                "SELECT node_run_id FROM node_runs WHERE node_run_id = ?",
                (target_node_run_id,),
            ).fetchone()
            if target is None:
                raise LedgerError(f"target node run {target_node_run_id} does not exist")
            rows = conn.execute(
                _OUTPUT_SELECT + " WHERE no.node_run_id = ? ORDER BY no.name ASC",
                (source_node_run_id,),
            ).fetchall()
            copied = [_output_from_row(row) for row in rows]
            for item in copied:
                conn.execute(
                    """
                    INSERT INTO node_outputs (node_run_id, name, artifact_id, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT (node_run_id, name) DO UPDATE SET artifact_id = excluded.artifact_id
                    """,
                    (target_node_run_id, item["name"], item["artifact_id"], now),
                )
        return copied

    # -- artifacts / garbage collection -----------------------------------

    def live_cas_hashes(self) -> set[str]:
        """Return SHA-256 digests referenced by node outputs stored in the CAS.

        Only ``artifacts.storage == 'cas'`` rows reachable from ``node_outputs``
        are included; reference artifacts live in the workspace and are never
        garbage-collected from the CAS.
        """

        rows = self._fetchall(
            """
            SELECT DISTINCT a.sha256 AS sha256
            FROM node_outputs AS no
            JOIN artifacts AS a ON a.artifact_id = no.artifact_id
            WHERE a.storage = 'cas'
            ORDER BY a.sha256 ASC
            """
        )
        return {str(row["sha256"]) for row in rows if row["sha256"]}

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Return every artifact row ordered deterministically by id."""

        rows = self._fetchall("SELECT * FROM artifacts ORDER BY artifact_id ASC")
        return [_artifact_from_row(row) for row in rows]

    def unreferenced_artifacts(self) -> list[dict[str, Any]]:
        """Return artifact rows not referenced by any node output."""

        rows = self._fetchall(_UNREFERENCED_ARTIFACTS_SQL)
        return [_artifact_from_row(row) for row in rows]

    def prune_unreferenced_artifacts(self, dry_run: bool = False) -> dict[str, Any]:
        """Delete artifact rows with no referencing ``node_outputs`` row.

        The deletion runs in one ``BEGIN IMMEDIATE`` transaction and targets
        only rows with no ``node_outputs`` reference, so foreign keys and live
        outputs are preserved. With ``dry_run=True`` nothing is modified and
        the report shows what would be removed.
        """

        if dry_run:
            items = self.unreferenced_artifacts()
            return {
                "dry_run": True,
                "unreferenced": len(items),
                "deleted": 0,
                "bytes": sum(int(item["size"]) for item in items),
                "artifact_ids": [int(item["artifact_id"]) for item in items],
                "hashes": sorted({str(item["sha256"]) for item in items}),
            }

        with self._transaction() as conn:
            rows = conn.execute(_UNREFERENCED_ARTIFACTS_SQL).fetchall()
            items = [_artifact_from_row(row) for row in rows]
            ids = [int(item["artifact_id"]) for item in items]
            deleted = 0
            if ids:
                placeholders = ",".join("?" for _ in ids)
                cursor = conn.execute(
                    f"""
                    DELETE FROM artifacts
                    WHERE artifact_id IN ({placeholders})
                      AND NOT EXISTS (
                          SELECT 1 FROM node_outputs AS no
                          WHERE no.artifact_id = artifacts.artifact_id
                      )
                    """,
                    ids,
                )
                deleted = int(cursor.rowcount) if cursor.rowcount >= 0 else len(ids)
        return {
            "dry_run": False,
            "unreferenced": len(items),
            "deleted": deleted,
            "bytes": sum(int(item["size"]) for item in items),
            "artifact_ids": ids,
            "hashes": sorted({str(item["sha256"]) for item in items}),
        }

    def find_cached_node(
        self,
        cache_key: str,
        *,
        exclude_run_id: str | None = None,
        exclude_node_run_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Return the most recent succeeded node run with ``cache_key``."""
        sql = "SELECT * FROM node_runs WHERE cache_key = ? AND status = 'succeeded'"
        params: list[Any] = [cache_key]
        if exclude_run_id is not None:
            sql += " AND run_id != ?"
            params.append(exclude_run_id)
        if exclude_node_run_id is not None:
            sql += " AND node_run_id != ?"
            params.append(int(exclude_node_run_id))
        sql += " ORDER BY node_run_id DESC LIMIT 1"
        row = self._fetchone(sql, params)
        return _node_run_from_row(row) if row is not None else None

    # -- events ------------------------------------------------------------

    def record_event(
        self,
        run_id: str,
        event_type: str,
        *,
        node_name: str | None = None,
        message: str | None = None,
        data: Any = None,
    ) -> int:
        now = utc_now()
        stored_message = redact_text(str(message)) if message is not None else None
        stored_data = redact_value(data) if data is not None else {}
        data_json = _dumps(stored_data)
        with self._transaction() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO events (run_id, node_name, event_type, message, data_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, node_name, event_type, stored_message, data_json, now),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"cannot record event for run {run_id!r}: {exc}") from exc
            return int(cursor.lastrowid or 0)

    def list_events(self, run_id: str, *, limit: int | None = 100) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent events in chronological ascending order."""
        if limit is not None:
            limit_value = int(limit)
            if limit_value <= 0:
                return []
            rows = self._fetchall(
                """
                SELECT * FROM (
                    SELECT * FROM events WHERE run_id = ? ORDER BY event_id DESC LIMIT ?
                ) ORDER BY event_id ASC
                """,
                (run_id, limit_value),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM events WHERE run_id = ? ORDER BY event_id ASC",
                (run_id,),
            )
        return [_event_from_row(row) for row in rows]

    # -- usage -------------------------------------------------------------

    def record_usage(
        self,
        run_id: str | None,
        *,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        node_name: str | None = None,
        cached: bool = False,
        metadata: Any = None,
    ) -> int:
        now = utc_now()
        stored_metadata = redact_value(metadata) if metadata is not None else {}
        metadata_json = _dumps(stored_metadata)
        with self._transaction() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO usage (
                        run_id, node_name, provider, model, prompt_tokens,
                        completion_tokens, cost_usd, cached, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        node_name,
                        provider,
                        model,
                        int(prompt_tokens or 0),
                        int(completion_tokens or 0),
                        float(cost_usd or 0.0),
                        1 if cached else 0,
                        metadata_json,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"cannot record usage for run {run_id!r}: {exc}") from exc
            return int(cursor.lastrowid or 0)

    def list_usage(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is None:
            rows = self._fetchall("SELECT * FROM usage ORDER BY usage_id ASC")
        else:
            rows = self._fetchall(
                "SELECT * FROM usage WHERE run_id = ? ORDER BY usage_id ASC",
                (run_id,),
            )
        return [_usage_from_row(row) for row in rows]

    def sum_usage(self, run_id: str | None = None) -> dict[str, Any]:
        where = "" if run_id is None else " WHERE run_id = ?"
        params: tuple[Any, ...] = () if run_id is None else (run_id,)
        row = self._fetchone(
            f"""
            SELECT COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                   COUNT(*) AS calls,
                   COALESCE(SUM(CASE WHEN cached != 0 THEN 1 ELSE 0 END), 0) AS cache_hits
            FROM usage{where}
            """,
            params,
        )
        prompt_tokens = int(row["prompt_tokens"]) if row is not None else 0
        completion_tokens = int(row["completion_tokens"]) if row is not None else 0
        raw_cost = float(row["cost_usd"]) if row is not None else 0.0
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cost_usd": round(raw_cost, 10) + 0.0,
            "calls": int(row["calls"]) if row is not None else 0,
            "cache_hits": int(row["cache_hits"]) if row is not None else 0,
        }

    # -- leases ------------------------------------------------------------

    def upsert_lease(
        self,
        lease_id: str,
        *,
        provider: str,
        instance_id: str | None = None,
        status: str = "active",
        hourly_cost: float | None = None,
        metadata: Any = None,
        released: bool = False,
    ) -> None:
        now = utc_now()
        released_at = now if released else None
        stored_metadata = redact_value(metadata) if metadata is not None else {}
        metadata_json = _dumps(stored_metadata)
        hourly = float(hourly_cost) if hourly_cost is not None else None
        with self._transaction() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO leases (
                        lease_id, provider, instance_id, status, hourly_cost,
                        metadata_json, created_at, updated_at, released_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (lease_id) DO UPDATE SET
                        provider = excluded.provider,
                        instance_id = excluded.instance_id,
                        status = excluded.status,
                        hourly_cost = excluded.hourly_cost,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at,
                        released_at = excluded.released_at
                    """,
                    (
                        lease_id,
                        provider,
                        instance_id,
                        status,
                        hourly,
                        metadata_json,
                        now,
                        now,
                        released_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"cannot upsert lease {lease_id!r}: {exc}") from exc

    def get_lease(self, lease_id: str) -> dict[str, Any] | None:
        row = self._fetchone("SELECT * FROM leases WHERE lease_id = ?", (lease_id,))
        return _lease_from_row(row) if row is not None else None

    def list_leases(
        self,
        *,
        active_only: bool = False,
        provider: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append(
                "released_at IS NULL AND status NOT IN ('released', 'stopped', 'destroyed', 'error')"
            )
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._fetchall(
            f"SELECT * FROM leases {where} ORDER BY updated_at DESC, lease_id ASC",
            params,
        )
        return [_lease_from_row(row) for row in rows]

    def release_lease(self, lease_id: str, status: str = "released") -> None:
        now = utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE leases
                SET status = ?, released_at = COALESCE(released_at, ?), updated_at = ?
                WHERE lease_id = ?
                """,
                (status, now, now, lease_id),
            )

    # -- LLM response cache ------------------------------------------------

    def get_llm_response(self, request_hash: str, *, touch: bool = True) -> dict[str, Any] | None:
        if not touch:
            row = self._fetchone(
                "SELECT * FROM llm_responses WHERE request_hash = ?", (request_hash,)
            )
            return _llm_from_row(row) if row is not None else None
        with self._transaction() as conn:
            cursor = conn.execute(
                "UPDATE llm_responses SET hit_count = hit_count + 1 WHERE request_hash = ?",
                (request_hash,),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM llm_responses WHERE request_hash = ?", (request_hash,)
            ).fetchone()
            if row is None:  # pragma: no cover - defensive
                return None
            return _llm_from_row(row)

    def put_llm_response(
        self,
        request_hash: str,
        *,
        provider: str,
        model: str,
        response: Any,
        usage: Any = None,
        cost_usd: float | None = None,
    ) -> None:
        now = utc_now()
        response_json = _dumps(response)
        usage_json = _dumps(usage if usage is not None else {})
        cost = float(cost_usd) if cost_usd is not None else None
        with self._transaction() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO llm_responses (
                        request_hash, provider, model, response_json, usage_json,
                        cost_usd, created_at, hit_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    ON CONFLICT (request_hash) DO UPDATE SET
                        provider = excluded.provider,
                        model = excluded.model,
                        response_json = excluded.response_json,
                        usage_json = excluded.usage_json,
                        cost_usd = excluded.cost_usd,
                        created_at = excluded.created_at,
                        hit_count = 0
                    """,
                    (request_hash, provider, model, response_json, usage_json, cost, now),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"cannot cache llm response {request_hash!r}: {exc}") from exc
