"""Tests for the SQLite run ledger (schema, persistence, redaction, concurrency)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest

from struaxis.core.errors import LedgerError
from struaxis.ledger import SCHEMA_VERSION, Ledger
from struaxis.ledger.schema import MIGRATIONS
from struaxis.redaction import REDACTED

RUN_KEYS = {
    "run_id",
    "pipeline_name",
    "pipeline_version",
    "config_hash",
    "config",
    "status",
    "git_commit",
    "host",
    "started_at",
    "finished_at",
    "error",
}
NODE_RUN_KEYS = {
    "node_run_id",
    "run_id",
    "node_name",
    "cache_key",
    "status",
    "executor",
    "resources",
    "cached_from_node_run_id",
    "selected_attempt",
    "error",
    "started_at",
    "finished_at",
}
ATTEMPT_KEYS = {
    "attempt_id",
    "node_run_id",
    "attempt",
    "status",
    "exit_code",
    "error",
    "duration_ms",
    "log_path",
    "started_at",
    "finished_at",
}
OUTPUT_KEYS = {
    "name",
    "artifact_id",
    "sha256",
    "size",
    "media_type",
    "logical_name",
    "relative_path",
    "storage",
    "meta",
}
ARTIFACT_KEYS = {
    "artifact_id",
    "sha256",
    "size",
    "media_type",
    "logical_name",
    "relative_path",
    "storage",
    "meta",
    "created_at",
}
EVENT_KEYS = {"event_id", "run_id", "node_name", "event_type", "message", "data", "created_at"}
USAGE_KEYS = {
    "usage_id",
    "run_id",
    "node_name",
    "provider",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "cached",
    "metadata",
    "created_at",
}
SUM_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens", "cost_usd", "calls", "cache_hits"}
LEASE_KEYS = {
    "lease_id",
    "provider",
    "instance_id",
    "status",
    "hourly_cost",
    "metadata",
    "created_at",
    "updated_at",
    "released_at",
}
LLM_KEYS = {"request_hash", "provider", "model", "response", "usage", "cost_usd", "created_at", "hit_count"}
TABLE_NAMES = {
    "schema_migrations",
    "runs",
    "node_runs",
    "node_attempts",
    "artifacts",
    "node_outputs",
    "events",
    "usage",
    "leases",
    "llm_responses",
}


def _assert_utc_z(value: object) -> None:
    assert isinstance(value, str), value
    assert value.endswith("Z"), value
    parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0


def _raw(ledger: Ledger, sql: str, params: tuple[object, ...] = ()) -> list[object]:
    with ledger._lock:
        return ledger._conn.execute(sql, params).fetchall()


def _ref_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "sha256": "a" * 64,
        "size": 12,
        "media_type": "text/plain",
        "logical_name": "report.txt",
        "relative_path": "outputs/report.txt",
        "storage": "cas",
        "meta": {"rows": 3},
    }
    payload.update(overrides)
    return payload


class _FakeArtifactRef:
    """Duck-typed ArtifactRef that exposes ``to_dict()`` only."""

    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = dict(payload)

    def to_dict(self) -> dict[str, object]:
        return dict(self._payload)


@pytest.fixture
def ledger(tmp_path: Path):
    led = Ledger(tmp_path / "ledger.sqlite3")
    try:
        yield led
    finally:
        led.close()


# ---------------------------------------------------------------------------
# Schema / migrations / pragmas
# ---------------------------------------------------------------------------


def test_schema_version_and_migrations_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "deeper" / "ledger.sqlite3"
    assert isinstance(SCHEMA_VERSION, int)
    assert SCHEMA_VERSION >= 1
    assert MIGRATIONS[-1].version == SCHEMA_VERSION
    assert [m.version for m in MIGRATIONS] == list(range(1, SCHEMA_VERSION + 1))

    with Ledger(db_path) as led:
        assert led.path == db_path
        assert led.schema_version == SCHEMA_VERSION
        tables = {row["name"] for row in _raw(led, "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables >= TABLE_NAMES
        applied = _raw(led, "SELECT version, name FROM schema_migrations ORDER BY version")
        assert [row["version"] for row in applied] == [m.version for m in MIGRATIONS]
        indexes = {row["name"] for row in _raw(led, "SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert len(indexes) >= 8
        led.create_run("persisted", "pipe")
        first_applied_at = _raw(led, "SELECT applied_at FROM schema_migrations WHERE version = ?", (1,))[0][
            "applied_at"
        ]

    # Reopen the same DB twice; migrations must not replay or duplicate rows.
    with Ledger(db_path) as led:
        assert led.schema_version == SCHEMA_VERSION
        assert led.get_run("persisted") is not None
        count = _raw(led, "SELECT COUNT(*) AS n FROM schema_migrations")[0]["n"]
        assert count == len(MIGRATIONS)
        second_applied_at = _raw(led, "SELECT applied_at FROM schema_migrations WHERE version = ?", (1,))[0][
            "applied_at"
        ]
        assert second_applied_at == first_applied_at
    with Ledger(db_path) as led:
        assert _raw(led, "SELECT COUNT(*) AS n FROM schema_migrations")[0]["n"] == len(MIGRATIONS)
        assert led.schema_version == SCHEMA_VERSION


def test_wal_mode_foreign_keys_and_integrity(ledger: Ledger) -> None:
    journal_mode = _raw(ledger, "PRAGMA journal_mode")[0][0]
    assert str(journal_mode).lower() == "wal"
    assert _raw(ledger, "PRAGMA foreign_keys")[0][0] == 1
    assert _raw(ledger, "PRAGMA busy_timeout")[0][0] > 0
    assert ledger.check_integrity() is True
    ledger.vacuum()
    assert ledger.check_integrity() is True


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def test_run_lifecycle_list_and_latest(ledger: Ledger) -> None:
    config = {
        "api_key": "sk-live-999",
        "nested": {"password": "p@ss", "safe": "ok"},
        "items": [{"token": "tok-1"}],
        "url": "https://user:pass@example.com/x",
        "note": "bearer abc",
    }
    returned = ledger.create_run(
        "r-old",
        "pipe_a",
        pipeline_version="2",
        config_hash="hash-1",
        config=config,
        git_commit="deadbeef",
        host="worker-1",
    )
    assert returned == "r-old"
    run = ledger.get_run("r-old")
    assert run is not None
    assert set(run) == RUN_KEYS
    assert run["run_id"] == "r-old"
    assert run["pipeline_name"] == "pipe_a"
    assert run["pipeline_version"] == "2"
    assert run["config_hash"] == "hash-1"
    assert run["status"] == "pending"
    assert run["git_commit"] == "deadbeef"
    assert run["host"] == "worker-1"
    assert run["finished_at"] is None
    assert run["error"] is None
    _assert_utc_z(run["started_at"])
    started_at = run["started_at"]

    cfg = run["config"]
    assert cfg["api_key"] == REDACTED
    assert cfg["nested"]["password"] == REDACTED
    assert cfg["nested"]["safe"] == "ok"
    assert cfg["items"][0]["token"] == REDACTED
    assert "pass" not in cfg["url"] and REDACTED in cfg["url"]
    assert cfg["note"] == f"bearer {REDACTED}"
    raw_config = _raw(ledger, "SELECT config_json FROM runs WHERE run_id = ?", ("r-old",))[0]["config_json"]
    assert raw_config == json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    for secret in ("sk-live-999", "p@ss", "tok-1", "user:pass", "abc"):
        assert secret not in raw_config

    ledger.update_run("r-old", status="running")
    run = ledger.get_run("r-old")
    assert run is not None
    assert run["status"] == "running"
    assert run["finished_at"] is None
    assert run["started_at"] == started_at

    ledger.update_run("r-old", status="failed", error="authorization: Bearer sk-error-secret", finished=True)
    run = ledger.get_run("r-old")
    assert run is not None
    assert run["status"] == "failed"
    assert run["error"] is not None
    assert "sk-error-secret" not in run["error"]
    assert REDACTED in run["error"]
    assert run["started_at"] == started_at
    _assert_utc_z(run["finished_at"])
    finished_at = run["finished_at"]
    raw_error = _raw(ledger, "SELECT error FROM runs WHERE run_id = ?", ("r-old",))[0]["error"]
    assert "sk-error-secret" not in raw_error
    ledger.update_run("r-old", finished=True)
    assert ledger.get_run("r-old")["finished_at"] == finished_at

    ledger.create_run("r-mid", "pipe_b")
    ledger.create_run("r-new", "pipe_a", config_hash="hash-2", status="succeeded")

    all_runs = ledger.list_runs()
    assert [r["run_id"] for r in all_runs] == ["r-new", "r-mid", "r-old"]
    assert all(set(r) == RUN_KEYS for r in all_runs)

    filtered = ledger.list_runs(pipeline_name="pipe_a")
    assert [r["run_id"] for r in filtered] == ["r-new", "r-old"]
    failed = ledger.list_runs(status="failed")
    assert [r["run_id"] for r in failed] == ["r-old"]
    assert [r["run_id"] for r in ledger.list_runs(limit=2)] == ["r-new", "r-mid"]
    assert ledger.list_runs(limit=0) == []
    assert ledger.list_runs(pipeline_name="nope") == []

    assert ledger.latest_run()["run_id"] == "r-new"
    assert ledger.latest_run(pipeline_name="pipe_b")["run_id"] == "r-mid"
    assert ledger.latest_run(pipeline_name="pipe_a")["run_id"] == "r-new"
    assert ledger.latest_run(pipeline_name="pipe_a", status="failed")["run_id"] == "r-old"
    assert ledger.latest_run(status="pending")["run_id"] == "r-mid"
    assert ledger.latest_run(status="cancelled") is None
    assert ledger.latest_run(pipeline_name="missing") is None
    assert ledger.get_run("missing") is None

    with pytest.raises(LedgerError):
        ledger.create_run("r-old", "pipe_a")


def test_defaults_for_run(ledger: Ledger) -> None:
    ledger.create_run("r-defaults", "pipe")
    run = ledger.get_run("r-defaults")
    assert run is not None
    assert run["pipeline_version"] == "1"
    assert run["config_hash"] == ""
    assert run["config"] == {}
    assert run["git_commit"] is None
    assert run["host"] is None
    assert run["status"] == "pending"


# ---------------------------------------------------------------------------
# Node runs and attempts
# ---------------------------------------------------------------------------


def test_node_run_and_attempt_lifecycle(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    first_id = ledger.create_node_run(
        "run-1", "build", "cache-key-1", "local", resources=("cpu:data", "gpu"), status="pending"
    )
    second_id = ledger.create_node_run("run-1", "train", "cache-key-2", "subprocess")
    assert isinstance(first_id, int) and isinstance(second_id, int)
    assert second_id > first_id

    node = ledger.get_node_run("run-1", "build")
    assert node is not None
    assert set(node) == NODE_RUN_KEYS
    assert node["node_run_id"] == first_id
    assert node["run_id"] == "run-1"
    assert node["node_name"] == "build"
    assert node["cache_key"] == "cache-key-1"
    assert node["status"] == "pending"
    assert node["executor"] == "local"
    assert node["resources"] == ["cpu:data", "gpu"]
    assert node["cached_from_node_run_id"] is None
    assert node["selected_attempt"] is None
    assert node["error"] is None
    assert node["finished_at"] is None
    _assert_utc_z(node["started_at"])

    assert ledger.get_node_run_by_id(first_id) == node
    assert ledger.get_node_run("run-1", "missing") is None
    assert ledger.get_node_run_by_id(999_999) is None
    listed = ledger.list_node_runs("run-1")
    assert [n["node_run_id"] for n in listed] == [first_id, second_id]
    assert listed[1]["resources"] == []
    assert ledger.list_node_runs("missing-run") == []

    ledger.update_node_run(first_id, status="running")
    attempt1 = ledger.create_attempt(first_id, 1, log_path="logs/attempt-1.log")
    attempt2 = ledger.create_attempt(first_id, 2)
    assert isinstance(attempt1, int) and isinstance(attempt2, int)
    assert attempt2 > attempt1

    attempts = ledger.list_attempts(first_id)
    assert [a["attempt"] for a in attempts] == [1, 2]
    assert all(set(a) == ATTEMPT_KEYS for a in attempts)
    assert attempts[0]["log_path"] == "logs/attempt-1.log"
    assert attempts[0]["status"] == "running"
    assert attempts[0]["finished_at"] is None
    _assert_utc_z(attempts[0]["started_at"])
    assert ledger.list_attempts(second_id) == []

    ledger.finish_attempt(
        attempt1,
        status="failed",
        exit_code=1,
        error="password=hunter2 failed",
        duration_ms=42,
        log_path="logs/attempt-1.log",
    )
    ledger.finish_attempt(attempt2, status="succeeded", exit_code=0, duration_ms=7)
    attempts = ledger.list_attempts(first_id)
    att1 = attempts[0]
    assert att1["status"] == "failed"
    assert att1["exit_code"] == 1
    assert att1["duration_ms"] == 42
    assert att1["log_path"] == "logs/attempt-1.log"
    assert "hunter2" not in att1["error"]
    assert REDACTED in att1["error"]
    _assert_utc_z(att1["finished_at"])
    raw_error = _raw(ledger, "SELECT error FROM node_attempts WHERE attempt_id = ?", (attempt1,))[0]["error"]
    assert "hunter2" not in raw_error
    att2 = attempts[1]
    assert att2["status"] == "succeeded"
    assert att2["exit_code"] == 0
    assert att2["duration_ms"] == 7
    assert att2["log_path"] is None
    assert att2["finished_at"] is not None

    ledger.update_node_run(
        first_id,
        status="succeeded",
        selected_attempt=attempt2,
        finished=True,
    )
    node = ledger.get_node_run_by_id(first_id)
    assert node is not None
    assert node["status"] == "succeeded"
    assert node["selected_attempt"] == attempt2
    _assert_utc_z(node["finished_at"])

    # Failure on a node run also redacts its error.
    ledger.update_node_run(second_id, status="failed", error="token=node-secret", finished=True)
    second = ledger.get_node_run_by_id(second_id)
    assert second is not None
    assert "node-secret" not in second["error"]
    assert REDACTED in second["error"]

    with pytest.raises(LedgerError):
        ledger.create_node_run("missing-run", "node", "ck", "local")
    with pytest.raises(LedgerError):
        ledger.create_node_run("run-1", "build", "ck-dup", "local")
    with pytest.raises(LedgerError):
        ledger.create_attempt(first_id, 1)
    with pytest.raises(LedgerError):
        ledger.create_attempt(999_999, 1)


def test_cascade_delete_and_cached_from_provenance(ledger: Ledger) -> None:
    ledger.create_run("r1", "pipe")
    n1 = ledger.create_node_run("r1", "build", "ck-shared", "local")
    a1 = ledger.create_attempt(n1, 1)
    ledger.finish_attempt(a1, status="succeeded", exit_code=0)
    ledger.update_node_run(n1, status="succeeded", selected_attempt=a1, finished=True)
    ledger.record_output("r1", n1, "report", _ref_payload())
    ledger.record_event("r1", "node_finished", node_name="build", message="done", data={"ok": True})
    ledger.record_usage("r1", provider="p", model="m", prompt_tokens=10, completion_tokens=5, cost_usd=0.01)

    ledger.create_run("r2", "pipe")
    n2 = ledger.create_node_run("r2", "build", "ck-shared", "local")
    copied = ledger.copy_outputs(n1, n2)
    assert len(copied) == 1
    ledger.update_node_run(
        n2,
        status="succeeded",
        cached_from_node_run_id=n1,
        finished=True,
    )
    node2 = ledger.get_node_run_by_id(n2)
    assert node2 is not None
    assert node2["cached_from_node_run_id"] == n1

    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts")[0]["n"] == 1

    assert ledger.delete_run("r1") is True
    assert ledger.get_run("r1") is None
    assert ledger.get_node_run_by_id(n1) is None
    assert ledger.get_node_run("r1", "build") is None
    assert ledger.list_attempts(n1) == []
    assert ledger.list_outputs(n1) == []
    assert ledger.list_events("r1") == []
    assert ledger.list_usage("r1") == []
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_attempts WHERE node_run_id = ?", (n1,))[0]["n"] == 0
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_outputs WHERE node_run_id = ?", (n1,))[0]["n"] == 0

    # Artifacts are shared/content-addressed and survive the run delete.
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts")[0]["n"] == 1
    node2 = ledger.get_node_run_by_id(n2)
    assert node2 is not None
    assert node2["cached_from_node_run_id"] is None
    remaining_outputs = ledger.list_outputs(n2)
    assert [o["name"] for o in remaining_outputs] == ["report"]
    assert remaining_outputs[0]["sha256"] == "a" * 64

    assert ledger.delete_run("r2") is True
    assert ledger.get_node_run_by_id(n2) is None
    assert ledger.list_outputs(n2) == []
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_outputs")[0]["n"] == 0
    assert ledger.delete_run("r2") is False
    assert ledger.delete_run("missing-run") is False


def test_reopen_run_resets_status_error_and_config(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe", config={"a": 1}, config_hash="old", status="running")
    ledger.update_run("run-1", status="failed", error="boom", finished=True)
    first = ledger.get_run("run-1")
    assert first is not None
    assert first["error"] == "boom"
    assert first["finished_at"] is not None

    ledger.reopen_run("run-1", config_hash="new", config={"a": 2, "api_key": "reopen-secret"})
    run = ledger.get_run("run-1")
    assert run is not None
    assert run["status"] == "running"
    assert run["error"] is None
    assert run["finished_at"] is None
    assert run["config_hash"] == "new"
    assert run["config"] == {"a": 2, "api_key": REDACTED}
    assert run["started_at"] == first["started_at"]
    raw_config = _raw(ledger, "SELECT config_json FROM runs WHERE run_id = ?", ("run-1",))[0]["config_json"]
    assert "reopen-secret" not in raw_config

    # Omitting optional fields keeps the stored config/hash.
    ledger.reopen_run("run-1")
    unchanged = ledger.get_run("run-1")
    assert unchanged is not None
    assert unchanged["config_hash"] == "new"
    assert unchanged["config"] == {"a": 2, "api_key": REDACTED}
    assert unchanged["status"] == "running"
    assert unchanged["started_at"] == first["started_at"]

    ledger.reopen_run("missing-run")  # no-op


def test_reset_node_run_clears_outputs_and_state_but_keeps_attempts(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    source = ledger.create_node_run("run-1", "source", "ck-source", "local")
    ledger.update_node_run(source, status="succeeded", finished=True)
    n1 = ledger.create_node_run("run-1", "build", "old-key", "local", resources=["gpu"])
    a1 = ledger.create_attempt(n1, 1)
    ledger.finish_attempt(a1, status="failed", exit_code=1, error="password=reset-secret")
    ledger.update_node_run(
        n1,
        status="failed",
        selected_attempt=1,
        error="password=reset-secret",
        cached_from_node_run_id=source,
        finished=True,
    )
    ledger.record_output("run-1", n1, "out", _ref_payload())
    before = ledger.get_node_run_by_id(n1)
    assert before is not None
    assert before["finished_at"] is not None
    assert before["cached_from_node_run_id"] == source

    ledger.reset_node_run(n1, cache_key="new-key", clear_outputs=True)
    node = ledger.get_node_run_by_id(n1)
    assert node is not None
    assert node["status"] == "pending"
    assert node["cache_key"] == "new-key"
    assert node["selected_attempt"] is None
    assert node["error"] is None
    assert node["finished_at"] is None
    assert node["cached_from_node_run_id"] is None
    assert node["resources"] == ["gpu"]
    assert node["started_at"] == before["started_at"]
    assert ledger.list_outputs(n1) == []
    # Attempt history is preserved so resume keeps a complete attempt log.
    assert [a["attempt"] for a in ledger.list_attempts(n1)] == [1]
    # Artifacts are content-addressed and remain available for other outputs.
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts")[0]["n"] == 1

    # Without clear_outputs, outputs stay; omitted cache_key keeps the current key.
    ledger.record_output("run-1", n1, "out", _ref_payload())
    ledger.update_node_run(n1, cached_from_node_run_id=source)
    ledger.reset_node_run(n1)
    kept = ledger.get_node_run_by_id(n1)
    assert kept is not None
    assert kept["cache_key"] == "new-key"
    assert kept["cached_from_node_run_id"] is None
    assert [o["name"] for o in ledger.list_outputs(n1)] == ["out"]
    assert [a["attempt"] for a in ledger.list_attempts(n1)] == [1]

    ledger.reset_node_run(999_999)  # no-op


# ---------------------------------------------------------------------------
# Artifacts / outputs / cache lookup
# ---------------------------------------------------------------------------


def test_outputs_upsert_duck_typing_and_copy(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    ledger.create_run("run-2", "pipe")
    n1 = ledger.create_node_run("run-1", "produce", "ck-1", "local")
    n2 = ledger.create_node_run("run-2", "produce", "ck-1", "local")

    ref1 = _ref_payload(meta={"rows": 3, "nested": {"b": 2, "a": 1}})
    ledger.record_output("run-1", n1, "report", ref1)
    fake_ref = _FakeArtifactRef(
        {
            "sha256": "b" * 64,
            "size": 2048,
            "media_type": "application/octet-stream",
            "logical_name": "weights.bin",
            "relative_path": "refs/weights.bin",
            "storage": "reference",
        }
    )
    ledger.record_output("run-1", n1, "weights", fake_ref)

    out = ledger.get_output(n1, "report")
    assert out is not None
    assert set(out) == OUTPUT_KEYS
    assert out["name"] == "report"
    assert isinstance(out["artifact_id"], int)
    assert out["sha256"] == "a" * 64
    assert out["size"] == 12
    assert out["media_type"] == "text/plain"
    assert out["logical_name"] == "report.txt"
    assert out["relative_path"] == "outputs/report.txt"
    assert out["storage"] == "cas"
    assert out["meta"] == {"rows": 3, "nested": {"b": 2, "a": 1}}
    assert ledger.get_output(n1, "missing") is None
    assert ledger.get_output(999_999, "report") is None

    weights = ledger.get_output(n1, "weights")
    assert weights is not None
    assert weights["meta"] == {}
    assert weights["storage"] == "reference"
    assert weights["size"] == 2048

    outputs = ledger.list_outputs(n1)
    assert [o["name"] for o in outputs] == ["report", "weights"]
    assert ledger.list_outputs(n2) == []

    raw_meta = _raw(ledger, "SELECT meta_json FROM artifacts WHERE artifact_id = ?", (out["artifact_id"],))[0][
        "meta_json"
    ]
    expected_meta = {"rows": 3, "nested": {"b": 2, "a": 1}}
    assert raw_meta == json.dumps(expected_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    # Re-recording the same artifact unique key updates metadata in place.
    ledger.record_output("run-1", n1, "report", _ref_payload(meta={"rows": 9}, size=99))
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts")[0]["n"] == 2
    updated = ledger.get_output(n1, "report")
    assert updated is not None
    assert updated["artifact_id"] == out["artifact_id"]
    assert updated["meta"] == {"rows": 9}
    assert updated["size"] == 99

    # Same sha256 with a different logical name is a separate artifact row.
    ledger.record_output(
        "run-1",
        n1,
        "report-copy",
        _ref_payload(logical_name="report-copy.txt", relative_path="outputs/report-copy.txt"),
    )
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts")[0]["n"] == 3
    copy_out = ledger.get_output(n1, "report-copy")
    assert copy_out is not None and copy_out["artifact_id"] != out["artifact_id"]
    # Re-using the same node output name updates its mapping.
    ledger.record_output("run-1", n1, "report-copy", _ref_payload())
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_outputs WHERE node_run_id = ?", (n1,))[0]["n"] == 3
    assert ledger.get_output(n1, "report-copy")["artifact_id"] == out["artifact_id"]

    source_outputs = ledger.list_outputs(n1)
    copied = ledger.copy_outputs(n1, n2)
    assert copied == source_outputs
    assert ledger.list_outputs(n2) == source_outputs
    # Idempotent copy, including when the target is in a different run.
    assert ledger.copy_outputs(n1, n2) == source_outputs
    assert len(ledger.list_outputs(n2)) == 3
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_outputs WHERE node_run_id = ?", (n2,))[0]["n"] == 3

    empty_node = ledger.create_node_run("run-2", "empty", "ck-empty", "local")
    assert ledger.copy_outputs(empty_node, n2) == []
    assert ledger.list_outputs(n2) == source_outputs  # copying nothing leaves target untouched

    with pytest.raises(LedgerError):
        ledger.copy_outputs(n1, 999_999)
    with pytest.raises(LedgerError):
        ledger.copy_outputs(999_999, n2)

    # Bad output node ids are rejected before any artifact is written.
    with pytest.raises(LedgerError):
        ledger.record_output("run-1", 999_999, "bad", _ref_payload(sha256="c" * 64))
    with pytest.raises(LedgerError):
        ledger.record_output("run-2", n1, "bad", _ref_payload(sha256="c" * 64))
    with pytest.raises(LedgerError):
        ledger.record_output("run-1", n1, "bad", {"size": 1})
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM artifacts WHERE sha256 = ?", ("c" * 64,))[0]["n"] == 0


def test_find_cached_node_and_exclusions(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    ledger.create_run("run-2", "pipe")
    ledger.create_run("run-3", "pipe")
    n1 = ledger.create_node_run("run-1", "node", "ck-shared", "local")
    n2 = ledger.create_node_run("run-2", "node", "ck-shared", "local")
    n3 = ledger.create_node_run("run-3", "node", "ck-shared", "local")

    assert ledger.find_cached_node("ck-shared") is None  # pending nodes never count

    ledger.update_node_run(n1, status="succeeded", finished=True)
    found = ledger.find_cached_node("ck-shared")
    assert found is not None
    assert set(found) == NODE_RUN_KEYS
    assert found["node_run_id"] == n1
    assert ledger.find_cached_node("other-key") is None

    ledger.update_node_run(n2, status="succeeded")  # finished flag not required
    assert ledger.find_cached_node("ck-shared")["node_run_id"] == n2
    assert ledger.find_cached_node("ck-shared", exclude_run_id="run-2")["node_run_id"] == n1
    assert ledger.find_cached_node("ck-shared", exclude_node_run_id=n2)["node_run_id"] == n1
    assert ledger.find_cached_node("ck-shared", exclude_run_id="run-2", exclude_node_run_id=n1) is None

    # Failed/cancelled nodes are never returned.
    ledger.update_node_run(n2, status="failed")
    assert ledger.find_cached_node("ck-shared")["node_run_id"] == n1
    ledger.update_node_run(n2, status="cancelled")
    assert ledger.find_cached_node("ck-shared")["node_run_id"] == n1
    ledger.update_node_run(n3, status="succeeded", finished=True)
    assert ledger.find_cached_node("ck-shared")["node_run_id"] == n3
    assert ledger.find_cached_node("ck-shared", exclude_run_id="run-3")["node_run_id"] == n1
    assert ledger.find_cached_node("ck-shared", exclude_run_id="run-1", exclude_node_run_id=n3) is None


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def test_events_chronological_limit_and_redaction(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    e1 = ledger.record_event(
        "run-1",
        "log",
        node_name="build",
        message="authorization: Bearer event-bearer-secret",
        data={
            "api_key": "event-key-secret",
            "safe": "visible",
            "nested": {"password": "event-pass-secret"},
            "note": "token=event-token-secret",
        },
    )
    e2 = ledger.record_event("run-1", "progress", message="halfway")
    e3 = ledger.record_event("run-1", "done", data=None)
    assert isinstance(e1, int) and e1 < e2 < e3

    events = ledger.list_events("run-1")
    assert [e["event_id"] for e in events] == [e1, e2, e3]
    assert all(set(e) == EVENT_KEYS for e in events)
    first = events[0]
    assert first["run_id"] == "run-1"
    assert first["node_name"] == "build"
    assert first["event_type"] == "log"
    assert "event-bearer-secret" not in first["message"]
    assert REDACTED in first["message"]
    assert first["data"]["api_key"] == REDACTED
    assert first["data"]["nested"]["password"] == REDACTED
    assert first["data"]["safe"] == "visible"
    assert "event-token-secret" not in first["data"]["note"]
    _assert_utc_z(first["created_at"])
    assert events[1]["message"] == "halfway"
    assert events[1]["data"] == {}
    assert events[2]["node_name"] is None
    assert events[2]["message"] is None
    assert events[2]["data"] == {}

    raw_message = _raw(ledger, "SELECT message FROM events WHERE event_id = ?", (e1,))[0]["message"]
    raw_data = _raw(ledger, "SELECT data_json FROM events WHERE event_id = ?", (e1,))[0]["data_json"]
    assert "event-bearer-secret" not in raw_message
    for secret in ("event-key-secret", "event-pass-secret", "event-token-secret"):
        assert secret not in raw_data
    parsed_raw_data = json.loads(raw_data)
    assert raw_data == json.dumps(parsed_raw_data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    # limit returns the most recent events, still in chronological ascending order.
    assert [e["event_id"] for e in ledger.list_events("run-1", limit=2)] == [e2, e3]
    assert [e["event_id"] for e in ledger.list_events("run-1", limit=1)] == [e3]
    assert ledger.list_events("run-1", limit=0) == []
    assert ledger.list_events("missing-run") == []

    with pytest.raises(LedgerError):
        ledger.record_event("missing-run", "log", message="no run")


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


def test_usage_records_redaction_and_sums(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    ledger.create_run("run-2", "pipe")
    ledger.create_run("run-empty", "pipe")
    u1 = ledger.record_usage(
        "run-1",
        provider="openai",
        model="model-a",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.1,
        node_name="teacher",
        cached=False,
        metadata={"api_key": "usage-key-secret", "region": "us", "note": "token=usage-token-secret"},
    )
    u2 = ledger.record_usage(
        "run-1",
        provider="openai",
        model="model-a",
        prompt_tokens=30,
        completion_tokens=20,
        cost_usd=0.2,
        cached=True,
    )
    u3 = ledger.record_usage(
        "run-2",
        provider="local",
        model="model-b",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.3,
    )
    assert isinstance(u1, int) and u1 < u2 < u3

    rows = ledger.list_usage("run-1")
    assert [r["usage_id"] for r in rows] == [u1, u2]
    assert all(set(r) == USAGE_KEYS for r in rows)
    first = rows[0]
    assert first["run_id"] == "run-1"
    assert first["node_name"] == "teacher"
    assert first["provider"] == "openai"
    assert first["model"] == "model-a"
    assert first["prompt_tokens"] == 100
    assert first["completion_tokens"] == 50
    assert first["cost_usd"] == pytest.approx(0.1)
    assert first["cached"] is False
    assert first["metadata"]["api_key"] == REDACTED
    assert first["metadata"]["region"] == "us"
    assert "usage-token-secret" not in first["metadata"]["note"]
    _assert_utc_z(first["created_at"])
    assert rows[1]["cached"] is True
    assert rows[1]["node_name"] is None
    assert rows[1]["metadata"] == {}

    raw_metadata = _raw(ledger, "SELECT metadata_json FROM usage WHERE usage_id = ?", (u1,))[0][
        "metadata_json"
    ]
    assert "usage-key-secret" not in raw_metadata
    assert "usage-token-secret" not in raw_metadata
    parsed_meta = json.loads(raw_metadata)
    assert raw_metadata == json.dumps(parsed_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    assert [r["usage_id"] for r in ledger.list_usage("run-2")] == [u3]
    assert [r["usage_id"] for r in ledger.list_usage()] == [u1, u2, u3]
    assert ledger.list_usage("run-empty") == []

    sum1 = ledger.sum_usage("run-1")
    assert set(sum1) == SUM_KEYS
    assert sum1 == {
        "prompt_tokens": 130,
        "completion_tokens": 70,
        "total_tokens": 200,
        "cost_usd": 0.3,
        "calls": 2,
        "cache_hits": 1,
    }
    assert ledger.sum_usage("run-2") == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cost_usd": 0.3,
        "calls": 1,
        "cache_hits": 0,
    }
    assert ledger.sum_usage() == {
        "prompt_tokens": 140,
        "completion_tokens": 75,
        "total_tokens": 215,
        "cost_usd": 0.6,
        "calls": 3,
        "cache_hits": 1,
    }
    assert ledger.sum_usage("run-empty") == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "calls": 0,
        "cache_hits": 0,
    }

    with pytest.raises(LedgerError):
        ledger.record_usage("missing-run", provider="p", model="m", prompt_tokens=1)


# ---------------------------------------------------------------------------
# Leases
# ---------------------------------------------------------------------------


def test_leases_upsert_active_filter_and_release(ledger: Ledger) -> None:
    ledger.upsert_lease(
        "lease-a",
        provider="vast",
        instance_id="inst-1",
        status="active",
        hourly_cost=0.25,
        metadata={"api_key": "lease-key-secret", "label": "gpu"},
    )
    lease = ledger.get_lease("lease-a")
    assert lease is not None
    assert set(lease) == LEASE_KEYS
    assert lease["lease_id"] == "lease-a"
    assert lease["provider"] == "vast"
    assert lease["instance_id"] == "inst-1"
    assert lease["status"] == "active"
    assert lease["hourly_cost"] == pytest.approx(0.25)
    assert lease["metadata"]["api_key"] == REDACTED
    assert lease["metadata"]["label"] == "gpu"
    assert lease["released_at"] is None
    _assert_utc_z(lease["created_at"])
    _assert_utc_z(lease["updated_at"])
    raw_metadata = _raw(ledger, "SELECT metadata_json FROM leases WHERE lease_id = ?", ("lease-a",))[0][
        "metadata_json"
    ]
    assert "lease-key-secret" not in raw_metadata
    parsed_meta = json.loads(raw_metadata)
    assert raw_metadata == json.dumps(parsed_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    ledger.upsert_lease("lease-b", provider="ssh", instance_id="gpu1")
    ledger.upsert_lease("lease-stopped", provider="vast", status="stopped")
    ledger.upsert_lease("lease-error", provider="vast", status="error")
    ledger.upsert_lease("lease-destroyed", provider="vast", status="destroyed")
    ledger.upsert_lease("lease-released", provider="vast", status="released", released=True)
    ledger.upsert_lease("lease-released-default-status", provider="ssh", released=True)
    ledger.upsert_lease("lease-released-status-only", provider="ssh", status="released")

    released_default = ledger.get_lease("lease-released-default-status")
    assert released_default is not None
    assert released_default["status"] == "active"  # status kept as given
    assert released_default["released_at"] is not None
    _assert_utc_z(released_default["released_at"])

    assert {lease_item["lease_id"] for lease_item in ledger.list_leases()} == {
        "lease-a",
        "lease-b",
        "lease-stopped",
        "lease-error",
        "lease-destroyed",
        "lease-released",
        "lease-released-default-status",
        "lease-released-status-only",
    }
    assert all(set(lease_item) == LEASE_KEYS for lease_item in ledger.list_leases())
    assert {lease_item["lease_id"] for lease_item in ledger.list_leases(active_only=True)} == {
        "lease-a",
        "lease-b",
    }
    assert {
        lease_item["lease_id"] for lease_item in ledger.list_leases(active_only=True, provider="vast")
    } == {"lease-a"}
    assert {
        lease_item["lease_id"] for lease_item in ledger.list_leases(active_only=True, provider="ssh")
    } == {"lease-b"}
    assert {lease_item["lease_id"] for lease_item in ledger.list_leases(provider="ssh")} == {
        "lease-b",
        "lease-released-default-status",
        "lease-released-status-only",
    }
    assert ledger.get_lease("missing") is None

    # Re-upserting preserves created_at and updates mutable fields.
    created_at = lease["created_at"]
    ledger.upsert_lease(
        "lease-a",
        provider="vast",
        instance_id="inst-2",
        status="active",
        hourly_cost=0.5,
        metadata={"label": "gpu-2"},
    )
    updated = ledger.get_lease("lease-a")
    assert updated is not None
    assert updated["created_at"] == created_at
    assert updated["instance_id"] == "inst-2"
    assert updated["hourly_cost"] == pytest.approx(0.5)
    assert updated["metadata"] == {"label": "gpu-2"}
    assert updated["released_at"] is None
    assert updated["updated_at"] >= updated["created_at"]

    ledger.release_lease("lease-b", status="stopped")
    released = ledger.get_lease("lease-b")
    assert released is not None
    assert released["status"] == "stopped"
    assert released["released_at"] is not None
    _assert_utc_z(released["released_at"])
    assert {lease_item["lease_id"] for lease_item in ledger.list_leases(active_only=True)} == {"lease-a"}

    first_released_at = released["released_at"]
    ledger.release_lease("lease-b", status="released")
    again = ledger.get_lease("lease-b")
    assert again is not None
    assert again["status"] == "released"
    assert again["released_at"] == first_released_at

    ledger.release_lease("missing-lease")  # no-op

    # released=True on an existing active lease sets released_at and removes it from active.
    ledger.upsert_lease("lease-a", provider="vast", instance_id="inst-2", released=True)
    released_a = ledger.get_lease("lease-a")
    assert released_a is not None
    assert released_a["status"] == "active"
    assert released_a["released_at"] is not None
    assert ledger.list_leases(active_only=True) == []
    # Reactivating with released=False clears released_at.
    ledger.upsert_lease("lease-a", provider="vast", instance_id="inst-3", status="active")
    reactivated = ledger.get_lease("lease-a")
    assert reactivated is not None
    assert reactivated["released_at"] is None
    assert reactivated["status"] == "active"
    assert {lease_item["lease_id"] for lease_item in ledger.list_leases(active_only=True)} == {"lease-a"}


# ---------------------------------------------------------------------------
# LLM response cache
# ---------------------------------------------------------------------------


def test_llm_response_cache_hit_count_and_touch(ledger: Ledger) -> None:
    assert ledger.get_llm_response("missing-hash") is None
    assert ledger.get_llm_response("missing-hash", touch=False) is None

    ledger.put_llm_response(
        "hash-1",
        provider="openai",
        model="model-a",
        response={"text": "hello", "n": 1},
        usage={"prompt_tokens": 3, "completion_tokens": 5},
        cost_usd=0.001,
    )
    cached = ledger.get_llm_response("hash-1", touch=False)
    assert cached is not None
    assert set(cached) == LLM_KEYS
    assert cached["request_hash"] == "hash-1"
    assert cached["provider"] == "openai"
    assert cached["model"] == "model-a"
    assert cached["response"] == {"text": "hello", "n": 1}
    assert cached["usage"] == {"prompt_tokens": 3, "completion_tokens": 5}
    assert cached["cost_usd"] == pytest.approx(0.001)
    assert cached["hit_count"] == 0
    _assert_utc_z(cached["created_at"])

    raw_response = _raw(
        ledger, "SELECT response_json, usage_json FROM llm_responses WHERE request_hash = ?", ("hash-1",)
    )[0]
    assert raw_response["response_json"] == json.dumps(
        {"text": "hello", "n": 1}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert json.loads(raw_response["usage_json"]) == {"prompt_tokens": 3, "completion_tokens": 5}

    touched = ledger.get_llm_response("hash-1")
    assert touched is not None and touched["hit_count"] == 1
    touched_again = ledger.get_llm_response("hash-1", touch=True)
    assert touched_again is not None and touched_again["hit_count"] == 2
    untouched = ledger.get_llm_response("hash-1", touch=False)
    assert untouched is not None and untouched["hit_count"] == 2

    ledger.put_llm_response(
        "hash-2",
        provider="local",
        model="model-b",
        response="plain text response",
        usage=None,
        cost_usd=None,
    )
    second = ledger.get_llm_response("hash-2", touch=False)
    assert second is not None
    assert second["response"] == "plain text response"
    assert second["usage"] == {}
    assert second["cost_usd"] is None
    assert second["hit_count"] == 0

    # Upsert replaces the cached payload and resets hit_count.
    ledger.put_llm_response(
        "hash-1",
        provider="openai",
        model="model-a2",
        response={"text": "updated"},
        usage={"prompt_tokens": 9},
        cost_usd=0.002,
    )
    replaced = ledger.get_llm_response("hash-1", touch=False)
    assert replaced is not None
    assert replaced["model"] == "model-a2"
    assert replaced["response"] == {"text": "updated"}
    assert replaced["usage"] == {"prompt_tokens": 9}
    assert replaced["cost_usd"] == pytest.approx(0.002)
    assert replaced["hit_count"] == 0


# ---------------------------------------------------------------------------
# Persistence / lifecycle / concurrency
# ---------------------------------------------------------------------------


def test_persistence_across_reopen_and_closed_ledger(tmp_path: Path) -> None:
    db_path = tmp_path / "state" / "ledger.sqlite3"
    with Ledger(db_path) as led:
        led.create_run("run-1", "pipe", config={"x": 1})
        n1 = led.create_node_run("run-1", "build", "ck-1", "local", resources=["gpu"])
        a1 = led.create_attempt(n1, 1)
        led.finish_attempt(a1, status="succeeded", exit_code=0, duration_ms=5)
        led.update_node_run(n1, status="succeeded", selected_attempt=a1, finished=True)
        led.record_output("run-1", n1, "report", _ref_payload(meta={"k": "v"}))
        led.record_event("run-1", "log", message="hello", data={"a": 1})
        led.record_usage("run-1", provider="p", model="m", prompt_tokens=4, completion_tokens=2, cost_usd=0.01)
        led.upsert_lease("lease-1", provider="vast", instance_id="i-1", metadata={"z": 2})
        led.put_llm_response("req-1", provider="p", model="m", response={"r": 1}, usage={"prompt_tokens": 4})
        led.get_llm_response("req-1")  # hit_count 1

        snapshot = {
            "run": led.get_run("run-1"),
            "node": led.get_node_run("run-1", "build"),
            "attempts": led.list_attempts(n1),
            "outputs": led.list_outputs(n1),
            "events": led.list_events("run-1"),
            "usage": led.list_usage("run-1"),
            "sum": led.sum_usage("run-1"),
            "lease": led.get_lease("lease-1"),
            "llm": led.get_llm_response("req-1", touch=False),
        }
        assert led.get_run("run-1") is not None

    # Closed ledger raises LedgerError and close() is idempotent.
    led.close()
    with pytest.raises(LedgerError):
        led.get_run("run-1")
    with pytest.raises(LedgerError):
        led.create_run("run-after-close", "pipe")

    with Ledger(db_path) as reopened:
        assert reopened.path == db_path
        assert reopened.schema_version == SCHEMA_VERSION
        assert reopened.get_run("run-1") == snapshot["run"]
        assert reopened.get_node_run("run-1", "build") == snapshot["node"]
        assert reopened.list_attempts(n1) == snapshot["attempts"]
        assert reopened.list_outputs(n1) == snapshot["outputs"]
        assert reopened.list_events("run-1") == snapshot["events"]
        assert reopened.list_usage("run-1") == snapshot["usage"]
        assert reopened.sum_usage("run-1") == snapshot["sum"]
        assert reopened.get_lease("lease-1") == snapshot["lease"]
        assert reopened.get_llm_response("req-1", touch=False) == snapshot["llm"]
        assert reopened.find_cached_node("ck-1")["node_run_id"] == n1


def test_concurrent_writes_from_threads(ledger: Ledger) -> None:
    workers = 8
    per_worker = 10

    def worker(index: int) -> None:
        for step in range(per_worker):
            run_id = f"run-{index}-{step}"
            ledger.create_run(run_id, "pipe", config={"api_key": f"secret-{index}-{step}"})
            node_run_id = ledger.create_node_run(
                run_id, "node", f"ck-{index}-{step}", "local", resources=["cpu"]
            )
            attempt_id = ledger.create_attempt(node_run_id, 1)
            ledger.finish_attempt(attempt_id, status="succeeded", exit_code=0, duration_ms=5)
            ledger.update_node_run(
                node_run_id, status="succeeded", selected_attempt=attempt_id, finished=True
            )
            ledger.record_event(run_id, "progress", node_name="node", message=f"step {step}")
            ledger.record_event(run_id, "done", node_name="node", message="finished")
            ledger.record_usage(
                run_id, provider="p", model="m", prompt_tokens=10, completion_tokens=5, cost_usd=0.01
            )
            ledger.record_usage(
                run_id,
                provider="p",
                model="m",
                prompt_tokens=2,
                completion_tokens=1,
                cost_usd=0.0,
                cached=True,
            )
            ledger.upsert_lease(f"lease-{index}-{step}", provider="vast", instance_id=f"i-{index}-{step}")
            ledger.put_llm_response(
                f"hash-{index}-{step}",
                provider="p",
                model="m",
                response={"index": index, "step": step},
                usage={"prompt_tokens": 1},
            )
            first = ledger.get_llm_response(f"hash-{index}-{step}", touch=True)
            assert first is not None and first["hit_count"] == 1
            second = ledger.get_llm_response(f"hash-{index}-{step}", touch=False)
            assert second is not None and second["hit_count"] == 1

    total = workers * per_worker
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, index) for index in range(workers)]
        for future in futures:
            future.result()

    runs = ledger.list_runs(limit=total + 10)
    assert len(runs) == total
    assert {r["run_id"] for r in runs} == {f"run-{i}-{s}" for i in range(workers) for s in range(per_worker)}
    assert all(r["config"]["api_key"] == REDACTED for r in runs)
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_runs")[0]["n"] == total
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM node_attempts")[0]["n"] == total
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM events")[0]["n"] == total * 2
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM leases")[0]["n"] == total
    assert len(ledger.list_leases(active_only=True)) == total
    assert _raw(ledger, "SELECT COUNT(*) AS n FROM llm_responses")[0]["n"] == total
    assert ledger.sum_usage() == {
        "prompt_tokens": total * 12,
        "completion_tokens": total * 6,
        "total_tokens": total * 18,
        "cost_usd": 0.8,
        "calls": total * 2,
        "cache_hits": total,
    }
    for index in range(workers):
        run_id = f"run-{index}-0"
        assert [e["event_type"] for e in ledger.list_events(run_id)] == ["progress", "done"]
        assert ledger.get_llm_response(f"hash-{index}-0", touch=False)["hit_count"] == 1


def test_concurrent_writes_from_multiple_connections(tmp_path: Path) -> None:
    db_path = tmp_path / "shared.sqlite3"
    ledgers = [Ledger(db_path), Ledger(db_path)]
    try:

        def worker(index: int) -> None:
            led = ledgers[index % len(ledgers)]
            for step in range(10):
                run_id = f"multi-{index}-{step}"
                led.create_run(run_id, "pipe")
                led.record_event(run_id, "tick")

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, index) for index in range(4)]
            for future in futures:
                future.result()

        assert len(ledgers[0].list_runs(limit=100)) == 40
        assert _raw(ledgers[0], "SELECT COUNT(*) AS n FROM events")[0]["n"] == 40
    finally:
        for led in ledgers:
            led.close()


# ---------------------------------------------------------------------------
# Artifact GC helpers
# ---------------------------------------------------------------------------


def test_live_cas_hashes_and_list_artifacts(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    n1 = ledger.create_node_run("run-1", "produce", "ck-1", "local")
    n2 = ledger.create_node_run("run-1", "mirror", "ck-2", "local")
    cas_ref = _ref_payload(sha256="a" * 64, logical_name="a.txt", meta={"k": 1})
    ref_ref = _ref_payload(
        sha256="b" * 64,
        logical_name="b.bin",
        storage="reference",
        relative_path="data/b.bin",
    )
    ledger.record_output("run-1", n1, "cas", cas_ref)
    ledger.record_output("run-1", n1, "ref", ref_ref)
    ledger.copy_outputs(n1, n2)

    # Reference artifacts are workspace files and never part of the CAS set.
    assert ledger.live_cas_hashes() == {"a" * 64}

    artifacts = ledger.list_artifacts()
    assert len(artifacts) == 2
    assert all(set(item) == ARTIFACT_KEYS for item in artifacts)
    assert [item["artifact_id"] for item in artifacts] == sorted(
        item["artifact_id"] for item in artifacts
    )
    by_logical = {item["logical_name"]: item for item in artifacts}
    assert by_logical["a.txt"]["storage"] == "cas"
    assert by_logical["a.txt"]["meta"] == {"k": 1}
    assert by_logical["a.txt"]["sha256"] == "a" * 64
    assert by_logical["b.bin"]["storage"] == "reference"
    assert by_logical["b.bin"]["relative_path"] == "data/b.bin"
    _assert_utc_z(by_logical["a.txt"]["created_at"])
    assert ledger.unreferenced_artifacts() == []


def test_prune_unreferenced_artifacts_dry_run_and_actual(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    n1 = ledger.create_node_run("run-1", "produce", "ck-1", "local")
    n2 = ledger.create_node_run("run-1", "scratch", "ck-2", "local")
    live = _ref_payload(sha256="a" * 64, logical_name="live.txt", meta={"keep": True})
    orphan_cas = _ref_payload(sha256="b" * 64, logical_name="orphan.txt", size=7)
    orphan_ref = _ref_payload(
        sha256="c" * 64,
        logical_name="orphan-ref.bin",
        size=5,
        storage="reference",
        relative_path="data/orphan.bin",
    )

    ledger.record_output("run-1", n1, "live", live)
    ledger.record_output("run-1", n1, "temp", orphan_cas)
    # Re-mapping "temp" to the live artifact leaves orphan_cas unreferenced.
    ledger.record_output("run-1", n1, "temp", live)
    ledger.record_output("run-1", n2, "ref", orphan_ref)
    ledger.reset_node_run(n2, clear_outputs=True)

    assert ledger.live_cas_hashes() == {"a" * 64}
    all_artifacts = ledger.list_artifacts()
    assert len(all_artifacts) == 3
    unreferenced = ledger.unreferenced_artifacts()
    assert [item["logical_name"] for item in unreferenced] == ["orphan.txt", "orphan-ref.bin"]
    orphan_ids = [item["artifact_id"] for item in unreferenced]

    dry = ledger.prune_unreferenced_artifacts(dry_run=True)
    assert dry["dry_run"] is True
    assert dry["unreferenced"] == 2
    assert dry["deleted"] == 0
    assert dry["bytes"] == 12
    assert dry["artifact_ids"] == orphan_ids
    assert dry["hashes"] == ["b" * 64, "c" * 64]
    assert len(ledger.list_artifacts()) == 3
    assert len(ledger.unreferenced_artifacts()) == 2

    pruned = ledger.prune_unreferenced_artifacts()
    assert pruned["dry_run"] is False
    assert pruned["unreferenced"] == 2
    assert pruned["deleted"] == 2
    assert pruned["bytes"] == 12
    assert pruned["artifact_ids"] == orphan_ids
    assert pruned["hashes"] == ["b" * 64, "c" * 64]
    assert [item["logical_name"] for item in ledger.list_artifacts()] == ["live.txt"]
    assert ledger.unreferenced_artifacts() == []
    # Live outputs and outputs sharing the live artifact are intact.
    assert ledger.get_output(n1, "live")["sha256"] == "a" * 64
    assert ledger.get_output(n1, "temp")["sha256"] == "a" * 64
    assert ledger.list_outputs(n2) == []
    assert ledger.check_integrity() is True

    again = ledger.prune_unreferenced_artifacts()
    assert again == {
        "dry_run": False,
        "unreferenced": 0,
        "deleted": 0,
        "bytes": 0,
        "artifact_ids": [],
        "hashes": [],
    }


def test_prune_keeps_referenced_row_when_unreferenced_row_shares_sha(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipe")
    n1 = ledger.create_node_run("run-1", "live", "ck-1", "local")
    n2 = ledger.create_node_run("run-1", "scratch", "ck-2", "local")
    live = _ref_payload(sha256="d" * 64, logical_name="live-copy.txt", relative_path="out/live.txt")
    duplicate = _ref_payload(
        sha256="d" * 64, logical_name="duplicate.txt", relative_path="out/duplicate.txt"
    )
    ledger.record_output("run-1", n1, "out", live)
    ledger.record_output("run-1", n2, "out", duplicate)
    ledger.reset_node_run(n2, clear_outputs=True)

    assert [item["logical_name"] for item in ledger.unreferenced_artifacts()] == ["duplicate.txt"]
    report = ledger.prune_unreferenced_artifacts()
    assert report["deleted"] == 1
    assert report["hashes"] == ["d" * 64]
    remaining = ledger.list_artifacts()
    assert [item["logical_name"] for item in remaining] == ["live-copy.txt"]
    assert ledger.get_output(n1, "out")["artifact_id"] == remaining[0]["artifact_id"]
    # The shared sha is still live because a node output references it.
    assert ledger.live_cas_hashes() == {"d" * 64}
    assert ledger.check_integrity() is True


def test_gc_helpers_fail_after_ledger_close(ledger: Ledger) -> None:
    ledger.close()
    with pytest.raises(LedgerError):
        ledger.live_cas_hashes()
    with pytest.raises(LedgerError):
        ledger.list_artifacts()
    with pytest.raises(LedgerError):
        ledger.prune_unreferenced_artifacts(dry_run=True)
