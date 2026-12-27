"""Engine features: explain/cache dependencies, timeouts and partial execution."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
import time
from pathlib import Path

import pytest

from struaxis import JSON, File, Value, node
from struaxis.artifacts.refs import ArtifactRef, hash_json
from struaxis.core.errors import DagValidationError
from struaxis.core.pipeline import Pipeline
from struaxis.runtime.engine import Engine

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _engine(tmp_path: Path, **kwargs) -> Engine:
    return Engine(home=tmp_path / ".struaxis", workspace=tmp_path, **kwargs)


def _artifact_ref_from_row(row: dict) -> ArtifactRef:
    return ArtifactRef.from_dict(row)


def _read_journal_output(engine: Engine, run_id: str, node_name: str, output_name: str = "out"):
    row = engine.ledger.get_node_run(run_id, node_name)
    assert row is not None
    outputs = engine.ledger.list_outputs(row["node_run_id"])
    match = next(item for item in outputs if item["name"] == output_name)
    ref = _artifact_ref_from_row(match)
    return json.loads(engine.artifacts.read_bytes(ref, workspace=engine.workspace))


# ---------------------------------------------------------------------------
# Explain / automatic cache dependencies
# ---------------------------------------------------------------------------


def test_engine_explain_components_files_env_redaction_and_cache_keys(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "src").mkdir()
    (workspace / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (workspace / "src" / "b.py").write_text("B = 2\n", encoding="utf-8")
    (workspace / "config.toml").write_text("factor = 3\n", encoding="utf-8")

    @node(
        name="work",
        inputs={"x": Value},
        outputs={"out": JSON},
        config_keys=["factor", "api_key"],
        source_files=["src/*.py", "missing.txt"],
        config_files=["config.toml"],
        env_keys=["STRUAXIS_EXPLAIN_ENV", "STRUAXIS_EXPLAIN_MISSING"],
        timeout_seconds=5,
    )
    def work(ctx, inputs, config):
        return {"out": {"x": inputs["x"] * config.get("factor", 1)}}

    pipeline = Pipeline(
        name="explain",
        nodes=[work],
        inputs={"x": Value},
        bindings={"work.x": "x"},
        config={"factor": 3, "api_key": "super-secret-config-value", "unused": "ignored"},
    )
    environ = {"STRUAXIS_EXPLAIN_ENV": "raw-env-secret-value"}
    engine = Engine(
        home=tmp_path / ".home",
        workspace=workspace,
        environ=environ,
        secrets=("super-secret-config-value", "raw-env-secret-value"),
    )
    try:
        info = engine.explain(pipeline, "work", inputs={"x": 2})
        assert HEX64.match(info["cache_key"])
        assert info["reason"] is None
        assert info["node"] == "work"

        components = info["components"]
        assert components["name"] == "work"
        assert components["version"] == "1"
        assert components["source_fingerprint"] == work.source_fingerprint
        assert components["executor"] == "local"
        assert components["timeout_seconds"] == 5.0

        source_files = components["source_files"]
        assert [entry["path"] for entry in source_files] == [
            "src/a.py",
            "src/b.py",
            "missing.txt",
        ]
        assert source_files[0]["missing"] is False
        assert source_files[0]["sha"] == source_files[0]["sha256"]
        assert (
            source_files[0]["sha"]
            == hashlib.sha256((workspace / "src" / "a.py").read_bytes()).hexdigest()
        )
        assert source_files[2]["missing"] is True
        assert source_files[2]["sha"] is None
        assert source_files[2]["sha256"] is None

        config_files = components["config_files"]
        assert len(config_files) == 1
        assert config_files[0]["path"] == "config.toml"
        assert config_files[0]["missing"] is False
        assert (
            config_files[0]["sha"]
            == hashlib.sha256((workspace / "config.toml").read_bytes()).hexdigest()
        )

        env_entries = {entry["name"]: entry for entry in components["env_keys"]}
        assert env_entries["STRUAXIS_EXPLAIN_ENV"] == {
            "name": "STRUAXIS_EXPLAIN_ENV",
            "present": True,
            "sha256": hashlib.sha256(b"raw-env-secret-value").hexdigest(),
        }
        assert env_entries["STRUAXIS_EXPLAIN_MISSING"] == {
            "name": "STRUAXIS_EXPLAIN_MISSING",
            "present": False,
            "sha256": None,
        }

        assert components["config"]["factor"] == 3
        assert components["config"]["api_key"] == "[REDACTED]"
        assert "unused" not in components["config"]

        input_info = components["inputs"]["x"]
        assert input_info["binding"] == "x"
        assert input_info["status"] == "resolved"
        assert input_info["source"] == "pipeline_input"
        assert input_info["kind"] == "value"
        assert input_info["sha"] == hash_json(2)
        assert input_info["sha256"] == hash_json(2)

        assert info["cache_policy"]["cache"] is True
        assert info["cache_policy"]["cache_enabled"] is True
        assert info["cache_policy"]["schema"] == components["schema"]

        rendered = json.dumps(info)
        assert "raw-env-secret-value" not in rendered
        assert "super-secret-config-value" not in rendered

        expected_key = engine.cache_key(
            work,
            config=pipeline.config,
            resolved_inputs={"x": 2},
        )
        assert info["cache_key"] == expected_key

        (workspace / "src" / "a.py").write_text("A = 999\n", encoding="utf-8")
        changed_file = engine.explain(pipeline, "work", inputs={"x": 2})
        assert changed_file["cache_key"] != info["cache_key"]

        (workspace / "missing.txt").write_text("appeared\n", encoding="utf-8")
        appeared = engine.explain(pipeline, "work", inputs={"x": 2})
        assert appeared["cache_key"] != changed_file["cache_key"]
        assert appeared["components"]["source_files"][2]["missing"] is False

        environ["STRUAXIS_EXPLAIN_ENV"] = "different-raw-secret"
        changed_env = engine.explain(pipeline, "work", inputs={"x": 2})
        assert changed_env["cache_key"] != appeared["cache_key"]
        assert changed_env["components"]["env_keys"][0]["sha256"] == hashlib.sha256(
            b"different-raw-secret"
        ).hexdigest()
        assert "different-raw-secret" not in json.dumps(changed_env)
    finally:
        engine.close()


def test_engine_cache_key_includes_file_config_and_env_dependencies(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = workspace / "helper.py"
    source.write_text("x = 1\n", encoding="utf-8")
    config_file = workspace / "cfg.txt"
    config_file.write_text("cfg=1\n", encoding="utf-8")
    environ = {"CACHE_ENV_KEY": "one"}

    @node(
        name="dep",
        outputs={"out": JSON},
        config_keys=["factor"],
        source_files=["helper.py"],
        config_files=["cfg.txt"],
        env_keys=["CACHE_ENV_KEY"],
    )
    def dep(ctx, inputs, config):
        return {"out": {"v": config["factor"]}}

    engine = Engine(
        home=tmp_path / ".home", workspace=workspace, environ=environ
    )
    try:
        base_config = {"factor": 1}
        key1 = engine.cache_key(dep, config=base_config, resolved_inputs={})
        assert HEX64.match(key1)
        assert key1 == engine.cache_key(dep, config=base_config, resolved_inputs={})

        source.write_text("x = 2\n", encoding="utf-8")
        key2 = engine.cache_key(dep, config=base_config, resolved_inputs={})
        assert key2 != key1

        config_file.write_text("cfg=2\n", encoding="utf-8")
        key3 = engine.cache_key(dep, config=base_config, resolved_inputs={})
        assert key3 != key2

        environ["CACHE_ENV_KEY"] = "two"
        key4 = engine.cache_key(dep, config=base_config, resolved_inputs={})
        assert key4 != key3

        del environ["CACHE_ENV_KEY"]
        key5 = engine.cache_key(dep, config=base_config, resolved_inputs={})
        assert key5 != key4
    finally:
        engine.close()


def test_engine_explain_pending_upstream_and_unknown_nodes(tmp_path):
    calls = {"a": 0}

    @node(name="a", outputs={"out": JSON})
    def a(ctx, inputs, config):
        calls["a"] += 1
        return {"out": {"value": 1}}

    @node(name="b", inputs={"x": JSON}, outputs={"out": JSON}, timeout_seconds=2)
    def b(ctx, inputs, config):
        return {"out": inputs["x"]}

    pipeline = Pipeline(
        name="pending",
        nodes=[a, b],
        bindings={"b.x": "a.out"},
    )
    engine = _engine(tmp_path)
    try:
        info = engine.explain(pipeline, "b")
        assert info["cache_key"] is None
        assert info["reason"] is not None
        assert "pending" in info["reason"]
        assert calls["a"] == 0
        assert engine.ledger.list_runs() == []

        input_info = info["components"]["inputs"]["x"]
        assert input_info["binding"] == "a.out"
        assert input_info["status"] == "pending"
        assert input_info["source"] == "upstream"
        assert input_info["upstream_node"] == "a"
        assert input_info["upstream_output"] == "out"
        assert "reason" in input_info

        info_a = engine.explain(pipeline, "a")
        assert HEX64.match(info_a["cache_key"])
        assert info_a["components"]["inputs"] == {}

        with pytest.raises(DagValidationError):
            engine.explain(pipeline, "missing")
        with pytest.raises(DagValidationError):
            engine.explain(pipeline, "")
    finally:
        engine.close()


def test_engine_explain_validates_pipeline_inputs(tmp_path):
    @node(name="needs", inputs={"x": File}, outputs={"out": JSON})
    def needs(ctx, inputs, config):
        return {"out": 1}

    pipeline = Pipeline(
        name="inputs",
        nodes=[needs],
        inputs={"x": File},
        bindings={"needs.x": "x"},
    )
    engine = _engine(tmp_path)
    try:
        with pytest.raises(DagValidationError):
            engine.explain(pipeline, "needs")
        with pytest.raises(DagValidationError):
            engine.explain(pipeline, "needs", inputs={"unknown": 1})
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Per-node timeout
# ---------------------------------------------------------------------------


def test_local_node_timeout_fails_promptly_and_records_failed_attempt(tmp_path):
    @node(name="slow", outputs={"out": JSON}, timeout_seconds=0.05)
    def slow(ctx, inputs, config):
        time.sleep(1.0)
        return {"out": {"ok": True}}

    engine = _engine(tmp_path)
    try:
        started = time.perf_counter()
        result = engine.run(Pipeline(name="timeout", nodes=[slow]))
        elapsed = time.perf_counter() - started
        assert result.status == "failed"
        assert elapsed < 0.7
        assert "timed out" in result.errors["slow"]
        row = engine.ledger.get_node_run(result.run_id, "slow")
        assert row is not None and row["status"] == "failed"
        attempts = engine.ledger.list_attempts(row["node_run_id"])
        assert [attempt["status"] for attempt in attempts] == ["failed"]
        assert "timed out" in (attempts[0]["error"] or "")
    finally:
        engine.close()


def test_local_node_succeeds_under_timeout(tmp_path):
    @node(name="quick", outputs={"out": JSON}, timeout_seconds=1.0)
    def quick(ctx, inputs, config):
        time.sleep(0.01)
        return {"out": {"ok": True}}

    engine = _engine(tmp_path)
    try:
        result = engine.run(Pipeline(name="under", nodes=[quick]))
        assert result.status == "succeeded"
        assert _read_journal_output(engine, result.run_id, "quick") == {"ok": True}
    finally:
        engine.close()


def test_timeout_retries_follow_node_retry_policy(tmp_path):
    sleep_calls: list[float] = []
    engine = Engine(
        home=tmp_path / ".struaxis",
        workspace=tmp_path,
        sleep=sleep_calls.append,
        jitter=lambda: 0.0,
    )
    try:
        attempts = {"n": 0}

        @node(name="slow_retry", outputs={"out": JSON}, retries=2, timeout_seconds=0.05)
        def slow_retry(ctx, inputs, config):
            attempts["n"] += 1
            time.sleep(0.5)
            return {"out": {"ok": True}}

        result = engine.run(Pipeline(name="retry-timeout", nodes=[slow_retry]))
        assert result.status == "failed"
        assert attempts["n"] == 3
        assert sleep_calls == [0.5, 1.0]
        error = result.errors["slow_retry"]
        assert "timed out" in error
        assert "after 3 attempts" in error
        row = engine.ledger.get_node_run(result.run_id, "slow_retry")
        attempts_rows = engine.ledger.list_attempts(row["node_run_id"])
        assert [attempt["status"] for attempt in attempts_rows] == [
            "failed",
            "failed",
            "failed",
        ]
    finally:
        engine.close()


def test_timeout_then_success_on_retry(tmp_path):
    engine = Engine(
        home=tmp_path / ".struaxis",
        workspace=tmp_path,
        sleep=lambda _seconds: None,
        jitter=lambda: 0.0,
    )
    try:
        @node(name="flaky_timeout", outputs={"out": JSON}, retries=1, timeout_seconds=0.05)
        def flaky_timeout(ctx, inputs, config):
            if ctx.attempt == 1:
                time.sleep(0.5)
            return {"out": {"attempt": ctx.attempt}}

        result = engine.run(Pipeline(name="timeout-retry", nodes=[flaky_timeout]))
        assert result.status == "succeeded"
        assert _read_journal_output(engine, result.run_id, "flaky_timeout") == {"attempt": 2}
        row = engine.ledger.get_node_run(result.run_id, "flaky_timeout")
        statuses = [attempt["status"] for attempt in engine.ledger.list_attempts(row["node_run_id"])]
        assert statuses == ["failed", "succeeded"]
    finally:
        engine.close()


def test_custom_executor_timeout_and_success(tmp_path):
    engine = Engine(
        home=tmp_path / ".struaxis",
        workspace=tmp_path,
        executors={
            "slow_custom": lambda spec, ctx, inputs, config: time.sleep(1.0),
            "fast_custom": lambda spec, ctx, inputs, config: {"out": {"value": 7}},
        },
    )
    try:

        @node(name="custom_slow", outputs={"out": JSON}, executor="slow_custom", timeout_seconds=0.05)
        def custom_slow(ctx, inputs, config):
            return {"out": {"unreachable": True}}

        started = time.perf_counter()
        result = engine.run(Pipeline(name="custom-timeout", nodes=[custom_slow]))
        elapsed = time.perf_counter() - started
        assert result.status == "failed"
        assert elapsed < 0.7
        assert "timed out" in result.errors["custom_slow"]

        @node(name="custom_fast", outputs={"out": JSON}, executor="fast_custom", timeout_seconds=1.0)
        def custom_fast(ctx, inputs, config):
            return {"out": {"unreachable": True}}

        result2 = engine.run(Pipeline(name="custom-ok", nodes=[custom_fast]))
        assert result2.status == "succeeded"
        assert _read_journal_output(engine, result2.run_id, "custom_fast") == {"value": 7}
    finally:
        engine.close()


def test_subprocess_timeout_terminates_worker(tmp_path, monkeypatch):
    module_path = tmp_path / "slow_worker_mod.py"
    module_path.write_text(
        "import time\n"
        "\n"
        "def slow(ctx, inputs, config):\n"
        "    time.sleep(10)\n"
        "    return {'out': {'ok': True}}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("slow_worker_mod", None)
    try:
        mod = importlib.import_module("slow_worker_mod")
        spec = node(
            name="sub_slow",
            outputs={"out": JSON},
            executor="subprocess",
            timeout_seconds=0.4,
        )(mod.slow)
        engine = _engine(tmp_path)
        try:
            started = time.perf_counter()
            result = engine.run(Pipeline(name="sub-timeout", nodes=[spec]))
            elapsed = time.perf_counter() - started
            assert result.status == "failed"
            assert elapsed < 4.0
            assert "timed out" in result.errors["sub_slow"]
            row = engine.ledger.get_node_run(result.run_id, "sub_slow")
            assert row is not None and row["status"] == "failed"
            attempts = engine.ledger.list_attempts(row["node_run_id"])
            assert [attempt["status"] for attempt in attempts] == ["failed"]
        finally:
            engine.close()
    finally:
        sys.modules.pop("slow_worker_mod", None)


# ---------------------------------------------------------------------------
# Selective / partial execution
# ---------------------------------------------------------------------------


def _selection_pipeline(tmp_path: Path, *, fail_b: bool = False, fail_c: bool = False):
    calls = {"a": 0, "b": 0, "c": 0, "d": 0}
    flag = tmp_path / "failure.flag"

    @node(name="a", inputs={"n": Value}, outputs={"out": JSON})
    def a(ctx, inputs, config):
        calls["a"] += 1
        return {"out": {"value": inputs["n"] + 1}}

    @node(name="b", inputs={"up": JSON}, outputs={"out": JSON})
    def b(ctx, inputs, config):
        calls["b"] += 1
        if fail_b and not flag.exists():
            flag.write_text("failed")
            raise ValueError("b exploded")
        data = json.loads(ctx.artifacts.read_bytes(inputs["up"]))
        return {"out": {"value": data["value"] * 2}}

    @node(name="c", inputs={"up": JSON}, outputs={"out": JSON})
    def c(ctx, inputs, config):
        calls["c"] += 1
        if fail_c and not flag.exists():
            flag.write_text("failed")
            raise ValueError("c exploded")
        data = json.loads(ctx.artifacts.read_bytes(inputs["up"]))
        return {"out": {"value": data["value"] + 10}}

    @node(name="d", outputs={"out": JSON})
    def d(ctx, inputs, config):
        calls["d"] += 1
        return {"out": {"value": 99}}

    pipeline = Pipeline(
        name="selection",
        nodes=[a, b, c, d],
        inputs={"n": Value},
        bindings={"a.n": "n", "b.up": "a.out", "c.up": "b.out"},
        max_parallel=1,
    )
    return pipeline, calls


def test_fresh_run_to_nodes_runs_selected_and_ancestors(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        result = engine.run(packet, inputs={"n": 2}, to_nodes=["b"])
        assert result.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 0, "d": 0}
        assert result.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "skipped",
            "d": "skipped",
        }
        rows = engine.ledger.list_node_runs(result.run_id)
        assert sorted(row["node_name"] for row in rows) == ["a", "b"]
        assert "a" in result.outputs and "b" in result.outputs
        assert "c" not in result.outputs and "d" not in result.outputs
    finally:
        engine.close()


def test_fresh_run_only_nodes_isolated_and_explicit_dependencies(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        result = engine.run(packet, inputs={"n": 1}, only_nodes=["d"])
        assert result.status == "succeeded"
        assert calls == {"a": 0, "b": 0, "c": 0, "d": 1}
        assert result.node_states == {
            "a": "skipped",
            "b": "skipped",
            "c": "skipped",
            "d": "succeeded",
        }
        rows = engine.ledger.list_node_runs(result.run_id)
        assert [row["node_name"] for row in rows] == ["d"]

        result2 = engine.run(packet, inputs={"n": 1}, only_nodes=["b", "a"])
        assert result2.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 0, "d": 1}
        assert result2.node_states["c"] == "skipped"
        assert result2.node_states["d"] == "skipped"
    finally:
        engine.close()


def test_fresh_run_from_nodes_includes_descendants(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        result = engine.run(packet, inputs={"n": 3}, from_nodes=["a"])
        assert result.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 1, "d": 0}
        assert result.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "skipped",
        }
    finally:
        engine.close()


def test_fresh_run_selection_missing_upstream_raises_before_creating_run(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        for kwargs in (
            {"only_nodes": ["b"]},
            {"from_nodes": ["b"]},
            {"only_nodes": ["c"]},
        ):
            with pytest.raises(DagValidationError) as excinfo:
                engine.run(packet, inputs={"n": 1}, **kwargs)
            message = str(excinfo.value)
            assert "upstream" in message
            assert "to_nodes" in message or "resume" in message
        assert calls == {"a": 0, "b": 0, "c": 0, "d": 0}
        assert engine.ledger.list_runs() == []
    finally:
        engine.close()


def test_selection_validation_rejects_unknown_and_conflicting_modes(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        for key in ("only_nodes", "from_nodes", "to_nodes"):
            with pytest.raises(DagValidationError):
                engine.run(packet, inputs={"n": 1}, **{key: ["ghost"]})
        with pytest.raises(DagValidationError):
            engine.run(packet, inputs={"n": 1}, only_nodes="a")  # type: ignore[arg-type]
        for kwargs in (
            {"only_nodes": ["a"], "from_nodes": ["a"]},
            {"only_nodes": ["d"], "to_nodes": ["a"]},
            {"from_nodes": ["a"], "to_nodes": ["c"]},
            {"only_nodes": ["d"], "retry_failed": True},
            {"retry_failed": True},
        ):
            with pytest.raises(DagValidationError):
                engine.run(packet, inputs={"n": 1}, **kwargs)
        assert engine.ledger.list_runs() == []
        assert calls == {"a": 0, "b": 0, "c": 0, "d": 0}
    finally:
        engine.close()


def test_resume_only_nodes_reuses_succeeded_upstream_outputs(tmp_path):
    packet, calls = _selection_pipeline(tmp_path, fail_c=True)
    engine = _engine(tmp_path)
    try:
        first = engine.run(packet, inputs={"n": 2})
        assert first.status == "failed"
        assert calls == {"a": 1, "b": 1, "c": 1, "d": 0}
        assert first.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "failed",
            "d": "pending",
        }
        a_row_before = engine.ledger.get_node_run(first.run_id, "a")
        b_row_before = engine.ledger.get_node_run(first.run_id, "b")

        resumed = engine.resume(first.run_id, packet, inputs={"n": 2}, only_nodes=["c"])
        assert resumed.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 2, "d": 0}
        assert resumed.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "skipped",
        }
        assert _read_journal_output(engine, first.run_id, "c") == {"value": 16}
        assert engine.ledger.get_node_run(first.run_id, "a") == a_row_before
        assert engine.ledger.get_node_run(first.run_id, "b") == b_row_before
        c_row = engine.ledger.get_node_run(first.run_id, "c")
        assert [attempt["status"] for attempt in engine.ledger.list_attempts(c_row["node_run_id"])] == [
            "failed",
            "succeeded",
        ]
    finally:
        engine.close()


def test_resume_from_nodes_reuses_unselected_ancestors_and_resumes_selected(tmp_path):
    packet, calls = _selection_pipeline(tmp_path, fail_c=True)
    engine = _engine(tmp_path)
    try:
        first = engine.run(packet, inputs={"n": 2})
        assert first.status == "failed"
        assert calls == {"a": 1, "b": 1, "c": 1, "d": 0}

        resumed = engine.resume(first.run_id, packet, inputs={"n": 2}, from_nodes=["b"])
        assert resumed.status == "succeeded"
        # a is unselected and reused; b is selected but resumed from valid outputs; c re-runs.
        assert calls == {"a": 1, "b": 1, "c": 2, "d": 0}
        assert resumed.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "skipped",
        }
        assert "b" in resumed.resumed_nodes
    finally:
        engine.close()


def test_resume_retry_failed_selects_failed_and_unfinished_descendants(tmp_path):
    packet, calls = _selection_pipeline(tmp_path, fail_b=True)
    engine = _engine(tmp_path)
    try:
        first = engine.run(packet, inputs={"n": 4})
        assert first.status == "failed"
        assert calls == {"a": 1, "b": 1, "c": 0, "d": 0}
        assert first.node_states == {
            "a": "succeeded",
            "b": "failed",
            "c": "pending",
            "d": "pending",
        }

        resumed = engine.resume(first.run_id, packet, inputs={"n": 4}, retry_failed=True)
        assert resumed.status == "succeeded"
        # a succeeded and is reused; b retried; pending c and independent pending d run.
        assert calls == {"a": 1, "b": 2, "c": 1, "d": 1}
        assert resumed.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "succeeded",
        }
        assert _read_journal_output(engine, first.run_id, "c") == {"value": 20}

        again = engine.resume(first.run_id, packet, inputs={"n": 4}, retry_failed=True)
        assert again.status == "succeeded"
        assert calls == {"a": 1, "b": 2, "c": 1, "d": 1}
    finally:
        engine.close()


def test_resume_selection_requires_valid_unselected_upstream_and_unknown_names(tmp_path):
    packet, calls = _selection_pipeline(tmp_path, fail_b=True)
    engine = _engine(tmp_path)
    try:
        first = engine.run(packet, inputs={"n": 1})
        assert first.status == "failed"
        assert calls == {"a": 1, "b": 1, "c": 0, "d": 0}
        run_before = engine.ledger.get_run(first.run_id)

        with pytest.raises(DagValidationError) as excinfo:
            engine.resume(first.run_id, packet, inputs={"n": 1}, only_nodes=["c"])
        assert "b" in str(excinfo.value)
        assert engine.ledger.get_run(first.run_id) == run_before
        assert calls == {"a": 1, "b": 1, "c": 0, "d": 0}

        for kwargs in (
            {"only_nodes": ["ghost"]},
            {"only_nodes": ["c"], "retry_failed": True},
            {"from_nodes": ["b"], "to_nodes": ["c"]},
        ):
            with pytest.raises(DagValidationError):
                engine.resume(first.run_id, packet, inputs={"n": 1}, **kwargs)
        assert engine.ledger.get_run(first.run_id) == run_before
    finally:
        engine.close()


def test_resume_retry_failed_on_fully_succeeded_run_is_noop(tmp_path):
    packet, calls = _selection_pipeline(tmp_path)
    engine = _engine(tmp_path)
    try:
        first = engine.run(packet, inputs={"n": 5})
        assert first.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 1, "d": 1}
        resumed = engine.resume(first.run_id, packet, inputs={"n": 5}, retry_failed=True)
        assert resumed.status == "succeeded"
        assert calls == {"a": 1, "b": 1, "c": 1, "d": 1}
        assert resumed.node_states == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "succeeded",
        }
    finally:
        engine.close()
