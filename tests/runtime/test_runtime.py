"""Runtime engine: execution, cache/resume, retries, parallelism, cancellation."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

from struaxis import JSON, File, Value, node
from struaxis.artifacts.store import ArtifactStore
from struaxis.core.errors import DagValidationError, RetryableError
from struaxis.core.pipeline import Pipeline
from struaxis.runtime.engine import CancelToken, Engine


def _engine(tmp_path: Path, **kwargs) -> Engine:
    return Engine(home=tmp_path / ".struaxis", workspace=tmp_path, **kwargs)


def _two_node_pipeline(*, suffix: str = "!", fail_second: bool = False, state_file: Path | None = None):
    calls = {"double": 0, "render": 0}

    @node(name="double", inputs={"n": Value}, outputs={"out": JSON})
    def double(ctx, inputs, config):
        calls["double"] += 1
        return {"out": {"value": inputs["n"] * 2}}

    @node(
        name="render",
        inputs={"data": JSON},
        outputs={"text": File},
        config_keys=["suffix"],
    )
    def render(ctx, inputs, config):
        calls["render"] += 1
        if fail_second and state_file is not None and not state_file.exists():
            state_file.write_text("failed-once")
            raise ValueError("boom")
        payload = json.loads(ctx.artifacts.read_bytes(inputs["data"]))
        path = ctx.output_path("text")
        path.write_text(f"value={payload['value']}{config['suffix']}", encoding="utf-8")
        return {"text": path}

    pipeline = Pipeline(
        name="arithmetic",
        nodes=[double, render],
        inputs={"n": Value},
        bindings={"double.n": "n", "render.data": "double.out"},
        config={"suffix": suffix},
    )
    return pipeline, calls


def test_run_executes_bindings_and_records_outputs(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline()
        result = engine.run(pipeline, inputs={"n": 21})
        assert result.status == "succeeded"
        assert result.ok
        assert result.node_states == {"double": "succeeded", "render": "succeeded"}
        assert calls == {"double": 1, "render": 1}
        run = engine.ledger.get_run(result.run_id)
        assert run is not None and run["status"] == "succeeded"
        nodes = {row["node_name"]: row for row in engine.ledger.list_node_runs(result.run_id)}
        assert nodes["render"]["cache_key"] != nodes["double"]["cache_key"]
        render_outputs = engine.ledger.list_outputs(nodes["render"]["node_run_id"])
        assert [o["name"] for o in render_outputs] == ["text"]
        assert render_outputs[0]["storage"] == "cas"
        store = ArtifactStore(engine.home / "artifacts", workspace=tmp_path)
        from struaxis.artifacts.refs import ArtifactRef

        artifact = ArtifactRef.from_dict({k: render_outputs[0][k] for k in (
            "sha256", "size", "media_type", "logical_name", "relative_path", "storage", "meta"
        )})
        assert store.read_bytes(artifact).decode() == "value=42!"
        assert engine.ledger.sum_usage(result.run_id)["calls"] == 0
    finally:
        engine.close()


def test_second_run_hits_cache_without_executing_nodes(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline()
        first = engine.run(pipeline, inputs={"n": 5})
        second = engine.run(pipeline, inputs={"n": 5})
        assert first.status == second.status == "succeeded"
        assert calls == {"double": 1, "render": 1}
        assert sorted(second.cached_nodes) == ["double", "render"]
        assert second.run_id != first.run_id
        rows = engine.ledger.list_node_runs(second.run_id)
        assert all(r["status"] == "succeeded" for r in rows)
        assert all(r["cached_from_node_run_id"] is not None for r in rows)
        assert all(not engine.ledger.list_attempts(r["node_run_id"]) for r in rows)
        # cached outputs are linked into the new run and materialized on disk
        outputs = {
            r["node_name"]: engine.ledger.list_outputs(r["node_run_id"]) for r in rows
        }
        assert outputs["render"][0]["name"] == "text"
        work_text = engine.home / "work" / second.run_id / "render" / "outputs" / "text"
        assert work_text.read_text(encoding="utf-8") == "value=10!"
    finally:
        engine.close()


def test_force_and_no_cache_override_cache(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline()
        first = engine.run(pipeline, inputs={"n": 3})
        forced = engine.run(pipeline, inputs={"n": 3}, force_nodes=["double"])
        assert forced.status == "succeeded"
        # double re-ran; render's cache key is unchanged because content hash is unchanged
        assert calls == {"double": 2, "render": 1}
        assert forced.cached_nodes == ["render"]
        assert calls["double"] == 2
        all_forced = engine.run(pipeline, inputs={"n": 3}, force=True)
        assert all_forced.status == "succeeded"
        assert calls == {"double": 3, "render": 2}
        no_cache = engine.run(pipeline, inputs={"n": 3}, no_cache=True)
        assert no_cache.status == "succeeded"
        assert calls == {"double": 4, "render": 3}
        assert first.run_id != no_cache.run_id
    finally:
        engine.close()


def test_config_keys_control_cache_invalidation(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline(suffix="!")
        engine.run(pipeline, inputs={"n": 4})
        # unlisted config key does not invalidate any cache key
        pipeline_ignored = Pipeline(
            name=pipeline.name,
            nodes=list(pipeline.nodes),  # type: ignore[attr-defined]
            inputs={"n": Value},
            bindings={"double.n": "n", "render.data": "double.out"},
            config={"suffix": "!", "unlisted": "changed"},
        )
        same = engine.run(pipeline_ignored, inputs={"n": 4})
        assert sorted(same.cached_nodes) == ["double", "render"]
        # listed config key invalidates render only in a fresh content chain? It changes
        # render output; double stays cached.
        changed = engine.run(pipeline_ignored, inputs={"n": 4}, config={"suffix": "?"})
        assert changed.status == "succeeded"
        assert changed.cached_nodes == ["double"]
        assert calls == {"double": 1, "render": 2}
        row = engine.ledger.get_node_run(changed.run_id, "render")
        assert row is not None
        from struaxis.artifacts.refs import ArtifactRef

        out = engine.ledger.list_outputs(row["node_run_id"])[0]
        ref = ArtifactRef(
            sha256=out["sha256"], size=out["size"], media_type=out["media_type"],
            logical_name=out["logical_name"], relative_path=out["relative_path"],
            storage=out["storage"], meta=out["meta"],
        )
        assert engine.artifacts.read_bytes(ref).decode() == "value=8?"
    finally:
        engine.close()


def test_corrupt_cached_artifact_forces_reexecution(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline()
        first = engine.run(pipeline, inputs={"n": 6})
        row = engine.ledger.get_node_run(first.run_id, "render")
        out = engine.ledger.list_outputs(row["node_run_id"])[0]
        blob = engine.artifacts.blob_path(out["sha256"])
        blob.write_bytes(b"tampered")
        second = engine.run(pipeline, inputs={"n": 6})
        assert second.status == "succeeded"
        assert "render" not in second.cached_nodes
        assert calls["render"] == 2
        new_row = engine.ledger.get_node_run(second.run_id, "render")
        new_out = engine.ledger.list_outputs(new_row["node_run_id"])[0]
        assert new_out["sha256"] == out["sha256"]
        assert engine.artifacts.blob_path(new_out["sha256"]).read_bytes() == b"value=12!"
    finally:
        engine.close()


def test_reference_output_hash_lock_and_recreation(tmp_path):
    engine = _engine(tmp_path)
    try:
        calls = {"n": 0}

        @node(name="big", outputs={"data": File})
        def big(ctx, inputs, config):
            calls["n"] += 1
            out = ctx.workspace / "exports" / "big.bin"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"big-" + bytes([calls["n"]]))
            ctx.reference_output("data")
            return {"data": out}

        pipeline = Pipeline(name="refs", nodes=[big])
        first = engine.run(pipeline)
        assert first.status == "succeeded"
        row = engine.ledger.get_node_run(first.run_id, "big")
        out = engine.ledger.list_outputs(row["node_run_id"])[0]
        assert out["storage"] == "reference"
        assert out["relative_path"] == "exports/big.bin"
        from struaxis.artifacts.refs import ArtifactRef

        ref = ArtifactRef(
            sha256=out["sha256"], size=out["size"], media_type=out["media_type"],
            logical_name=out["logical_name"], relative_path=out["relative_path"],
            storage=out["storage"], meta=out["meta"],
        )
        assert not engine.artifacts.blob_path(ref.sha256).exists()
        second = engine.run(pipeline)
        assert second.cached_nodes == ["big"]
        assert calls["n"] == 1
        # losing a reference file invalidates the cache and rebuilds it
        (tmp_path / "exports" / "big.bin").unlink()
        third = engine.run(pipeline)
        assert third.status == "succeeded"
        assert third.cached_nodes == []
        assert calls["n"] == 2
    finally:
        engine.close()


def test_retryable_errors_are_retried_with_backoff(tmp_path):
    sleeps: list[float] = []
    engine = Engine(
        home=tmp_path / ".struaxis",
        workspace=tmp_path,
        sleep=sleeps.append,
        jitter=lambda: 0.0,
    )
    try:
        attempts = {"n": 0}

        @node(name="flaky", outputs={"ok": JSON}, retries=2)
        def flaky(ctx, inputs, config):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RetryableError(f"try {attempts['n']} failed")
            return {"ok": {"attempt": ctx.attempt}}

        pipeline = Pipeline(name="retry", nodes=[flaky])
        result = engine.run(pipeline)
        assert result.status == "succeeded"
        assert attempts["n"] == 3
        assert sleeps == [0.5, 1.0]
        row = engine.ledger.get_node_run(result.run_id, "flaky")
        history = engine.ledger.list_attempts(row["node_run_id"])
        assert [a["status"] for a in history] == ["failed", "failed", "succeeded"]
        assert [a["attempt"] for a in history] == [1, 2, 3]
    finally:
        engine.close()


def test_non_retryable_failure_stops_and_redacts(tmp_path):
    engine = _engine(tmp_path, secrets=("hunter2-secret",))
    try:
        attempts = {"n": 0}

        @node(name="bad", outputs={"out": JSON}, retries=3)
        def bad(ctx, inputs, config):
            attempts["n"] += 1
            raise ValueError("token=hunter2-secret failed")

        pipeline = Pipeline(name="bad-pipe", nodes=[bad])
        result = engine.run(pipeline)
        assert result.status == "failed"
        assert attempts["n"] == 1
        row = engine.ledger.get_node_run(result.run_id, "bad")
        assert "hunter2-secret" not in (row["error"] or "")
        assert "[REDACTED]" in row["error"]
        assert "hunter2-secret" not in json.dumps(engine.ledger.list_events(result.run_id))
        log_path = engine.home / "logs" / result.run_id / "bad.log"
        assert not log_path.exists() or "hunter2-secret" not in log_path.read_text()
    finally:
        engine.close()


def test_retry_exhaustion_fails_after_configured_attempts(tmp_path):
    engine = Engine(home=tmp_path / ".struaxis", workspace=tmp_path, sleep=lambda s: None, jitter=lambda: 0.0)
    try:
        attempts = {"n": 0}

        @node(name="never", outputs={"out": JSON}, retries=2)
        def never(ctx, inputs, config):
            attempts["n"] += 1
            raise RetryableError("nope")

        result = engine.run(Pipeline(name="exhaust", nodes=[never]))
        assert result.status == "failed"
        assert attempts["n"] == 3
        row = engine.ledger.get_node_run(result.run_id, "never")
        assert len(engine.ledger.list_attempts(row["node_run_id"])) == 3
    finally:
        engine.close()


def test_parallel_nodes_and_resource_locks(tmp_path):
    engine = _engine(tmp_path)
    try:
        barrier = threading.Barrier(2, timeout=5)
        state = {"active": 0, "peak": 0, "lock_active": 0, "lock_peak": 0}
        guard = threading.Lock()

        def _enter(resource: str):
            with guard:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                if resource == "shared":
                    state["lock_active"] += 1
                    state["lock_peak"] = max(state["lock_peak"], state["lock_active"])

        def _exit(resource: str):
            with guard:
                state["active"] -= 1
                if resource == "shared":
                    state["lock_active"] -= 1

        @node(name="p1", outputs={"out": JSON}, resources=["cpu:a"])
        def p1(ctx, inputs, config):
            _enter("a")
            barrier.wait()
            _exit("a")
            return {"out": {"n": 1}}

        @node(name="p2", outputs={"out": JSON}, resources=["cpu:b"])
        def p2(ctx, inputs, config):
            _enter("b")
            barrier.wait()
            _exit("b")
            return {"out": {"n": 2}}

        pipe = Pipeline(name="parallel", nodes=[p1, p2], max_parallel=2)
        res = engine.run(pipe)
        assert res.status == "succeeded"
        assert state["peak"] == 2

        @node(name="s1", outputs={"out": JSON}, resources=["shared"])
        def s1(ctx, inputs, config):
            _enter("shared")
            time.sleep(0.08)
            _exit("shared")
            return {"out": {"n": 1}}

        @node(name="s2", outputs={"out": JSON}, resources=["shared"])
        def s2(ctx, inputs, config):
            _enter("shared")
            time.sleep(0.08)
            _exit("shared")
            return {"out": {"n": 2}}

        pipe2 = Pipeline(name="locked", nodes=[s1, s2], max_parallel=2)
        res2 = engine.run(pipe2)
        assert res2.status == "succeeded"
        assert state["lock_peak"] == 1
    finally:
        engine.close()


def test_fail_fast_pauses_and_non_fail_fast_skips_dependents(tmp_path):
    engine = _engine(tmp_path)
    try:
        @node(name="a_bad", outputs={"out": JSON})
        def a_bad(ctx, inputs, config):
            raise ValueError("broken")

        @node(name="b_good", outputs={"out": JSON})
        def b_good(ctx, inputs, config):
            return {"out": {"ok": True}}

        @node(name="c_after_bad", inputs={"x": JSON}, outputs={"out": JSON})
        def c_after_bad(ctx, inputs, config):
            return {"out": {"after": True}}

        bindings = {"c_after_bad.x": "a_bad.out"}
        strict = Pipeline(name="strict", nodes=[a_bad, b_good, c_after_bad], bindings=bindings, max_parallel=1, fail_fast=True)
        res = engine.run(strict)
        assert res.status == "failed"
        assert res.node_states["a_bad"] == "failed"
        assert res.node_states["b_good"] == "pending"
        assert res.node_states["c_after_bad"] == "pending"

        relaxed = Pipeline(name="relaxed", nodes=[a_bad, b_good, c_after_bad], bindings=bindings, max_parallel=1, fail_fast=False)
        res2 = engine.run(relaxed)
        assert res2.status == "failed"
        assert res2.node_states["a_bad"] == "failed"
        assert res2.node_states["b_good"] == "succeeded"
        assert res2.node_states["c_after_bad"] == "cancelled"
    finally:
        engine.close()


def test_dag_validation_happens_before_execution(tmp_path):
    engine = _engine(tmp_path)
    try:
        @node(name="a", outputs={"out": JSON})
        def a(ctx, inputs, config):
            return {"out": 1}

        @node(name="b", inputs={"x": JSON}, outputs={"out": JSON})
        def b(ctx, inputs, config):
            return {"out": 2}

        with pytest.raises(DagValidationError):
            engine.run(Pipeline(name="bad", nodes=[a], bindings={"a.missing": "x"}))
        assert engine.ledger.list_runs() == []
    finally:
        engine.close()


def test_resume_retries_failed_node_in_same_run(tmp_path):
    engine = _engine(tmp_path)
    try:
        state_file = tmp_path / "state.flag"
        pipeline, calls = _two_node_pipeline(state_file=state_file, fail_second=True)
        first = engine.run(pipeline, inputs={"n": 8})
        assert first.status == "failed"
        assert first.node_states["render"] == "failed"
        row = engine.ledger.get_node_run(first.run_id, "render")
        assert row is not None
        resumed = engine.resume(first.run_id, pipeline, inputs={"n": 8})
        assert resumed.status == "succeeded"
        assert resumed.run_id == first.run_id
        assert calls == {"double": 1, "render": 2}
        row2 = engine.ledger.get_node_run(first.run_id, "render")
        assert row2["node_run_id"] == row["node_run_id"]
        assert [a["status"] for a in engine.ledger.list_attempts(row["node_run_id"])] == [
            "failed",
            "succeeded",
        ]
        # resuming a fully successful run is a no-op
        before = len(engine.ledger.list_attempts(row["node_run_id"]))
        again = engine.resume(first.run_id, pipeline, inputs={"n": 8})
        assert again.status == "succeeded"
        assert len(engine.ledger.list_attempts(row["node_run_id"])) == before
        assert calls == {"double": 1, "render": 2}
    finally:
        engine.close()


def test_resume_detects_drift_and_reruns(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, calls = _two_node_pipeline(suffix="!")
        first = engine.run(pipeline, inputs={"n": 2})
        assert first.status == "succeeded"
        drifted = engine.resume(first.run_id, pipeline, inputs={"n": 2}, config={"suffix": "DRIFT"})
        assert drifted.status == "succeeded"
        assert calls == {"double": 1, "render": 2}
        events = engine.ledger.list_events(first.run_id)
        assert any(e["event_type"] == "node_drift" for e in events)
        row = engine.ledger.get_node_run(first.run_id, "render")
        from struaxis.artifacts.refs import ArtifactRef

        out = engine.ledger.list_outputs(row["node_run_id"])[0]
        ref = ArtifactRef(
            sha256=out["sha256"], size=out["size"], media_type=out["media_type"],
            logical_name=out["logical_name"], relative_path=out["relative_path"],
            storage=out["storage"], meta=out["meta"],
        )
        assert engine.artifacts.read_bytes(ref).decode() == "value=4DRIFT"
    finally:
        engine.close()


def test_cancel_token_marks_pending_nodes_cancelled(tmp_path):
    engine = _engine(tmp_path)
    try:
        called = {"n": 0}

        @node(name="work", outputs={"out": JSON})
        def work(ctx, inputs, config):
            called["n"] += 1
            return {"out": {"ok": True}}

        token = CancelToken()
        token.cancel("user cancelled")
        result = engine.run(Pipeline(name="cancel", nodes=[work]), cancel_token=token)
        assert result.status == "cancelled"
        assert called["n"] == 0
        assert result.node_states["work"] == "cancelled"
    finally:
        engine.close()


def test_subprocess_executor_round_trip_and_cache(tmp_path, monkeypatch):
    module_path = tmp_path / "worker_math.py"
    module_path.write_text(
        "def double(ctx, inputs, config):\n"
        "    return {'out': {'value': inputs['n'] * 2, 'pid': __import__('os').getpid()}}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    mod = importlib.import_module("worker_math")
    try:
        spec = node(
            name="sub_double",
            inputs={"n": Value},
            outputs={"out": JSON},
            executor="subprocess",
        )(mod.double)
        pipeline = Pipeline(
            name="sub",
            nodes=[spec],
            inputs={"n": Value},
            bindings={"sub_double.n": "n"},
        )
        engine = _engine(tmp_path)
        try:
            first = engine.run(pipeline, inputs={"n": 11})
            assert first.status == "succeeded", first.errors
            row = engine.ledger.get_node_run(first.run_id, "sub_double")
            out = engine.ledger.list_outputs(row["node_run_id"])[0]
            from struaxis.artifacts.refs import ArtifactRef

            ref = ArtifactRef(
                sha256=out["sha256"], size=out["size"], media_type=out["media_type"],
                logical_name=out["logical_name"], relative_path=out["relative_path"],
                storage=out["storage"], meta=out["meta"],
            )
            payload = json.loads(engine.artifacts.read_bytes(ref))
            assert payload["value"] == 22
            assert payload["pid"] != __import__("os").getpid()
            second = engine.run(pipeline, inputs={"n": 11})
            assert second.cached_nodes == ["sub_double"]
        finally:
            engine.close()
    finally:
        sys.modules.pop("worker_math", None)


def test_status_and_artifacts_returned_by_engine(tmp_path):
    engine = _engine(tmp_path)
    try:
        pipeline, _ = _two_node_pipeline()
        result = engine.run(pipeline, inputs={"n": 1})
        assert result.status == "succeeded"
        assert result.outputs["render"]["text"].logical_name == "text"
        info = engine.status(result.run_id)
        assert info["run"]["run_id"] == result.run_id
        assert len(info["nodes"]) == 2
        assert engine.status()["runs"][0]["run_id"] == result.run_id
    finally:
        engine.close()
