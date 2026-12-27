"""Map/fan-out node execution, retries, failure reporting and per-item cache."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from struaxis import JSON, Value, map_node, node
from struaxis.artifacts.refs import ArtifactRef
from struaxis.core.errors import RetryableError
from struaxis.core.pipeline import Pipeline
from struaxis.runtime.engine import Engine


def _engine(tmp_path: Path, **kwargs) -> Engine:
    return Engine(home=tmp_path / ".struaxis", workspace=tmp_path, **kwargs)


def _output_value(engine: Engine, run_id: str, node_name: str, output_name: str):
    row = engine.ledger.get_node_run(run_id, node_name)
    assert row is not None
    outputs = engine.ledger.list_outputs(row["node_run_id"])
    match = next(item for item in outputs if item["name"] == output_name)
    ref = ArtifactRef.from_dict(match)
    return json.loads(engine.artifacts.read_bytes(ref, workspace=engine.workspace))


def test_map_node_preserves_order_and_bounds_concurrency(tmp_path):
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    barrier = threading.Barrier(2, timeout=5)

    @map_node(
        name="double_map",
        inputs={"items": JSON},
        outputs={"results": JSON},
        max_concurrency=2,
    )
    def double_item(ctx, item, config):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        barrier.wait()
        with lock:
            state["active"] -= 1
        return item * 2

    pipeline = Pipeline(
        name="map-order",
        nodes=[double_item],
        inputs={"items": JSON},
        bindings={"double_map.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(pipeline, inputs={"items": [1, 2, 3, 4]})
        assert result.status == "succeeded", result.errors
        assert state["peak"] == 2
        assert _output_value(engine, result.run_id, "double_map", "results") == [2, 4, 6, 8]

        cached = engine.run(pipeline, inputs={"items": [1, 2, 3, 4]})
        assert cached.status == "succeeded"
        assert cached.cached_nodes == ["double_map"]
        assert _output_value(engine, cached.run_id, "double_map", "results") == [2, 4, 6, 8]
    finally:
        engine.close()


def test_map_node_empty_list_and_upstream_artifact_input(tmp_path):
    @node(name="produce", outputs={"out": JSON})
    def produce(ctx, inputs, config):
        return {"out": [1, 2, 3]}

    @map_node(
        name="scale",
        inputs={"values": JSON},
        outputs={"scaled": Value},
        items_input="values",
        results_output="scaled",
        max_concurrency=2,
    )
    def scale(ctx, item, config):
        return item * 10

    @map_node(name="empty_map")
    def empty_map(ctx, item, config):
        return item

    pipeline = Pipeline(
        name="map-upstream",
        nodes=[produce, scale],
        bindings={"scale.values": "produce.out"},
    )
    empty_pipeline = Pipeline(
        name="map-empty",
        nodes=[empty_map],
        inputs={"items": JSON},
        bindings={"empty_map.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(pipeline)
        assert result.status == "succeeded", result.errors
        assert _output_value(engine, result.run_id, "scale", "scaled") == [10, 20, 30]

        empty = engine.run(empty_pipeline, inputs={"items": []})
        assert empty.status == "succeeded", empty.errors
        assert _output_value(engine, empty.run_id, "empty_map", "results") == []
    finally:
        engine.close()


@pytest.mark.parametrize("bad_items", [{"a": 1}, "abc", 42, None])
def test_map_node_rejects_non_list_input(tmp_path, bad_items):
    calls = {"n": 0}

    @map_node(name="map_bad_input")
    def map_bad_input(ctx, item, config):
        calls["n"] += 1
        return item

    pipeline = Pipeline(
        name="map-bad-input",
        nodes=[map_bad_input],
        inputs={"items": Value},
        bindings={"map_bad_input.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(pipeline, inputs={"items": bad_items})
        assert result.status == "failed"
        error = result.errors["map_bad_input"]
        assert "must be a list" in error
        assert "items" in error
        assert calls["n"] == 0
    finally:
        engine.close()


def test_map_node_failure_includes_index_and_item_id(tmp_path):
    calls: list[str] = []

    @map_node(
        name="bad_map",
        inputs={"items": JSON},
        outputs={"results": JSON},
        max_concurrency=2,
    )
    def bad_map(ctx, item, config):
        calls.append(str(item["id"]))
        if item["id"] == "bad-1":
            raise ValueError("boom bad item")
        return {"id": item["id"], "ok": True}

    pipeline = Pipeline(
        name="map-fail",
        nodes=[bad_map],
        inputs={"items": JSON},
        bindings={"bad_map.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(
            pipeline,
            inputs={"items": [{"id": "ok-0"}, {"id": "bad-1"}, {"id": "ok-2"}]},
        )
        assert result.status == "failed"
        error = result.errors["bad_map"]
        assert "item 1" in error
        assert "bad-1" in error
        assert "boom bad item" in error
        assert calls.count("bad-1") == 1
    finally:
        engine.close()


def test_map_node_rejects_non_json_serializable_item_result(tmp_path):
    @map_node(name="bad_result", inputs={"items": JSON}, outputs={"results": JSON})
    def bad_result(ctx, item, config):
        return object()

    pipeline = Pipeline(
        name="map-bad-result",
        nodes=[bad_result],
        inputs={"items": JSON},
        bindings={"bad_result.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(pipeline, inputs={"items": [{"id": "a"}, {"id": "b"}]})
        assert result.status == "failed"
        error = result.errors["bad_result"]
        assert "item 0" in error
        assert "JSON-serializable" in error
    finally:
        engine.close()


def test_map_node_per_item_retry_and_exhaustion(tmp_path):
    attempts: dict[str, int] = {"x": 0, "y": 0}

    @map_node(
        name="flaky_map",
        inputs={"items": JSON},
        outputs={"results": JSON},
        retries=2,
        max_concurrency=2,
    )
    def flaky_map(ctx, item, config):
        attempts[item["id"]] += 1
        if item["id"] == "x" and attempts["x"] < 3:
            raise RetryableError("transient item failure")
        return item["value"] * 2

    pipeline = Pipeline(
        name="map-retry",
        nodes=[flaky_map],
        inputs={"items": JSON},
        bindings={"flaky_map.items": "items"},
    )
    engine = Engine(
        home=tmp_path / ".struaxis",
        workspace=tmp_path,
        sleep=lambda _seconds: None,
        jitter=lambda: 0.0,
    )
    try:
        result = engine.run(
            pipeline,
            inputs={"items": [{"id": "x", "value": 1}, {"id": "y", "value": 2}]},
        )
        assert result.status == "succeeded", result.errors
        assert attempts == {"x": 3, "y": 1}
        assert _output_value(engine, result.run_id, "flaky_map", "results") == [2, 4]
        events = engine.ledger.list_events(result.run_id)
        stats = [event for event in events if event["event_type"] == "node_map_stats"]
        assert stats and stats[-1]["data"]["retries"] == 2
        assert stats[-1]["data"]["executed_items"] == 2

        exhausted_attempts = {"n": 0}

        @map_node(
            name="exhaust_map",
            inputs={"items": JSON},
            outputs={"results": JSON},
            retries=2,
        )
        def exhaust_map(ctx, item, config):
            exhausted_attempts["n"] += 1
            raise RetryableError("always failing")

        exhaust_pipeline = Pipeline(
            name="map-exhaust",
            nodes=[exhaust_map],
            inputs={"items": JSON},
            bindings={"exhaust_map.items": "items"},
        )
        failed = engine.run(exhaust_pipeline, inputs={"items": [{"id": "z"}]})
        assert failed.status == "failed"
        assert exhausted_attempts["n"] == 3
        error = failed.errors["exhaust_map"]
        assert "item 0" in error
        assert "after 3 attempt(s)" in error
        assert "always failing" in error
    finally:
        engine.close()


def test_map_node_per_item_cache_reuses_unchanged_items_and_ignores_corrupt_cache(tmp_path):
    calls: dict[int, int] = {}

    @map_node(
        name="cached_map",
        inputs={"items": JSON},
        outputs={"results": JSON},
        config_keys=["api_key"],
        max_concurrency=2,
    )
    def cached_map(ctx, item, config):
        calls[item] = calls.get(item, 0) + 1
        return item * 2

    secret = "super-secret-map-config-value"
    pipeline = Pipeline(
        name="map-cache",
        nodes=[cached_map],
        inputs={"items": JSON},
        bindings={"cached_map.items": "items"},
        config={"api_key": secret},
    )
    engine = _engine(tmp_path, secrets=(secret,))
    try:
        first = engine.run(pipeline, inputs={"items": [1, 2, 3]})
        assert first.status == "succeeded", first.errors
        assert _output_value(engine, first.run_id, "cached_map", "results") == [2, 4, 6]
        assert calls == {1: 1, 2: 1, 3: 1}

        cache_dir = engine.home / "map_cache"
        cache_files = sorted(cache_dir.glob("*.json"))
        assert len(cache_files) >= 3
        assert not list(cache_dir.glob("*.tmp"))
        for path in cache_files:
            assert secret not in path.read_text(encoding="utf-8")

        changed = engine.run(pipeline, inputs={"items": [1, 3, 4]})
        assert changed.status == "succeeded", changed.errors
        assert "cached_map" not in changed.cached_nodes
        assert _output_value(engine, changed.run_id, "cached_map", "results") == [2, 6, 8]
        # items 1 and 3 were reused from the item cache; only new item 4 executed.
        assert calls == {1: 1, 2: 1, 3: 1, 4: 1}

        for path in cache_dir.glob("*.json"):
            path.write_text("{not valid json", encoding="utf-8")
        recovered = engine.run(pipeline, inputs={"items": [1, 3, 4, 5]})
        assert recovered.status == "succeeded", recovered.errors
        assert _output_value(engine, recovered.run_id, "cached_map", "results") == [2, 6, 8, 10]
        # corrupt cache entries were ignored and recomputed.
        assert calls == {1: 2, 2: 1, 3: 2, 4: 2, 5: 1}
        assert not list(cache_dir.glob("*.tmp"))

        changed_config = engine.run(
            pipeline,
            inputs={"items": [1]},
            config={"api_key": "another-secret-value"},
        )
        assert changed_config.status == "succeeded", changed_config.errors
        assert calls[1] == 3
    finally:
        engine.close()


def test_map_node_timeout_fails_promptly(tmp_path):
    import time

    @map_node(name="slow_map", timeout_seconds=0.05)
    def slow_map(ctx, item, config):
        time.sleep(1.0)
        return item

    pipeline = Pipeline(
        name="map-timeout",
        nodes=[slow_map],
        inputs={"items": JSON},
        bindings={"slow_map.items": "items"},
    )
    engine = _engine(tmp_path)
    try:
        started = time.perf_counter()
        result = engine.run(pipeline, inputs={"items": [1, 2]})
        elapsed = time.perf_counter() - started
        assert result.status == "failed"
        assert elapsed < 0.7
        assert "timed out" in result.errors["slow_map"]
    finally:
        engine.close()
