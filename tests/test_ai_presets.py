"""Generic AI workflow presets: gates, command and teacher batch nodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from struaxis import JSON, File, Value
from struaxis.adapters.teacher import TeacherResponse
from struaxis.ai.nodes import (
    make_command_node,
    make_hash_lock_gate_node,
    make_overlap_gate_node,
    make_schema_gate_node,
    make_teacher_batch_node,
)
from struaxis.artifacts.refs import ArtifactRef, hash_json, sha256_file
from struaxis.core.pipeline import Pipeline
from struaxis.runtime.engine import Engine


def _engine(tmp_path: Path) -> Engine:
    return Engine(home=tmp_path / ".home", workspace=tmp_path)


def _json_output(engine: Engine, ref: ArtifactRef):
    return json.loads(engine.artifacts.read_bytes(ref))


def test_schema_gate_node_accepts_valid_and_rejects_invalid(tmp_path):
    schema = {
        "type": "object",
        "required": ["id", "items"],
        "properties": {
            "id": {"type": "integer"},
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": False,
    }
    gate_node = make_schema_gate_node(schema, name="validate_schema")
    assert gate_node.cache is False
    pipe = Pipeline(
        name="schema-gate",
        nodes=[gate_node],
        inputs={"value": Value},
        bindings={"validate_schema.value": "value"},
    )
    engine = _engine(tmp_path)
    try:
        ok = engine.run(pipe, inputs={"value": {"id": 1, "items": ["a"]}})
        assert ok.status == "succeeded"
        assert _json_output(engine, ok.outputs["validate_schema"]["value"]) == {
            "id": 1,
            "items": ["a"],
        }
        bad = engine.run(pipe, inputs={"value": {"id": "x", "items": [1]}})
        assert bad.status == "failed"
        assert "schema" in bad.errors["validate_schema"].lower() or "type" in bad.errors["validate_schema"].lower()
    finally:
        engine.close()


def test_overlap_gate_node_blocks_exact_and_normalized_overlap(tmp_path):
    forbidden = [{"id": "f1", "text": "Hello   World"}, {"id": "f2", "text": "other"}]
    gate_node = make_overlap_gate_node(
        forbidden,
        candidate_text_fields=("text",),
        forbidden_text_fields=("text",),
        id_field="id",
        name="no_overlap",
    )
    assert gate_node.cache is False
    pipe = Pipeline(
        name="overlap-gate",
        nodes=[gate_node],
        inputs={"candidates": Value},
        bindings={"no_overlap.candidates": "candidates"},
    )
    engine = _engine(tmp_path)
    try:
        clean = engine.run(pipe, inputs={"candidates": [{"id": "c1", "text": "fresh text"}]})
        assert clean.status == "succeeded"
        blocked = engine.run(pipe, inputs={"candidates": [{"id": "c2", "text": " hello world "}]})
        assert blocked.status == "failed"
        assert "overlap" in blocked.errors["no_overlap"].lower()
    finally:
        engine.close()


def test_hash_lock_gate_node_is_uncached_and_detects_tamper(tmp_path):
    target = tmp_path / "frozen.txt"
    target.write_text("frozen", encoding="utf-8")
    digest = sha256_file(target)
    gate_node = make_hash_lock_gate_node({"frozen.txt": digest}, base_dir=tmp_path, name="frozen")
    assert gate_node.cache is False
    pipe = Pipeline(name="hash-gate", nodes=[gate_node], config={"base_dir": str(tmp_path)})
    engine = _engine(tmp_path)
    try:
        ok = engine.run(pipe)
        assert ok.status == "succeeded"
        report = _json_output(engine, ok.outputs["frozen"]["report"])
        assert report["accepted"] is True
        target.write_text("tampered", encoding="utf-8")
        failed = engine.run(pipe)
        assert failed.status == "failed"
        assert "frozen" in failed.errors["frozen"].lower() or "hash" in failed.errors["frozen"].lower()
    finally:
        engine.close()


def test_command_node_runs_program_and_caches_outputs(tmp_path):
    out_path = tmp_path / "out.txt"
    program = (
        "from pathlib import Path; "
        "Path(r'{config[out]}').write_text('generated', encoding='utf-8')"
    )
    cmd = make_command_node(
        name="emit",
        argv=[sys.executable, "-c", program],
        outputs={"out": File},
        output_paths={"out": "{config[out]}"},
        config_keys=["out"],
        version="1",
    )
    pipe = Pipeline(name="cmd", nodes=[cmd], config={"out": str(out_path)})
    engine = _engine(tmp_path)
    try:
        first = engine.run(pipe)
        assert first.status == "succeeded", first.errors
        assert engine.artifacts.read_bytes(first.outputs["emit"]["out"]) == b"generated"
        second = engine.run(pipe)
        assert second.cached_nodes == ["emit"]
    finally:
        engine.close()


def test_command_node_failure_is_sanitized(tmp_path):
    cmd = make_command_node(
        name="fail",
        argv=[sys.executable, "-c", "import sys; print('token=supersecret'); sys.exit(3)"],
        outputs={"out": File},
        output_paths={"out": "{config[out]}"},
        config_keys=["out"],
        version="1",
    )
    pipe = Pipeline(name="cmd-fail", nodes=[cmd], config={"out": str(tmp_path / "nope.txt")})
    engine = Engine(home=tmp_path / ".home", workspace=tmp_path, secrets=("supersecret",))
    try:
        result = engine.run(pipe)
        assert result.status == "failed"
        assert "supersecret" not in result.errors["fail"]
        assert "exit" in result.errors["fail"].lower() or "3" in result.errors["fail"]
    finally:
        engine.close()


def test_teacher_batch_node_uses_adapter_and_reports_usage(tmp_path, monkeypatch):
    calls = {}

    class FakeTeacher:
        def __init__(self, config, **kwargs):
            calls["config"] = config
            calls["kwargs"] = kwargs

        async def complete_many(self, requests, **kwargs):
            return [
                TeacherResponse(
                    request_id=request.request_id,
                    content=f"echo:{request.messages[-1]['content']}",
                    model="fake-model",
                    usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                    cost_usd=0.001,
                    request_hash=f"hash-{index}",
                    cached=False,
                    finish_reason="stop",
                )
                for index, request in enumerate(requests)
            ]

        async def aclose(self):
            calls["closed"] = True

    monkeypatch.setattr("struaxis.ai.nodes.OpenAICompatibleTeacher", FakeTeacher)
    teacher_node = make_teacher_batch_node(name="teach")
    pipe = Pipeline(
        name="teacher",
        nodes=[teacher_node],
        inputs={"requests": Value},
        bindings={"teach.requests": "requests"},
        config={
            "teacher": {
                "model": "fake-model",
                "base_url": "https://example.invalid/v1",
                "api_key_env": "FAKE_TEACHER_KEY",
            }
        },
    )
    engine = _engine(tmp_path)
    try:
        requests = [
            {
                "request_id": "r1",
                "messages": [{"role": "user", "content": "hello"}],
                "params": {"temperature": 0.0},
            }
        ]
        result = engine.run(pipe, inputs={"requests": requests})
        assert result.status == "succeeded", result.errors
        responses = _json_output(engine, result.outputs["teach"]["responses"])
        assert responses["responses"][0]["content"] == "echo:hello"
        assert responses["responses"][0]["request_id"] == "r1"
        usage = _json_output(engine, result.outputs["teach"]["usage"])
        assert usage["total_tokens"] == 5
        assert calls["closed"] is True
        assert calls["kwargs"]["run_id"] == result.run_id
        assert calls["kwargs"]["node_name"] == "teach"
    finally:
        engine.close()


def test_teacher_batch_node_rejects_malformed_requests(tmp_path):
    pipe = Pipeline(
        name="teacher-bad",
        nodes=[make_teacher_batch_node(name="teach")],
        inputs={"requests": Value},
        bindings={"teach.requests": "requests"},
        config={"teacher": {"model": "m"}},
    )
    engine = _engine(tmp_path)
    try:
        result = engine.run(pipe, inputs={"requests": {"not": "a list"}})
        assert result.status == "failed"
        assert "requests" in result.errors["teach"].lower()
    finally:
        engine.close()


def test_command_node_version_tracks_command_hash():
    a = make_command_node(
        name="c",
        argv=[sys.executable, "-c", "print(1)"],
        outputs={"out": JSON},
        output_paths={"out": "{config[out]}"},
        config_keys=["out"],
    )
    b = make_command_node(
        name="c",
        argv=[sys.executable, "-c", "print(2)"],
        outputs={"out": JSON},
        output_paths={"out": "{config[out]}"},
        config_keys=["out"],
    )
    assert a.version != b.version
    assert hash_json(a.version) != hash_json(b.version)
