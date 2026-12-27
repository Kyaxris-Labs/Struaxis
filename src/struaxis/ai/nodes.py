"""Reusable model-agnostic AI workflow node factories.

Presets cover admission gates, external command steps (corpus build, training,
evaluation, archival) and batched teacher authoring. Model-specific logic stays
in the consuming project.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from struaxis.adapters.gates import DedupGate, HashLockGate, OverlapGate, PiiGate, SchemaGate
from struaxis.adapters.teacher import (
    OpenAICompatibleTeacher,
    TeacherConfig,
    TeacherRequest,
)
from struaxis.artifacts.refs import ArtifactRef, hash_json
from struaxis.core.errors import GateRejected, NodeExecutionError
from struaxis.core.node import NodeSpec, node
from struaxis.core.types import JSON


def _load_json_input(ctx: Any, value: Any) -> Any:
    if isinstance(value, ArtifactRef):
        raw = ctx.artifacts.read_bytes(value)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NodeExecutionError(f"input artifact is not valid JSON: {exc}") from exc
    return value


def _report(result: Any) -> dict[str, Any]:
    return {
        "gate": result.gate,
        "accepted": bool(result.accepted),
        "stats": dict(result.stats),
    }


def make_schema_gate_node(schema: Mapping[str, Any], *, name: str = "schema_gate") -> NodeSpec:
    """Build a node that validates a JSON value and passes it through on success."""

    frozen_schema = copy.deepcopy(dict(schema))
    gate = SchemaGate(frozen_schema, name=name)
    version = "1-" + hash_json(frozen_schema)[:12]

    @node(
        name=name,
        version=version,
        inputs={"value": JSON},
        outputs={"value": JSON, "report": JSON},
        cache=False,
    )
    def _schema_gate(ctx, inputs, config):
        value = _load_json_input(ctx, inputs["value"])
        result = gate.check(value)
        if not result.accepted:
            raise GateRejected(f"{name} rejected value: {'; '.join(result.errors)}")
        return {"value": value, "report": _report(result)}

    return _schema_gate


def make_overlap_gate_node(
    forbidden_records: Sequence[Any],
    *,
    candidate_text_fields: Sequence[str] = ("text",),
    forbidden_text_fields: Sequence[str] | None = None,
    id_field: str = "id",
    ngram_size: int = 5,
    jaccard_threshold: float | None = None,
    name: str = "overlap",
) -> NodeSpec:
    """Build a node that rejects candidates overlapping a forbidden record set."""

    frozen_forbidden = copy.deepcopy(list(forbidden_records))
    gate = OverlapGate(
        frozen_forbidden,
        candidate_text_fields=tuple(candidate_text_fields),
        forbidden_text_fields=tuple(forbidden_text_fields) if forbidden_text_fields is not None else None,
        id_field=id_field,
        ngram_size=ngram_size,
        jaccard_threshold=jaccard_threshold,
        name=name,
    )
    version = "1-" + hash_json(
        {
            "forbidden": frozen_forbidden,
            "candidate_text_fields": list(candidate_text_fields),
            "forbidden_text_fields": list(forbidden_text_fields) if forbidden_text_fields is not None else None,
            "id_field": id_field,
            "ngram_size": ngram_size,
            "jaccard_threshold": jaccard_threshold,
        }
    )[:12]

    @node(
        name=name,
        version=version,
        inputs={"candidates": JSON},
        outputs={"candidates": JSON, "report": JSON},
        cache=False,
    )
    def _overlap_gate(ctx, inputs, config):
        candidates = _load_json_input(ctx, inputs["candidates"])
        if isinstance(candidates, Mapping) and isinstance(candidates.get("records"), list):
            candidates = candidates["records"]
        if not isinstance(candidates, list):
            raise NodeExecutionError("overlap candidates must be a JSON list of records")
        result = gate.check(candidates)
        if not result.accepted:
            raise GateRejected(f"{name} rejected candidates: {'; '.join(result.errors)}")
        return {"candidates": candidates, "report": _report(result)}

    return _overlap_gate


def make_pii_gate_node(
    types: Sequence[str] | str | None = None,
    *,
    text_fields: Sequence[str] | str = ("text",),
    id_field: str = "id",
    custom_patterns: Mapping[str, str] | None = None,
    name: str = "pii_gate",
) -> NodeSpec:
    """Build an uncached node that rejects candidates containing PII."""

    gate = PiiGate(
        types=types,
        text_fields=text_fields,
        id_field=id_field,
        custom_patterns=custom_patterns,
        name=name,
    )
    version = "1-" + hash_json(
        {
            "types": list(gate.types),
            "text_fields": list(gate.text_fields),
            "id_field": gate.id_field,
            "custom_patterns": gate.custom_patterns,
        }
    )[:12]

    @node(
        name=name,
        version=version,
        inputs={"candidates": JSON},
        outputs={"candidates": JSON, "report": JSON},
        cache=False,
    )
    def _pii_gate(ctx, inputs, config):
        candidates = _load_json_input(ctx, inputs["candidates"])
        if isinstance(candidates, Mapping) and isinstance(candidates.get("records"), list):
            candidates = candidates["records"]
        if not isinstance(candidates, list):
            raise NodeExecutionError("pii candidates must be a JSON list of records")
        result = gate.check(candidates)
        if not result.accepted:
            raise GateRejected(f"{name} rejected candidates: {'; '.join(result.errors)}")
        return {"candidates": candidates, "report": _report(result)}

    return _pii_gate


def make_dedup_gate_node(
    reference_records: Sequence[Any] | None = None,
    *,
    text_fields: Sequence[str] | str = ("text",),
    id_field: str = "id",
    ngram_size: int = 5,
    jaccard_threshold: float = 0.8,
    normalize: bool = True,
    min_chars: int = 1,
    name: str = "dedup_gate",
) -> NodeSpec:
    """Build an uncached node that rejects duplicate or near-duplicate candidates."""

    if reference_records is not None and isinstance(reference_records, (str, bytes, bytearray)):
        raise TypeError("reference_records must be an iterable of records")
    try:
        frozen_references = (
            copy.deepcopy(list(reference_records)) if reference_records is not None else None
        )
    except TypeError:
        raise TypeError("reference_records must be an iterable of records") from None
    gate = DedupGate(
        frozen_references,
        text_fields=text_fields,
        id_field=id_field,
        ngram_size=ngram_size,
        jaccard_threshold=jaccard_threshold,
        normalize=normalize,
        min_chars=min_chars,
        name=name,
    )
    version = "1-" + hash_json(
        {
            "reference_records": frozen_references,
            "text_fields": list(gate.text_fields),
            "id_field": gate.id_field,
            "ngram_size": gate.ngram_size,
            "jaccard_threshold": gate.jaccard_threshold,
            "normalize": gate.normalize,
            "min_chars": gate.min_chars,
        }
    )[:12]

    @node(
        name=name,
        version=version,
        inputs={"candidates": JSON},
        outputs={"candidates": JSON, "report": JSON},
        cache=False,
    )
    def _dedup_gate(ctx, inputs, config):
        candidates = _load_json_input(ctx, inputs["candidates"])
        if isinstance(candidates, Mapping) and isinstance(candidates.get("records"), list):
            candidates = candidates["records"]
        if not isinstance(candidates, list):
            raise NodeExecutionError("dedup candidates must be a JSON list of records")
        result = gate.check(candidates)
        if not result.accepted:
            raise GateRejected(f"{name} rejected candidates: {'; '.join(result.errors)}")
        return {"candidates": candidates, "report": _report(result)}

    return _dedup_gate


def make_hash_lock_gate_node(
    expected: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    base_dir: str | Path | None = None,
    name: str = "hash_lock",
) -> NodeSpec:
    """Build an uncached node that verifies frozen files against expected SHA-256 hashes."""

    frozen_expected = (
        {str(k): str(v) for k, v in expected.items()}
        if isinstance(expected, Mapping)
        else [(str(k), str(v)) for k, v in expected]
    )
    # Validate eagerly using the same construction rules as the gate.
    HashLockGate(frozen_expected, base_dir=base_dir, name=name)
    version = "1-" + hash_json({"expected": frozen_expected, "base_dir": str(base_dir) if base_dir else None})[:12]

    @node(
        name=name,
        version=version,
        outputs={"report": JSON},
        config_keys=["base_dir"],
        cache=False,
    )
    def _hash_lock_gate(ctx, inputs, config):
        configured = config.get("base_dir")
        effective_base = base_dir if base_dir is not None else (configured or ctx.workspace)
        gate = HashLockGate(frozen_expected, base_dir=effective_base, name=name)
        result = gate.check()
        if not result.accepted:
            raise GateRejected(f"{name} rejected: {'; '.join(result.errors)}")
        return {"report": _report(result)}

    return _hash_lock_gate


def make_command_node(
    *,
    name: str,
    argv: Sequence[str],
    outputs: Mapping[str, Any],
    output_paths: Mapping[str, str],
    inputs: Mapping[str, Any] | None = None,
    config_keys: Sequence[str] = (),
    version: str | None = None,
    cache: bool = True,
    retries: int = 0,
    resources: Sequence[str] = (),
    timeout: float | None = None,
) -> NodeSpec:
    """Build a node that runs an external program and returns its declared output files.

    ``argv`` and ``output_paths`` accept ``str.format_map`` templates with
    ``{workspace}``, ``{home}``, ``{run_id}`` and ``{config[key]}`` variables.
    """

    argv_tuple = tuple(str(part) for part in argv)
    outputs_map = dict(outputs)
    output_paths_map = {str(k): str(v) for k, v in output_paths.items()}
    if set(output_paths_map) != set(outputs_map):
        raise ValueError("output_paths keys must match declared outputs")
    if not argv_tuple:
        raise ValueError("argv must not be empty")
    inputs_map = dict(inputs or {})
    derived_version = version or (
        "1-"
        + hash_json(
            {
                "argv": list(argv_tuple),
                "outputs": {
                    key: getattr(getattr(marker, "kind", None), "value", str(marker))
                    for key, marker in outputs_map.items()
                },
                "output_paths": output_paths_map,
            }
        )[:12]
    )

    @node(
        name=name,
        version=derived_version,
        inputs=inputs_map,
        outputs=outputs_map,
        config_keys=list(config_keys),
        cache=cache,
        retries=retries,
        resources=list(resources),
    )
    def _command(ctx, node_inputs, config):
        fmt = {
            "config": config,
            "workspace": ctx.workspace,
            "home": ctx.home,
            "run_id": ctx.run_id,
        }
        try:
            resolved_argv = [part.format_map(fmt) for part in argv_tuple]
        except (KeyError, IndexError, ValueError) as exc:
            raise NodeExecutionError(f"command template error: {exc}") from exc
        try:
            proc = subprocess.run(
                resolved_argv,
                cwd=str(ctx.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except OSError as exc:
            raise NodeExecutionError(f"could not start command: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise NodeExecutionError(f"command timed out after {timeout} seconds") from exc
        if proc.stdout:
            ctx.logger.info("command stdout:\n%s", proc.stdout)
        if proc.stderr:
            ctx.logger.info("command stderr:\n%s", proc.stderr)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise NodeExecutionError(
                f"command {name!r} exited {proc.returncode}" + (f": {detail}" if detail else "")
            )
        resolved_paths: dict[str, Path] = {}
        for output_name, template in output_paths_map.items():
            try:
                rendered = template.format_map(fmt)
            except (KeyError, IndexError, ValueError) as exc:
                raise NodeExecutionError(f"output path template error: {exc}") from exc
            path = Path(rendered).expanduser()
            if not path.is_absolute():
                path = ctx.workspace / path
            resolved_paths[output_name] = path
        return resolved_paths

    return _command


def make_teacher_batch_node(
    *,
    name: str = "teacher_batch",
    version: str = "1",
    config_keys: Sequence[str] = ("teacher",),
    cache: bool = True,
) -> NodeSpec:
    """Build a node that calls an OpenAI-compatible teacher in one bounded batch.

    Pipeline config ``teacher`` holds :class:`TeacherConfig` fields (``model``,
    ``base_url``, ``api_key_env``, concurrency, retry and price settings). Secrets
    are read from the environment variable named by ``api_key_env``; the key is
    never placed in pipeline config, logs or artifacts.
    """

    known_fields = {field.name for field in dataclasses.fields(TeacherConfig)}

    @node(
        name=name,
        version=version,
        inputs={"requests": JSON},
        outputs={"responses": JSON, "usage": JSON},
        config_keys=list(config_keys),
        cache=cache,
    )
    def _teacher_batch(ctx, inputs, config):
        settings = config.get("teacher")
        if not isinstance(settings, Mapping) or not settings.get("model"):
            raise NodeExecutionError("pipeline config must define teacher.model")
        unknown = sorted(set(settings) - known_fields)
        if unknown:
            raise NodeExecutionError(f"unknown teacher config key(s): {unknown}")
        raw_requests = _load_json_input(ctx, inputs["requests"])
        if not isinstance(raw_requests, list):
            raise NodeExecutionError("teacher requests must be a JSON list")
        requests: list[TeacherRequest] = []
        for index, item in enumerate(raw_requests):
            if not isinstance(item, Mapping):
                raise NodeExecutionError(f"teacher request[{index}] must be an object")
            messages = item.get("messages")
            params = item.get("params", {})
            if not isinstance(messages, list) or not messages:
                raise NodeExecutionError(
                    f"teacher request[{index}] requires a non-empty messages list"
                )
            if not isinstance(params, Mapping):
                raise NodeExecutionError(f"teacher request[{index}].params must be an object")
            requests.append(
                TeacherRequest(
                    messages=messages,
                    params=dict(params),
                    request_id=item.get("request_id"),
                )
            )
        try:
            teacher_config = TeacherConfig(**{key: settings[key] for key in settings})
        except (TypeError, ValueError) as exc:
            raise NodeExecutionError(f"invalid teacher config: {exc}") from exc

        try:
            ledger = ctx.get_adapter("ledger")
        except (KeyError, AttributeError):
            ledger = getattr(ctx, "adapters", {}).get("ledger")

        async def _run():
            teacher = OpenAICompatibleTeacher(
                teacher_config,
                ledger=ledger,
                run_id=ctx.run_id if ledger is not None else None,
                node_name=ctx.node_name,
            )
            try:
                return await teacher.complete_many(requests)
            finally:
                await teacher.aclose()

        responses = asyncio.run(_run())
        rows: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        cost_usd = 0.0
        for response in responses:
            usage = dict(response.usage)
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            total_tokens += int(
                usage.get("total_tokens", int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)))
            )
            cost_usd += float(response.cost_usd)
            rows.append(
                {
                    "request_id": response.request_id,
                    "content": response.content,
                    "model": response.model,
                    "usage": usage,
                    "cost_usd": float(response.cost_usd),
                    "request_hash": response.request_hash,
                    "cached": bool(response.cached),
                    "finish_reason": response.finish_reason,
                }
            )
        return {
            "responses": {"responses": rows, "count": len(rows)},
            "usage": {
                "calls": len(rows),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cost_usd": round(cost_usd, 10),
            },
        }

    return _teacher_batch


__all__ = [
    "make_command_node",
    "make_dedup_gate_node",
    "make_hash_lock_gate_node",
    "make_overlap_gate_node",
    "make_pii_gate_node",
    "make_schema_gate_node",
    "make_teacher_batch_node",
]
