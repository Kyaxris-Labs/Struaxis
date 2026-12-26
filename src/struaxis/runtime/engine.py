"""Run ledger, artifacts, cache, resume and scheduler engine."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import logging
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from struaxis.artifacts.normalize import normalize_outputs
from struaxis.artifacts.refs import (
    ArtifactRef,
    canonical_json_bytes,
    hash_json,
    sha256_bytes,
)
from struaxis.artifacts.store import ArtifactStore
from struaxis.config import deep_merge, select_config
from struaxis.core.context import NodeContext
from struaxis.core.errors import (
    ArtifactError,
    CancelledError,
    DagValidationError,
    NodeExecutionError,
    RetryableError,
    StruaxisError,
)
from struaxis.core.node import NodeSpec
from struaxis.core.pipeline import Pipeline
from struaxis.core.types import TypeKind
from struaxis.ledger.store import Ledger
from struaxis.redaction import redact_text, redact_value

_SAFE_SLUG = re.compile(r"[^A-Za-z0-9_.-]+")


def _slug(name: str) -> str:
    slug = _SAFE_SLUG.sub("_", str(name)).strip("._-")
    return slug or hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:12]


def _pipeline_nodes(pipeline: Pipeline) -> dict[str, NodeSpec]:
    raw = pipeline.nodes
    if isinstance(raw, Mapping):
        return dict(raw)
    return {node.name: node for node in raw}


def _pipeline_bindings(pipeline: Pipeline) -> dict[str, str]:
    return dict(pipeline.bindings)


def _node_dependencies(pipeline: Pipeline, nodes: Mapping[str, NodeSpec]) -> dict[str, set[str]]:
    bindings = _pipeline_bindings(pipeline)
    deps: dict[str, set[str]] = {name: set() for name in nodes}
    for target, source in bindings.items():
        if "." not in target:
            continue
        node_name, input_name = target.split(".", 1)
        if node_name not in nodes or input_name not in nodes[node_name].inputs:
            continue
        if "." in str(source):
            source_node, source_output = str(source).split(".", 1)
            if source_node in nodes and source_output in nodes[source_node].outputs:
                deps[node_name].add(source_node)
    return deps


def _artifact_root(store: ArtifactStore) -> Path:
    for attr in ("root", "base_dir", "_root"):
        value = getattr(store, attr, None)
        if value is not None:
            return Path(value)
    raise StruaxisError("ArtifactStore does not expose a root path")


def _artifact_from_ledger(row: Mapping[str, Any]) -> ArtifactRef:
    return ArtifactRef(
        sha256=row["sha256"],
        size=int(row["size"]),
        media_type=row["media_type"],
        logical_name=row.get("logical_name"),
        relative_path=row.get("relative_path"),
        storage=row.get("storage", "cas"),
        meta=dict(row.get("meta") or {}),
    )


def _encode_worker_input(value: Any) -> dict[str, Any]:
    if isinstance(value, ArtifactRef):
        return {"kind": "artifact", "data": value.to_dict()}
    try:
        json.dumps(value)
    except (TypeError, ValueError) as exc:
        raise NodeExecutionError(f"node input is not JSON-serializable for worker: {exc}") from exc
    return {"kind": "value", "data": value}


@dataclass
class CancelToken:
    """Thread-safe cooperative cancellation token for one run."""

    reason: str = "cancelled"
    _event: threading.Event = field(default_factory=threading.Event, repr=False)

    def cancel(self, reason: str | None = None) -> None:
        if reason:
            self.reason = str(reason)
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class RunResult:
    run_id: str
    status: str
    node_states: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    cached_nodes: list[str] = field(default_factory=list)
    resumed_nodes: list[str] = field(default_factory=list)
    outputs: dict[str, dict[str, ArtifactRef]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "succeeded"


@dataclass
class _NodeOutcome:
    status: str
    node_run_id: int
    outputs: dict[str, ArtifactRef] = field(default_factory=dict)
    error: str | None = None
    cached: bool = False
    resumed: bool = False


class _LogRedactFilter(logging.Filter):
    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_text(record.getMessage(), self._secrets)
        record.args = ()
        return True


class Engine:
    """Local DAG runtime backed by a SQLite ledger and content-addressed store."""

    def __init__(
        self,
        home: str | Path = ".struaxis",
        workspace: str | Path = ".",
        *,
        ledger: Ledger | None = None,
        artifacts: ArtifactStore | None = None,
        adapters: Mapping[str, Any] | None = None,
        secrets: Iterable[str] = (),
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        executors: Mapping[str, Any] | None = None,
    ) -> None:
        self.home = Path(home).expanduser().resolve()
        self.workspace = Path(workspace).expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger if ledger is not None else Ledger(self.home / "ledger.sqlite3")
        self._owns_ledger = ledger is None
        self.artifacts = (
            artifacts
            if artifacts is not None
            else ArtifactStore(self.home / "artifacts", workspace=self.workspace)
        )
        self.adapters = dict(adapters or {})
        self.secrets = tuple(str(s) for s in secrets if str(s))
        self._sleep = sleep
        self._jitter = jitter
        self._executors = dict(executors or {})
        self._active_cancels: dict[str, CancelToken] = {}
        self._active_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def cancel(self, run_id: str, reason: str = "cancelled by user") -> bool:
        with self._active_lock:
            token = self._active_cancels.get(run_id)
        if token is None:
            return False
        token.cancel(reason)
        return True

    def cache_key(
        self,
        node_spec: NodeSpec,
        *,
        config: Mapping[str, Any],
        resolved_inputs: Mapping[str, Any],
    ) -> str:
        inputs_part: dict[str, Any] = {}
        for name in node_spec.inputs:
            value = resolved_inputs[name]
            if isinstance(value, ArtifactRef):
                inputs_part[name] = {
                    "kind": "artifact",
                    "sha256": value.sha256,
                    "storage": value.storage,
                }
            else:
                inputs_part[name] = {"kind": "value", "sha256": hash_json(value)}
        payload = {
            "schema": "struaxis-node-v1",
            "name": node_spec.name,
            "version": str(node_spec.version),
            "source": str(node_spec.source_fingerprint),
            "config": select_config(config, node_spec.config_keys),
            "inputs": inputs_part,
            "executor": str(node_spec.executor),
            "executor_options": {},
        }
        return sha256_bytes(canonical_json_bytes(payload))

    def status(self, run_id: str | None = None) -> dict[str, Any]:
        if run_id is None:
            return {"runs": self.ledger.list_runs()}
        run = self.ledger.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        nodes = self.ledger.list_node_runs(run_id)
        return {
            "run": run,
            "nodes": nodes,
            "events": self.ledger.list_events(run_id),
            "usage": self.ledger.sum_usage(run_id),
        }

    # ------------------------------------------------------------------
    # Run lifecycle
    # ------------------------------------------------------------------
    def _prepare_inputs(
        self,
        pipeline: Pipeline,
        inputs: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        provided = dict(inputs or {})
        declared = dict(pipeline.inputs)
        missing = [name for name in declared if name not in provided]
        unknown = [name for name in provided if name not in declared]
        if missing:
            raise DagValidationError(f"missing pipeline inputs: {missing}")
        if unknown:
            raise DagValidationError(f"unknown pipeline inputs: {unknown}")
        prepared: dict[str, Any] = {}
        for name, marker in declared.items():
            value = provided[name]
            kind = getattr(marker, "kind", None)
            if kind is TypeKind.FILE:
                if isinstance(value, ArtifactRef):
                    if not self.artifacts.verify(value, workspace=self.workspace):
                        raise ArtifactError(f"pipeline input artifact is invalid: {name}")
                    prepared[name] = value
                elif isinstance(value, (str, os.PathLike)):
                    path = Path(value).expanduser()
                    if not path.is_file():
                        raise DagValidationError(f"file input {name!r} does not exist: {path}")
                    try:
                        relative = path.resolve().is_relative_to(self.workspace)
                    except OSError:
                        relative = False
                    if relative:
                        ref = self.artifacts.put_file(
                            path,
                            logical_name=str(name),
                            reference=True,
                            relative_to=self.workspace,
                        )
                    else:
                        ref = self.artifacts.put_file(path, logical_name=str(name))
                    prepared[name] = ref
                else:
                    raise DagValidationError(
                        f"file input {name!r} must be a path or ArtifactRef, got {type(value).__name__}"
                    )
            elif kind is TypeKind.ARTIFACT:
                if not isinstance(value, ArtifactRef):
                    raise DagValidationError(f"artifact input {name!r} must be an ArtifactRef")
                prepared[name] = value
            else:
                prepared[name] = value
        return prepared

    def _effective_config(self, pipeline: Pipeline, config: Mapping[str, Any] | None) -> dict[str, Any]:
        return deep_merge(dict(pipeline.config), dict(config or {}))

    def run(
        self,
        pipeline: Pipeline,
        *,
        inputs: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        force: bool = False,
        force_nodes: Iterable[str] = (),
        no_cache: bool = False,
        max_parallel: int | None = None,
        fail_fast: bool | None = None,
        cancel_token: CancelToken | None = None,
        git_commit: str | None = None,
    ) -> RunResult:
        pipeline.validate()
        effective = self._effective_config(pipeline, config)
        prepared = self._prepare_inputs(pipeline, inputs)
        nodes = _pipeline_nodes(pipeline)
        parallel = int(max_parallel if max_parallel is not None else pipeline.max_parallel)
        if parallel < 1:
            raise DagValidationError("max_parallel must be >= 1")
        fail_fast_effective = bool(pipeline.fail_fast if fail_fast is None else fail_fast)
        force_set = {str(n) for n in force_nodes}
        unknown_forced = sorted(force_set - set(nodes))
        if unknown_forced:
            raise DagValidationError(f"unknown --force-node name(s): {unknown_forced}")
        effective_run_id = str(run_id or uuid.uuid4().hex)
        if self.ledger.get_run(effective_run_id) is not None:
            raise ValueError(f"run_id already exists: {effective_run_id}")
        stored_config = redact_value(effective, self.secrets)
        config_hash = sha256_bytes(canonical_json_bytes(stored_config))
        self.ledger.create_run(
            effective_run_id,
            pipeline.name,
            pipeline_version=str(pipeline.version),
            config_hash=config_hash,
            config=effective,
            git_commit=git_commit,
            host=socket.gethostname(),
        )
        self.ledger.update_run(effective_run_id, status="running")
        self.ledger.record_event(effective_run_id, "run_started", data={"pipeline": pipeline.name})
        return self._execute(
            pipeline,
            run_id=effective_run_id,
            effective=effective,
            prepared=prepared,
            nodes=nodes,
            parallel=parallel,
            fail_fast=fail_fast_effective,
            force=bool(force),
            force_nodes=force_set,
            no_cache=bool(no_cache),
            cancel_token=cancel_token,
            resume=False,
        )

    def resume(
        self,
        run_id: str,
        pipeline: Pipeline,
        *,
        inputs: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        force: bool = False,
        force_nodes: Iterable[str] = (),
        no_cache: bool = False,
        max_parallel: int | None = None,
        fail_fast: bool | None = None,
        cancel_token: CancelToken | None = None,
    ) -> RunResult:
        pipeline.validate()
        existing = self.ledger.get_run(run_id)
        if existing is None:
            raise KeyError(run_id)
        if existing["pipeline_name"] != pipeline.name:
            raise ValueError(
                f"run {run_id} belongs to pipeline {existing['pipeline_name']!r}, "
                f"not {pipeline.name!r}"
            )
        with self._active_lock:
            if run_id in self._active_cancels:
                raise RuntimeError(f"run {run_id} is currently active")
        effective = self._effective_config(pipeline, config)
        prepared = self._prepare_inputs(pipeline, inputs)
        nodes = _pipeline_nodes(pipeline)
        parallel = int(max_parallel if max_parallel is not None else pipeline.max_parallel)
        if parallel < 1:
            raise DagValidationError("max_parallel must be >= 1")
        fail_fast_effective = bool(pipeline.fail_fast if fail_fast is None else fail_fast)
        force_set = {str(n) for n in force_nodes}
        unknown_forced = sorted(force_set - set(nodes))
        if unknown_forced:
            raise DagValidationError(f"unknown --force-node name(s): {unknown_forced}")
        stored_config = redact_value(effective, self.secrets)
        config_hash = sha256_bytes(canonical_json_bytes(stored_config))
        if hasattr(self.ledger, "reopen_run"):
            self.ledger.reopen_run(run_id, config_hash=config_hash, config=effective)
        else:
            self.ledger.update_run(run_id, status="running", error=None, finished=False)
        self.ledger.record_event(run_id, "run_resumed")
        return self._execute(
            pipeline,
            run_id=run_id,
            effective=effective,
            prepared=prepared,
            nodes=nodes,
            parallel=parallel,
            fail_fast=fail_fast_effective,
            force=bool(force),
            force_nodes=force_set,
            no_cache=bool(no_cache),
            cancel_token=cancel_token,
            resume=True,
        )

    # ------------------------------------------------------------------
    # Output and cache helpers
    # ------------------------------------------------------------------
    def _output_refs(self, node_run_id: int) -> dict[str, ArtifactRef]:
        return {
            row["name"]: _artifact_from_ledger(row)
            for row in self.ledger.list_outputs(node_run_id)
        }

    def _valid_outputs(
        self,
        node_spec: NodeSpec,
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, ArtifactRef] | None:
        names = [row["name"] for row in rows]
        if len(names) != len(set(names)) or set(names) != set(node_spec.outputs):
            return None
        refs: dict[str, ArtifactRef] = {}
        for row in rows:
            ref = _artifact_from_ledger(row)
            if not self.artifacts.verify(ref, workspace=self.workspace):
                return None
            refs[row["name"]] = ref
        return refs

    def _resolve_inputs(
        self,
        pipeline: Pipeline,
        node_spec: NodeSpec,
        prepared_inputs: Mapping[str, Any],
        outputs_by_node: Mapping[str, Mapping[str, ArtifactRef]],
    ) -> dict[str, Any]:
        bindings = _pipeline_bindings(pipeline)
        nodes = _pipeline_nodes(pipeline)
        resolved: dict[str, Any] = {}
        for input_name in node_spec.inputs:
            target = f"{node_spec.name}.{input_name}"
            source = bindings.get(target)
            if source is None:
                raise DagValidationError(f"missing binding for {target}")
            source_str = str(source)
            if "." in source_str:
                src_node, src_out = source_str.split(".", 1)
                if src_node in nodes and src_out in nodes[src_node].outputs:
                    resolved[input_name] = outputs_by_node[src_node][src_out]
                    continue
            if source_str in prepared_inputs:
                resolved[input_name] = prepared_inputs[source_str]
                continue
            raise DagValidationError(f"unresolved binding for {target}: {source_str!r}")
        return resolved

    def _materialize_cached(
        self,
        node_spec: NodeSpec,
        run_id: str,
        refs: Mapping[str, ArtifactRef],
    ) -> None:
        workdir = self._node_workdir(run_id, node_spec.name)
        for name, ref in refs.items():
            if ref.storage == "cas":
                target = workdir / "outputs" / name
                self.artifacts.materialize(ref, target, workspace=self.workspace)

    def _node_workdir(self, run_id: str, node_name: str) -> Path:
        return self.home / "work" / run_id / _slug(node_name)

    def _log_path(self, run_id: str, node_name: str) -> Path:
        return self.home / "logs" / run_id / f"{_slug(node_name)}.log"

    def _record_blocked_node(self, run_id: str, node_spec: NodeSpec, reason: str) -> int:
        row = self.ledger.get_node_run(run_id, node_spec.name)
        if row is None:
            node_run_id = self.ledger.create_node_run(
                run_id,
                node_spec.name,
                "cancelled",
                node_spec.executor,
                resources=list(node_spec.resources),
                status="pending",
            )
        else:
            node_run_id = int(row["node_run_id"])
        error = redact_text(reason, self.secrets)
        self.ledger.update_node_run(node_run_id, status="cancelled", error=error, finished=True)
        self.ledger.record_event(
            run_id, "node_cancelled", node_name=node_spec.name, message=error
        )
        return node_run_id

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------
    def _execute(
        self,
        pipeline: Pipeline,
        *,
        run_id: str,
        effective: dict[str, Any],
        prepared: dict[str, Any],
        nodes: dict[str, NodeSpec],
        parallel: int,
        fail_fast: bool,
        force: bool,
        force_nodes: set[str],
        no_cache: bool,
        cancel_token: CancelToken | None,
        resume: bool,
    ) -> RunResult:
        token = cancel_token or CancelToken()
        order = list(pipeline.topological_order())
        deps = _node_dependencies(pipeline, nodes)
        downstream: dict[str, set[str]] = {name: set() for name in nodes}
        for name, node_deps in deps.items():
            for dep in node_deps:
                downstream[dep].add(name)
        with self._active_lock:
            self._active_cancels[run_id] = token
        node_states: dict[str, str] = {name: "pending" for name in order}
        errors: dict[str, str] = {}
        outputs_by_node: dict[str, dict[str, ArtifactRef]] = {}
        cached_nodes: list[str] = []
        resumed_nodes: list[str] = []
        existing_rows: dict[str, dict[str, Any]] = {}
        if resume:
            existing_rows = {
                row["node_name"]: row for row in self.ledger.list_node_runs(run_id)
            }
            for name, row in existing_rows.items():
                if name in node_states:
                    node_states[name] = row["status"]

        def descendants(name: str) -> set[str]:
            seen: set[str] = set()
            stack = list(downstream.get(name, ()))
            while stack:
                current = stack.pop()
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(downstream.get(current, ()))
            return seen

        if token.is_set():
            reason = token.reason
            for name in order:
                spec = nodes[name]
                self._record_blocked_node(run_id, spec, reason)
                node_states[name] = "cancelled"
                errors[name] = redact_text(reason, self.secrets)
            self._finish_run(run_id, "cancelled", reason)
            with self._active_lock:
                self._active_cancels.pop(run_id, None)
            return RunResult(
                run_id=run_id,
                status="cancelled",
                node_states=node_states,
                errors=errors,
            )

        remaining: set[str] = set(order)
        running: dict[str, concurrent.futures.Future[_NodeOutcome]] = {}
        running_resources: dict[str, set[str]] = {}
        stop_scheduling = False
        blocked_reported: set[str] = set()

        def mark_blocked(name: str, reason: str) -> None:
            if name not in remaining or name in running:
                return
            remaining.discard(name)
            blocked_reported.add(name)
            self._record_blocked_node(run_id, nodes[name], reason)
            node_states[name] = "cancelled"
            errors[name] = redact_text(reason, self.secrets)

        def mark_descendants_cancelled(failed_name: str) -> None:
            for descendant in descendants(failed_name):
                if descendant in remaining and descendant not in running:
                    mark_blocked(descendant, f"skipped: upstream node {failed_name!r} failed")

        def launchable_nodes() -> list[str]:
            ready: list[str] = []
            for name in order:
                if name not in remaining or name in running:
                    continue
                if any(dep not in outputs_by_node for dep in deps[name]):
                    continue
                spec = nodes[name]
                resources = set(spec.resources)
                if any(resources & held for held in running_resources.values()):
                    continue
                ready.append(name)
            return ready

        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, parallel), thread_name_prefix="struaxis-node"
        )
        try:
            while True:
                if token.is_set() and not stop_scheduling:
                    stop_scheduling = True
                    reason = redact_text(token.reason, self.secrets)
                    for name in order:
                        if name in remaining and name not in running:
                            mark_blocked(name, reason)
                if not stop_scheduling:
                    while len(running) < parallel:
                        ready = launchable_nodes()
                        if not ready:
                            break
                        name = ready[0]
                        spec = nodes[name]
                        try:
                            resolved_inputs = self._resolve_inputs(
                                pipeline, spec, prepared, outputs_by_node
                            )
                        except Exception as exc:  # binding/input resolution failure
                            message = redact_text(str(exc) or type(exc).__name__, self.secrets)
                            _ = self._record_failed_before_start(run_id, spec, message)
                            remaining.discard(name)
                            node_states[name] = "failed"
                            errors[name] = message
                            if fail_fast:
                                stop_scheduling = True
                            else:
                                mark_descendants_cancelled(name)
                            continue
                        remaining.discard(name)
                        running_resources[name] = set(spec.resources)
                        future = pool.submit(
                            self._process_node,
                            pipeline,
                            spec,
                            run_id=run_id,
                            resolved_inputs=resolved_inputs,
                            effective=effective,
                            nodes=nodes,
                            force=force,
                            force_nodes=force_nodes,
                            no_cache=no_cache,
                            token=token,
                            existing_row=existing_rows.get(name),
                            resume=resume,
                        )
                        running[name] = future
                        if len(running) >= parallel:
                            break
                if running:
                    done, _ = concurrent.futures.wait(
                        list(running.values()),
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for name in list(running):
                        future = running[name]
                        if future not in done:
                            continue
                        del running[name]
                        running_resources.pop(name, None)
                        try:
                            outcome = future.result()
                        except Exception as exc:  # defensive: _process_node should not raise
                            message = redact_text(
                                f"internal node failure: {type(exc).__name__}: {exc}", self.secrets
                            )
                            failed_row = self.ledger.get_node_run(run_id, name)
                            if failed_row is not None:
                                self.ledger.update_node_run(
                                    int(failed_row["node_run_id"]),
                                    status="failed",
                                    error=message,
                                    finished=True,
                                )
                            node_states[name] = "failed"
                            errors[name] = message
                            if fail_fast:
                                stop_scheduling = True
                            else:
                                mark_descendants_cancelled(name)
                            continue
                        node_states[name] = outcome.status
                        if outcome.status == "succeeded":
                            outputs_by_node[name] = dict(outcome.outputs)
                            if outcome.cached:
                                cached_nodes.append(name)
                            if outcome.resumed:
                                resumed_nodes.append(name)
                            errors.pop(name, None)
                        elif outcome.status == "failed":
                            errors[name] = outcome.error or "node failed"
                            if fail_fast:
                                stop_scheduling = True
                            else:
                                mark_descendants_cancelled(name)
                        elif outcome.status == "cancelled":
                            errors[name] = outcome.error or token.reason
                    continue
                if stop_scheduling:
                    break
                if not remaining:
                    break
                # No ready nodes and nothing running: remaining nodes are blocked.
                for name in sorted(remaining - blocked_reported):
                    mark_blocked(name, "skipped: upstream dependency was not satisfied")
                if not remaining:
                    break
                break
        finally:
            pool.shutdown(wait=True, cancel_futures=False)

        failed = [name for name in order if node_states.get(name) == "failed"]
        cancelled = [name for name in order if node_states.get(name) == "cancelled"]
        if token.is_set():
            final_status = "cancelled"
            final_error = redact_text(token.reason, self.secrets)
        elif failed:
            final_status = "failed"
            final_error = errors.get(failed[0], "node failed")
        elif cancelled:
            final_status = "cancelled"
            final_error = errors.get(cancelled[0], "cancelled")
        else:
            final_status = "succeeded"
            final_error = None
        self._finish_run(run_id, final_status, final_error)
        result = RunResult(
            run_id=run_id,
            status=final_status,
            node_states={name: node_states[name] for name in order},
            errors={name: errors[name] for name in order if name in errors},
            cached_nodes=cached_nodes,
            resumed_nodes=resumed_nodes,
            outputs={name: outputs_by_node[name] for name in order if name in outputs_by_node},
        )
        with self._active_lock:
            self._active_cancels.pop(run_id, None)
        return result

    def _finish_run(self, run_id: str, status: str, error: str | None) -> None:
        self.ledger.update_run(run_id, status=status, error=error, finished=True)
        self.ledger.record_event(
            run_id, "run_finished", message=error, data={"status": status}
        )

    def _record_failed_before_start(
        self, run_id: str, spec: NodeSpec, message: str
    ) -> int:
        row = self.ledger.get_node_run(run_id, spec.name)
        if row is None:
            node_run_id = self.ledger.create_node_run(
                run_id,
                spec.name,
                "unresolved",
                spec.executor,
                resources=list(spec.resources),
                status="pending",
            )
        else:
            node_run_id = int(row["node_run_id"])
        self.ledger.update_node_run(node_run_id, status="failed", error=message, finished=True)
        self.ledger.record_event(
            run_id, "node_failed", node_name=spec.name, message=message
        )
        return node_run_id

    # ------------------------------------------------------------------
    # Node processing
    # ------------------------------------------------------------------
    def _reset_row(self, row: Mapping[str, Any], cache_key: str) -> int:
        node_run_id = int(row["node_run_id"])
        if hasattr(self.ledger, "reset_node_run"):
            self.ledger.reset_node_run(node_run_id, cache_key=cache_key, clear_outputs=True)
        else:  # pragma: no cover - supported Ledger provides reset_node_run
            self.ledger.update_node_run(
                node_run_id, status="pending", selected_attempt=None, error=None, finished=False
            )
        return node_run_id

    def _process_node(
        self,
        pipeline: Pipeline,
        node_spec: NodeSpec,
        *,
        run_id: str,
        resolved_inputs: dict[str, Any],
        effective: dict[str, Any],
        nodes: Mapping[str, NodeSpec],
        force: bool,
        force_nodes: set[str],
        no_cache: bool,
        token: CancelToken,
        existing_row: Mapping[str, Any] | None,
        resume: bool,
    ) -> _NodeOutcome:
        cache_key = self.cache_key(
            node_spec, config=effective, resolved_inputs=resolved_inputs
        )
        node_run_id: int | None = None
        if existing_row is not None:
            existing_id = int(existing_row["node_run_id"])
            if existing_row["status"] == "succeeded":
                same_key = existing_row.get("cache_key") == cache_key
                prior_refs = (
                    self._valid_outputs(
                        node_spec, self.ledger.list_outputs(existing_id)
                    )
                    if same_key
                    else None
                )
                if same_key and prior_refs is not None:
                    self.ledger.record_event(
                        run_id,
                        "node_resumed",
                        node_name=node_spec.name,
                        data={"node_run_id": existing_id, "cache_key": cache_key},
                    )
                    return _NodeOutcome(
                        status="succeeded",
                        node_run_id=existing_id,
                        outputs=prior_refs,
                        resumed=True,
                    )
                if not same_key:
                    self.ledger.record_event(
                        run_id,
                        "node_drift",
                        node_name=node_spec.name,
                        message="node cache key changed; re-executing",
                        data={
                            "node_run_id": existing_id,
                            "previous_cache_key": existing_row.get("cache_key"),
                            "current_cache_key": cache_key,
                        },
                    )
                else:
                    self.ledger.record_event(
                        run_id,
                        "node_cache_invalid",
                        node_name=node_spec.name,
                        message="node outputs missing or corrupt; re-executing",
                        data={"node_run_id": existing_id},
                    )
                node_run_id = self._reset_row(existing_row, cache_key)
            else:
                node_run_id = self._reset_row(existing_row, cache_key)
            if node_run_id is not None:
                # reset_node_run clears outputs; make sure stale output mappings are gone.
                pass
        elif not resume:
            node_run_id = None

        # Cache lookup across other runs (content-addressed reuse).
        node_forced = force or node_spec.name in force_nodes
        if node_spec.cache and not no_cache and not node_forced:
            prior = self.ledger.find_cached_node(cache_key, exclude_run_id=run_id)
            if prior is not None and int(prior["node_run_id"]) != node_run_id:
                prior_id = int(prior["node_run_id"])
                prior_refs = self._valid_outputs(
                    node_spec, self.ledger.list_outputs(prior_id)
                )
                if prior_refs is not None:
                    if node_run_id is None:
                        node_run_id = self.ledger.create_node_run(
                            run_id,
                            node_spec.name,
                            cache_key,
                            node_spec.executor,
                            resources=list(node_spec.resources),
                            status="pending",
                        )
                    self.ledger.update_node_run(
                        node_run_id,
                        status="succeeded",
                        cached_from_node_run_id=prior_id,
                        error=None,
                        finished=True,
                    )
                    copied_rows = self.ledger.copy_outputs(prior_id, node_run_id)
                    refs = {
                        row["name"]: _artifact_from_ledger(row) for row in copied_rows
                    }
                    self._materialize_cached(node_spec, run_id, refs)
                    self.ledger.record_event(
                        run_id,
                        "node_cached",
                        node_name=node_spec.name,
                        data={
                            "node_run_id": node_run_id,
                            "cached_from_node_run_id": prior_id,
                            "cache_key": cache_key,
                        },
                    )
                    return _NodeOutcome(
                        status="succeeded",
                        node_run_id=node_run_id,
                        outputs=refs,
                        cached=True,
                    )

        if node_run_id is None:
            node_run_id = self.ledger.create_node_run(
                run_id,
                node_spec.name,
                cache_key,
                node_spec.executor,
                resources=list(node_spec.resources),
                status="pending",
            )

        # Execute with retries.
        existing_attempts = len(self.ledger.list_attempts(node_run_id))
        max_retries = int(node_spec.retry_policy.max_retries)
        policy = node_spec.retry_policy
        workdir = self._node_workdir(run_id, node_spec.name)
        workdir.mkdir(parents=True, exist_ok=True)
        output_paths = {name: workdir / "outputs" / name for name in node_spec.outputs}
        for suffix in output_paths.values():
            suffix.parent.mkdir(parents=True, exist_ok=True)
        log_path = self._log_path(run_id, node_spec.name)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        local_attempt = 0
        while True:
            if token.is_set():
                message = redact_text(token.reason, self.secrets)
                self.ledger.update_node_run(
                    node_run_id, status="cancelled", error=message, finished=True
                )
                self.ledger.record_event(
                    run_id, "node_cancelled", node_name=node_spec.name, message=message
                )
                return _NodeOutcome(
                    status="cancelled", node_run_id=node_run_id, error=message
                )
            local_attempt += 1
            attempt_number = existing_attempts + local_attempt
            attempt_id = self.ledger.create_attempt(
                node_run_id,
                attempt_number,
                status="running",
                log_path=str(log_path),
            )
            self.ledger.update_node_run(
                node_run_id,
                status="running",
                selected_attempt=attempt_number,
                error=None,
                finished=False,
            )
            self.ledger.record_event(
                run_id,
                "node_attempt_started",
                node_name=node_spec.name,
                data={"attempt": attempt_number, "node_run_id": node_run_id},
            )
            logger, handler = self._make_node_logger(
                run_id, node_run_id, attempt_number, log_path
            )
            ctx = NodeContext(
                run_id=run_id,
                node_run_id=node_run_id,
                node_name=node_spec.name,
                attempt=attempt_number,
                workdir=workdir,
                home=self.home,
                config=effective,
                workspace=self.workspace,
                artifacts=self.artifacts,
                logger=logger,
                secrets=self.secrets,
                adapters={
                    **self.adapters,
                    "ledger": self.ledger,
                    "run_id": run_id,
                },
                output_names=tuple(node_spec.outputs),
                output_paths=output_paths,
            )
            started = time.perf_counter()
            try:
                raw = self._invoke_node(
                    node_spec,
                    ctx=ctx,
                    inputs=dict(resolved_inputs),
                    config=effective,
                    token=token,
                    log_path=log_path,
                )
                if token.is_set():
                    raise CancelledError(token.reason)
                refs = normalize_outputs(
                    node_spec, ctx, raw, self.artifacts, self.workspace
                )
                for name, ref in refs.items():
                    self.ledger.record_output(run_id, node_run_id, name, ref)
                duration_ms = int((time.perf_counter() - started) * 1000)
                self.ledger.finish_attempt(
                    attempt_id,
                    status="succeeded",
                    exit_code=0,
                    duration_ms=duration_ms,
                    log_path=str(log_path),
                )
                self.ledger.update_node_run(
                    node_run_id,
                    status="succeeded",
                    selected_attempt=attempt_number,
                    error=None,
                    finished=True,
                )
                self.ledger.record_event(
                    run_id,
                    "node_succeeded",
                    node_name=node_spec.name,
                    data={
                        "attempt": attempt_number,
                        "node_run_id": node_run_id,
                        "outputs": sorted(refs),
                    },
                )
                return _NodeOutcome(
                    status="succeeded", node_run_id=node_run_id, outputs=refs
                )
            except CancelledError as exc:
                duration_ms = int((time.perf_counter() - started) * 1000)
                message = redact_text(str(exc) or token.reason, self.secrets)
                self.ledger.finish_attempt(
                    attempt_id,
                    status="cancelled",
                    exit_code=None,
                    error=message,
                    duration_ms=duration_ms,
                    log_path=str(log_path),
                )
                self.ledger.update_node_run(
                    node_run_id,
                    status="cancelled",
                    selected_attempt=attempt_number,
                    error=message,
                    finished=True,
                )
                self.ledger.record_event(
                    run_id,
                    "node_cancelled",
                    node_name=node_spec.name,
                    message=message,
                )
                return _NodeOutcome(
                    status="cancelled", node_run_id=node_run_id, error=message
                )
            except Exception as exc:  # noqa: BLE001 - classified into retry/fail outcomes
                duration_ms = int((time.perf_counter() - started) * 1000)
                message = redact_text(str(exc) or type(exc).__name__, self.secrets)
                self.ledger.finish_attempt(
                    attempt_id,
                    status="failed",
                    exit_code=1,
                    error=message,
                    duration_ms=duration_ms,
                    log_path=str(log_path),
                )
                retryable = isinstance(exc, RetryableError) and local_attempt <= max_retries
                if retryable:
                    self.ledger.record_event(
                        run_id,
                        "node_retry",
                        node_name=node_spec.name,
                        message=message,
                        data={"attempt": attempt_number, "max_retries": max_retries},
                    )
                    delay = min(
                        float(policy.backoff_base) * (2 ** (local_attempt - 1)),
                        float(policy.backoff_max),
                    )
                    delay *= max(0.0, 1.0 + float(policy.jitter) * float(self._jitter()))
                    if delay > 0:
                        self._sleep(delay)
                    continue
                self.ledger.update_node_run(
                    node_run_id,
                    status="failed",
                    selected_attempt=attempt_number,
                    error=message,
                    finished=True,
                )
                self.ledger.record_event(
                    run_id,
                    "node_failed",
                    node_name=node_spec.name,
                    message=message,
                    data={"attempt": attempt_number, "node_run_id": node_run_id},
                )
                return _NodeOutcome(
                    status="failed", node_run_id=node_run_id, error=message
                )
            finally:
                logger.removeHandler(handler)
                handler.close()

    def _make_node_logger(
        self, run_id: str, node_run_id: int, attempt: int, log_path: Path
    ) -> tuple[logging.Logger, logging.FileHandler]:
        logger = logging.getLogger(
            f"struaxis.node.{run_id}.{node_run_id}.{attempt}"
        )
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        handler.addFilter(_LogRedactFilter(self.secrets))
        logger.addHandler(handler)
        logger.addFilter(_LogRedactFilter(self.secrets))
        return logger, handler

    def _append_subprocess_log(self, log_path: Path, stdout: str, stderr: str) -> None:
        text = ""
        if stdout:
            text += stdout
            if not text.endswith("\n"):
                text += "\n"
        if stderr:
            text += stderr
            if not text.endswith("\n"):
                text += "\n"
        if text:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(redact_text(text, self.secrets))

    def _invoke_node(
        self,
        node_spec: NodeSpec,
        *,
        ctx: NodeContext,
        inputs: dict[str, Any],
        config: dict[str, Any],
        token: CancelToken,
        log_path: Path,
    ) -> Any:
        executor = str(node_spec.executor)
        fn = getattr(node_spec, "fn", None) or getattr(node_spec, "raw_fn", None)
        if fn is None:
            raise NodeExecutionError(f"node {node_spec.name!r} has no callable")
        if executor == "local":
            return fn(ctx, inputs, config)
        if executor == "subprocess":
            return self._invoke_subprocess(
                node_spec, ctx=ctx, inputs=inputs, config=config, token=token, log_path=log_path
            )
        handler = self._executors.get(executor)
        if handler is None:
            raise NodeExecutionError(f"unknown executor {executor!r} for node {node_spec.name!r}")
        if hasattr(handler, "execute"):
            return handler.execute(node_spec, ctx, inputs, config)
        return handler(node_spec, ctx, inputs, config)

    def _invoke_subprocess(
        self,
        node_spec: NodeSpec,
        *,
        ctx: NodeContext,
        inputs: dict[str, Any],
        config: dict[str, Any],
        token: CancelToken,
        log_path: Path,
    ) -> Any:
        fn = getattr(node_spec, "fn", None) or getattr(node_spec, "raw_fn", None)
        module_name = getattr(fn, "__module__", None)
        qualname = getattr(fn, "__qualname__", None)
        if not module_name or not qualname:
            raise NodeExecutionError(
                f"subprocess node {node_spec.name!r} function is not importable"
            )
        result_path = ctx.workdir / ".worker_result.json"
        result_path.unlink(missing_ok=True)
        payload = {
            "module": module_name,
            "qualname": qualname,
            "node_name": node_spec.name,
            "run_id": ctx.run_id,
            "node_run_id": ctx.node_run_id,
            "attempt": ctx.attempt,
            "home": str(self.home),
            "workspace": str(self.workspace),
            "workdir": str(ctx.workdir),
            "artifacts_root": str(_artifact_root(self.artifacts)),
            "config": config,
            "inputs": {name: _encode_worker_input(value) for name, value in inputs.items()},
            "output_names": list(node_spec.outputs),
            "output_kinds": {
                name: marker.kind.value for name, marker in node_spec.outputs.items()
            },
            "result_path": str(result_path),
        }
        try:
            payload_text = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise NodeExecutionError(f"worker payload is not JSON-serializable: {exc}") from exc
        env = os.environ.copy()
        paths: list[str] = []
        source_file = getattr(getattr(fn, "__code__", None), "co_filename", None)
        if source_file:
            paths.append(str(Path(source_file).resolve().parent))
        for entry in sys.path:
            if entry:
                paths.append(str(Path(entry).resolve()))
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            paths.append(existing_pythonpath)
        seen: list[str] = []
        for item in paths:
            for piece in item.split(os.pathsep):
                if piece and piece not in seen:
                    seen.append(piece)
        env["PYTHONPATH"] = os.pathsep.join(seen)
        proc = subprocess.Popen(
            [sys.executable, "-m", "struaxis._worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.workspace),
            env=env,
        )
        stdout = ""
        stderr = ""
        try:
            try:
                stdout, stderr = proc.communicate(input=payload_text, timeout=0.05)
            except subprocess.TimeoutExpired:
                while True:
                    if token.is_set():
                        proc.terminate()
                        try:
                            stdout, stderr = proc.communicate(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            stdout, stderr = proc.communicate()
                        self._append_subprocess_log(log_path, stdout or "", stderr or "")
                        raise CancelledError(token.reason) from None
                    try:
                        stdout, stderr = proc.communicate(timeout=0.05)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        finally:
            if proc.poll() is None:
                proc.kill()
                stdout, stderr = proc.communicate()
        self._append_subprocess_log(log_path, stdout or "", stderr or "")
        if not result_path.is_file():
            tail = redact_text((stderr or stdout or "").strip(), self.secrets)
            raise NodeExecutionError(
                f"worker for node {node_spec.name!r} exited {proc.returncode} without a result"
                + (f": {tail[-500:]}" if tail else "")
            )
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NodeExecutionError(f"worker result is unreadable: {exc}") from exc
        finally:
            with contextlib.suppress(OSError):
                result_path.unlink(missing_ok=True)
        if not isinstance(result, dict):
            raise NodeExecutionError("worker result is not an object")
        if not result.get("ok"):
            message = redact_text(
                str(result.get("message") or result.get("error_type") or "worker failed"),
                self.secrets,
            )
            if result.get("retryable"):
                raise RetryableError(message)
            raise NodeExecutionError(message)
        refs: dict[str, ArtifactRef] = {}
        raw_refs = result.get("outputs") or {}
        if not isinstance(raw_refs, Mapping):
            raise NodeExecutionError("worker outputs are not an object")
        for name, raw_ref in raw_refs.items():
            try:
                ref = ArtifactRef.from_dict(raw_ref)
            except Exception as exc:  # noqa: BLE001
                raise NodeExecutionError(f"invalid worker artifact for {name!r}: {exc}") from exc
            if not self.artifacts.verify(ref, workspace=self.workspace):
                raise NodeExecutionError(
                    f"worker artifact for {name!r} is missing or corrupt"
                )
            refs[str(name)] = ref
        return refs


# Avoid unused-symbol warnings in strict lint configurations.
_ = (sha256_bytes, redact_value)
