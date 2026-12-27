"""Pipeline declarations: validation, bindings and graph materialization."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any

from struaxis.core.errors import DagValidationError
from struaxis.core.graph import Graph
from struaxis.core.node import MapNodeSpec, NodeSpec
from struaxis.core.types import TypeMarker


def _json_safe(value: Any) -> Any:
    """Convert declaration values into plain JSON-serializable structures."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, TypeMarker):
        return value.kind.value
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_json_safe(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    return str(value)


def _marker_value(marker: Any) -> str:
    if isinstance(marker, TypeMarker):
        return marker.kind.value
    return str(marker)


def _unknown_target_message(key: str, node_map: Mapping[str, NodeSpec]) -> str:
    if "." not in key:
        return f"binding target {key!r} must have the form 'node.input'"
    node_name, _, input_name = key.partition(".")
    if node_name not in node_map:
        return f"binding target {key!r} references unknown node {node_name!r}"
    if not input_name:
        return f"binding target {key!r} is missing an input name"
    return f"binding target {key!r} references unknown input {input_name!r} on node {node_name!r}"


def _unknown_source_message(
    key: str, source: str, node_map: Mapping[str, NodeSpec], pipeline_inputs: set[str]
) -> str:
    if "." in source:
        node_name, _, output_name = source.rpartition(".")
        if node_name in node_map:
            return (
                f"binding {key!r} references unknown output {output_name!r} on node {node_name!r}"
            )
        return (
            f"binding {key!r} references unknown upstream source {source!r} "
            f"(unknown node {node_name!r})"
        )
    declared = ", ".join(sorted(pipeline_inputs)) or "(none)"
    return (
        f"binding {key!r} references unknown pipeline input {source!r}; "
        f"declared pipeline inputs: {declared}"
    )


class Pipeline:
    """Declarative pipeline: nodes, typed inputs, explicit bindings and config.

    The constructor stores the declaration without validating it. Call
    :meth:`validate`, :meth:`topological_order` or access :attr:`graph` to
    validate and build the dependency graph.
    """

    def __init__(
        self,
        name: str,
        version: str = "1",
        nodes: Sequence[NodeSpec] = (),
        inputs: Mapping[str, TypeMarker] | None = None,
        bindings: Mapping[str, str] | None = None,
        config: Mapping[str, Any] | None = None,
        max_parallel: int = 1,
        fail_fast: bool = True,
    ) -> None:
        self.name = name
        self.version = version if isinstance(version, str) else str(version)
        self.nodes: tuple[NodeSpec, ...] = tuple(nodes) if nodes is not None else ()
        self.inputs: dict[str, TypeMarker] = dict(inputs) if inputs is not None else {}
        self.bindings: dict[str, str] = dict(bindings) if bindings is not None else {}
        self.config: dict[str, Any] = dict(config) if config is not None else {}
        self.max_parallel = max_parallel
        self.fail_fast = fail_fast

    def __repr__(self) -> str:
        return (
            f"Pipeline(name={self.name!r}, version={self.version!r}, "
            f"nodes={[spec.name for spec in self.nodes]!r}, max_parallel={self.max_parallel!r})"
        )

    # -- convenience accessors ---------------------------------------------

    @property
    def node_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.nodes)

    @property
    def node_map(self) -> dict[str, NodeSpec]:
        mapping: dict[str, NodeSpec] = {}
        for spec in self.nodes:
            if not isinstance(spec, NodeSpec):
                raise DagValidationError(
                    f"pipeline nodes must be NodeSpec instances, got {type(spec).__name__}"
                )
            if spec.name in mapping:
                raise DagValidationError(f"duplicate node names: {spec.name!r}")
            mapping[spec.name] = spec
        return mapping

    def node(self, name: str) -> NodeSpec:
        for spec in self.nodes:
            if isinstance(spec, NodeSpec) and spec.name == name:
                return spec
        raise KeyError(f"unknown node: {name!r}")

    def binding_for(self, node_name: str, input_name: str) -> str | None:
        """Return the binding source for ``node_name.input_name``, if any."""

        return self.bindings.get(f"{node_name}.{input_name}")

    # -- validation ---------------------------------------------------------

    def _validate_basics(self) -> dict[str, NodeSpec]:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DagValidationError("pipeline name must be a non-empty string")
        if (
            isinstance(self.max_parallel, bool)
            or not isinstance(self.max_parallel, int)
            or self.max_parallel < 1
        ):
            raise DagValidationError(
                f"max_parallel must be an integer >= 1, got {self.max_parallel!r}"
            )
        if not isinstance(self.fail_fast, bool):
            raise DagValidationError(f"fail_fast must be a bool, got {self.fail_fast!r}")
        if not isinstance(self.inputs, Mapping):
            raise DagValidationError("pipeline inputs must be a mapping")
        if not isinstance(self.bindings, Mapping):
            raise DagValidationError("pipeline bindings must be a mapping")

        node_map: dict[str, NodeSpec] = {}
        duplicates: list[str] = []
        for spec in self.nodes:
            if not isinstance(spec, NodeSpec):
                raise DagValidationError(
                    f"pipeline nodes must be NodeSpec instances, got {type(spec).__name__}"
                )
            if not isinstance(spec.name, str) or not spec.name.strip():
                raise DagValidationError(f"node names must be non-empty strings, got {spec.name!r}")
            if spec.name in node_map:
                if spec.name not in duplicates:
                    duplicates.append(spec.name)
                continue
            node_map[spec.name] = spec
        if duplicates:
            raise DagValidationError(f"duplicate node names: {', '.join(duplicates)}")

        for input_name, marker in self.inputs.items():
            if not isinstance(input_name, str) or not input_name.strip():
                raise DagValidationError(
                    f"pipeline input names must be non-empty strings, got {input_name!r}"
                )
            if not isinstance(marker, TypeMarker):
                raise DagValidationError(
                    f"pipeline input {input_name!r} must use a TypeMarker, got {marker!r}"
                )
        return node_map

    def _validate_bindings(self, node_map: Mapping[str, NodeSpec]) -> list[tuple[str, str]]:
        target_map: dict[str, tuple[str, str]] = {}
        source_map: dict[str, tuple[str, str]] = {}
        for spec in self.nodes:
            for input_name in spec.inputs:
                key = f"{spec.name}.{input_name}"
                pair = (spec.name, input_name)
                if key in target_map and target_map[key] != pair:
                    raise DagValidationError(f"ambiguous binding target {key!r}")
                target_map[key] = pair
            for output_name in spec.outputs:
                key = f"{spec.name}.{output_name}"
                pair = (spec.name, output_name)
                if key in source_map and source_map[key] != pair:
                    raise DagValidationError(f"ambiguous upstream output reference {key!r}")
                source_map[key] = pair

        pipeline_inputs = set(self.inputs)
        edges: list[tuple[str, str]] = []
        seen_edges: set[tuple[str, str]] = set()

        for raw_key, source in self.bindings.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise DagValidationError(
                    f"binding target must be a non-empty string, got {raw_key!r}"
                )
            target = target_map.get(raw_key)
            if target is None:
                raise DagValidationError(_unknown_target_message(raw_key, node_map))
            target_node, _ = target

            if not isinstance(source, str) or not source.strip():
                raise DagValidationError(
                    f"binding {raw_key!r} must reference a pipeline input or upstream node "
                    f"output, got {source!r}"
                )
            if source in pipeline_inputs:
                continue
            upstream = source_map.get(source)
            if upstream is None:
                raise DagValidationError(
                    _unknown_source_message(raw_key, source, node_map, pipeline_inputs)
                )
            upstream_node, _ = upstream
            edge = (upstream_node, target_node)
            if edge not in seen_edges:
                seen_edges.add(edge)
                edges.append(edge)

        missing: list[str] = []
        for spec in self.nodes:
            for input_name in spec.inputs:
                key = f"{spec.name}.{input_name}"
                if key not in self.bindings:
                    missing.append(key)
        if missing:
            raise DagValidationError(f"unbound node inputs: {', '.join(missing)}")
        return edges

    def _validated_graph(self) -> Graph:
        node_map = self._validate_basics()
        edges = self._validate_bindings(node_map)
        graph = Graph([spec.name for spec in self.nodes], edges)
        try:
            graph.validate()
        except DagValidationError as exc:
            raise DagValidationError(f"invalid pipeline {self.name!r}: {exc}") from exc
        return graph

    def validate(self) -> None:
        """Validate the declaration, bindings and DAG structure."""

        self._validated_graph()

    @property
    def graph(self) -> Graph:
        """Return the validated dependency graph."""

        return self._validated_graph()

    def topological_order(self) -> list[str]:
        """Validate and return the deterministic topological node order."""

        return self._validated_graph().topological_order()

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable declaration summary."""

        node_summaries: list[dict[str, Any]] = []
        for spec in self.nodes:
            if not isinstance(spec, NodeSpec):
                continue
            summary: dict[str, Any] = {
                "name": spec.name,
                "version": spec.version,
                "inputs": {
                    str(name): _marker_value(marker) for name, marker in spec.inputs.items()
                },
                "outputs": {
                    str(name): _marker_value(marker) for name, marker in spec.outputs.items()
                },
                "config_keys": list(spec.config_keys),
                "executor": spec.executor,
                "retries": spec.retry_policy.max_retries,
                "retry_policy": {
                    "max_retries": spec.retry_policy.max_retries,
                    "backoff_base": spec.retry_policy.backoff_base,
                    "backoff_max": spec.retry_policy.backoff_max,
                    "jitter": spec.retry_policy.jitter,
                },
                "cache": bool(spec.cache),
                "resources": list(spec.resources),
                "source_fingerprint": spec.source_fingerprint,
                "source_files": list(spec.source_files),
                "config_files": list(spec.config_files),
                "env_keys": list(spec.env_keys),
                "timeout_seconds": spec.timeout_seconds,
            }
            if isinstance(spec, MapNodeSpec):
                summary["map"] = {
                    "max_concurrency": spec.max_concurrency,
                    "items_input": spec.items_input,
                    "results_output": spec.results_output,
                }
            node_summaries.append(summary)
        return {
            "name": self.name,
            "version": self.version,
            "max_parallel": self.max_parallel,
            "fail_fast": bool(self.fail_fast),
            "inputs": {str(name): _marker_value(marker) for name, marker in self.inputs.items()},
            "config": _json_safe(dict(self.config)),
            "bindings": {
                str(key): (value if isinstance(value, str) else str(value))
                for key, value in self.bindings.items()
            },
            "nodes": node_summaries,
        }
