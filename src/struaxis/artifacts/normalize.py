"""Normalize raw node return values into stored artifacts."""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from struaxis.artifacts.refs import ArtifactRef
from struaxis.artifacts.store import ArtifactStore
from struaxis.core.errors import ArtifactMissingError, NodeExecutionError
from struaxis.core.types import TypeKind


def _marker_kind(marker: Any) -> TypeKind:
    kind = getattr(marker, "kind", None)
    if isinstance(kind, TypeKind):
        return kind
    raise NodeExecutionError(f"unsupported output type marker: {marker!r}")


def _coerce_ref(ref: ArtifactRef, *, name: str, store: ArtifactStore, workspace: Path) -> ArtifactRef:
    if ref.logical_name is None:
        ref = dataclasses.replace(ref, logical_name=name)
    if not store.verify(ref, workspace=workspace):
        raise ArtifactMissingError(f"output artifact is missing or corrupt: {name} ({ref.sha256})")
    return ref


def normalize_outputs(
    node_spec: Any,
    ctx: Any,
    raw_outputs: Any,
    store: ArtifactStore,
    workspace: Path | str,
) -> dict[str, ArtifactRef]:
    """Validate declared node outputs and store them as artifacts."""

    workspace_path = Path(workspace)
    if not isinstance(raw_outputs, Mapping):
        raise NodeExecutionError(
            f"node {node_spec.name!r} must return a mapping of declared outputs, "
            f"got {type(raw_outputs).__name__}"
        )
    declared: Mapping[str, Any] = node_spec.outputs
    missing = [name for name in declared if name not in raw_outputs]
    extra = sorted(set(raw_outputs) - set(declared))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing outputs: {missing}")
        if extra:
            parts.append(f"undeclared outputs: {extra}")
        raise NodeExecutionError(f"node {node_spec.name!r} output mismatch ({'; '.join(parts)})")

    reference_names = set(getattr(ctx, "reference_outputs", set()) or set())
    refs: dict[str, ArtifactRef] = {}
    for name, marker in declared.items():
        value = raw_outputs[name]
        kind = _marker_kind(marker)
        if isinstance(value, ArtifactRef):
            refs[name] = _coerce_ref(value, name=name, store=store, workspace=workspace_path)
            continue
        if kind is TypeKind.ARTIFACT:
            raise NodeExecutionError(f"output {name!r} must be an ArtifactRef")

        if isinstance(value, (bytes, bytearray)):
            if kind is TypeKind.TEXT:
                ref = store.put_bytes(
                    bytes(value), logical_name=name, media_type="text/plain; charset=utf-8"
                )
            elif kind is TypeKind.FILE:
                ref = store.put_bytes(
                    bytes(value), logical_name=name, media_type="application/octet-stream"
                )
            else:
                raise NodeExecutionError(
                    f"output {name!r} bytes are not valid for {kind.value} output"
                )
            refs[name] = ref
            continue

        if isinstance(value, (str, os.PathLike)) and kind in (
            TypeKind.FILE,
            TypeKind.TEXT,
        ):
            is_path = isinstance(value, os.PathLike)
            path = Path(value) if is_path else None
            if is_path or (kind is TypeKind.FILE):
                if path is None:
                    path = Path(str(value))
                if not path.is_file():
                    raise NodeExecutionError(f"output file does not exist for {name!r}: {path}")
                reference = name in reference_names
                ref = store.put_file(
                    path,
                    logical_name=name,
                    media_type="text/plain; charset=utf-8" if kind is TypeKind.TEXT else None,
                    reference=reference,
                    relative_to=workspace_path if reference else None,
                )
            else:  # Text + str is inline text content
                ref = store.put_bytes(
                    str(value).encode("utf-8"),
                    logical_name=name,
                    media_type="text/plain; charset=utf-8",
                )
            refs[name] = _coerce_ref(ref, name=name, store=store, workspace=workspace_path)
            continue

        if kind in (TypeKind.JSON, TypeKind.VALUE):
            if isinstance(value, os.PathLike):
                path = Path(value)
                if not path.is_file():
                    raise NodeExecutionError(f"output file does not exist for {name!r}: {path}")
                try:
                    json.loads(path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise NodeExecutionError(
                        f"output file for {name!r} is not valid JSON: {exc}"
                    ) from exc
                reference = name in reference_names
                ref = store.put_file(
                    path,
                    logical_name=name,
                    media_type="application/json" if kind is TypeKind.JSON else "text/plain",
                    reference=reference,
                    relative_to=workspace_path if reference else None,
                )
            else:
                try:
                    ref = store.put_json(value, logical_name=name)
                except (TypeError, ValueError) as exc:
                    raise NodeExecutionError(
                        f"output {name!r} is not JSON-serializable: {exc}"
                    ) from exc
            refs[name] = _coerce_ref(ref, name=name, store=store, workspace=workspace_path)
            continue

        raise NodeExecutionError(
            f"unsupported value of type {type(value).__name__} for output {name!r}"
        )
    return refs
