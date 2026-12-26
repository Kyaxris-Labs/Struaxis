"""Subprocess worker protocol used by the ``subprocess`` node executor."""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from struaxis.artifacts.normalize import normalize_outputs
from struaxis.artifacts.refs import ArtifactRef
from struaxis.artifacts.store import ArtifactStore
from struaxis.core.context import NodeContext
from struaxis.core.errors import RetryableError, StruaxisError
from struaxis.core.types import TypeKind, TypeMarker
from struaxis.redaction import redact_text

_SECRET_ENV_TOKENS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")


def env_secret_values() -> tuple[str, ...]:
    """Collect secret-looking environment values only for redaction, never for output."""

    values: list[str] = []
    for name, value in os.environ.items():
        upper = name.upper()
        if len(value) >= 8 and any(token in upper for token in _SECRET_ENV_TOKENS):
            values.append(value)
    return tuple(sorted(set(values), key=len, reverse=True))


def _decode_inputs(encoded: Mapping[str, Any] | None) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for name, entry in (encoded or {}).items():
        if entry.get("kind") == "artifact":
            decoded[name] = ArtifactRef.from_dict(entry["data"])
        else:
            decoded[name] = entry.get("data")
    return decoded


def _resolve_callable(module_name: str, qualname: str) -> Any:
    if "<locals>" in qualname:
        raise RuntimeError(f"cannot import local function {module_name}:{qualname}")
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _artifact_root(store: ArtifactStore) -> Path:
    for attr in ("root", "base_dir", "_root"):
        value = getattr(store, attr, None)
        if value is not None:
            return Path(value)
    raise RuntimeError("artifact store does not expose its root path")


def _redacting_stderr_logger(secrets: tuple[str, ...]) -> logging.Logger:
    logger = logging.getLogger("struaxis.worker")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    class _Filter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.msg = redact_text(record.getMessage(), secrets)
            record.args = ()
            return True

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(_Filter())
    logger.addHandler(handler)
    return logger


def run_worker(payload: Mapping[str, Any]) -> int:
    """Execute one node payload inside a worker process and write the result file."""

    result_path = Path(payload["result_path"])
    secrets = env_secret_values()
    try:
        fn = _resolve_callable(payload["module"], payload["qualname"])
        store = ArtifactStore(Path(payload["artifacts_root"]), workspace=payload["workspace"])
        inputs = _decode_inputs(payload.get("inputs"))
        config = payload.get("config") or {}
        workspace = Path(payload["workspace"])
        workdir = Path(payload["workdir"])
        output_names = tuple(payload.get("output_names") or ())
        logger = _redacting_stderr_logger(secrets)
        ctx = NodeContext(
            run_id=payload["run_id"],
            node_run_id=payload.get("node_run_id"),
            node_name=payload["node_name"],
            attempt=int(payload.get("attempt", 1)),
            workdir=workdir,
            home=Path(payload["home"]),
            config=config,
            workspace=workspace,
            artifacts=store,
            logger=logger,
            secrets=secrets,
            adapters={"worker": True},
            output_names=output_names,
            output_paths={name: workdir / "outputs" / name for name in output_names},
        )
        raw_outputs = fn(ctx, inputs, config)
        spec_like = SimpleNamespace(
            name=payload["node_name"],
            outputs={
                name: TypeMarker(TypeKind(kind))
                for name, kind in (payload.get("output_kinds") or {}).items()
            },
        )
        refs = normalize_outputs(spec_like, ctx, raw_outputs, store, workspace)
        result = {"ok": True, "outputs": {name: ref.to_dict() for name, ref in refs.items()}}
        _atomic_write_json(result_path, result)
        return 0
    except BaseException as exc:  # noqa: BLE001 - worker converts every failure to a result file
        retryable = isinstance(exc, RetryableError)
        message = redact_text(str(exc) or type(exc).__name__, secrets)
        if not isinstance(exc, (StruaxisError, OSError, ValueError, RuntimeError, TypeError)):
            # Unexpected programming errors are permanent node failures.
            retryable = False
        result = {
            "ok": False,
            "error_type": type(exc).__name__,
            "retryable": retryable,
            "message": message,
            "traceback": redact_text(traceback.format_exc(), secrets),
        }
        try:
            _atomic_write_json(result_path, result)
            return 0
        except OSError:
            print(redact_text(traceback.format_exc(), secrets), file=sys.stderr)
            return 2
