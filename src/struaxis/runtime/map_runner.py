"""Bounded per-item map execution and per-item result cache for map nodes."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from struaxis.artifacts.refs import canonical_json_bytes, sha256_bytes
from struaxis.core.errors import CancelledError, NodeExecutionError, RetryableError
from struaxis.core.node import MapNodeSpec

MAP_ITEM_CACHE_SCHEMA = "struaxis-map-item-v1"
_CACHE_MISS = object()


def _item_label(index: int, item: Any) -> str:
    label = f"item {index}"
    if isinstance(item, Mapping) and "id" in item:
        label += f" (id={item['id']!r})"
    return label


def _item_content_sha(node_spec: MapNodeSpec, index: int, item: Any) -> str:
    try:
        return sha256_bytes(canonical_json_bytes(item))
    except (TypeError, ValueError) as exc:
        raise NodeExecutionError(
            f"map node {node_spec.name!r} input {_item_label(index, item)} "
            f"is not JSON-serializable: {exc}"
        ) from exc


def _item_cache_key(signature: Mapping[str, Any], item_sha256: str) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema": MAP_ITEM_CACHE_SCHEMA,
                "signature": signature,
                "item_sha256": item_sha256,
            }
        )
    )


def _read_item_cache(path: Path) -> Any:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return _CACHE_MISS
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != MAP_ITEM_CACHE_SCHEMA
        or "result" not in payload
    ):
        return _CACHE_MISS
    result = payload["result"]
    try:
        canonical_json_bytes(result)
    except (TypeError, ValueError):
        return _CACHE_MISS
    return result


def _write_item_cache(path: Path, result: Any) -> None:
    try:
        payload = {"schema": MAP_ITEM_CACHE_SCHEMA, "result": result}
        data = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
    except OSError:
        # Cache persistence is best-effort; failing to write must not fail the node.
        return


def _check_cancelled(token: Any) -> None:
    if token is not None and token.is_set():
        raise CancelledError(str(getattr(token, "reason", "cancelled")))


def run_map_items(
    node_spec: MapNodeSpec,
    fn: Callable[..., Any],
    *,
    items: Sequence[Any],
    ctx: Any,
    config: Mapping[str, Any],
    signature: Mapping[str, Any],
    cache_dir: Path,
    cache_enabled: bool,
    sleep: Callable[[float], None],
    jitter: Callable[[], float],
    token: Any,
) -> tuple[list[Any], dict[str, int]]:
    """Run ``fn(ctx, item, config)`` for each item with bounded concurrency.

    Results are returned in input order. ``RetryableError`` failures are
    retried per item using the node's retry policy; once exhausted (or on a
    non-retryable error) a :class:`NodeExecutionError` naming the failing item
    index (and ``id`` when the item is a mapping with an ``id`` key) is raised
    as a non-retryable node error.
    """

    if not items:
        return [], {"items": 0, "cached_items": 0, "executed_items": 0, "retries": 0}

    policy = node_spec.retry_policy
    max_retries = int(policy.max_retries)

    def run_item(index: int, item: Any) -> tuple[Any, bool, int]:
        _check_cancelled(token)
        label = _item_label(index, item)
        item_sha = _item_content_sha(node_spec, index, item)
        cache_path = cache_dir / f"{_item_cache_key(signature, item_sha)}.json"
        if cache_enabled:
            cached = _read_item_cache(cache_path)
            if cached is not _CACHE_MISS:
                return cached, True, 0
        attempt = 0
        retries_used = 0
        while True:
            _check_cancelled(token)
            attempt += 1
            try:
                result = fn(ctx, item, config)
            except CancelledError:
                raise
            except RetryableError as exc:
                if attempt <= max_retries:
                    retries_used += 1
                    delay = min(
                        float(policy.backoff_base) * (2 ** (attempt - 1)),
                        float(policy.backoff_max),
                    )
                    delay *= max(0.0, 1.0 + float(policy.jitter) * float(jitter()))
                    if delay > 0:
                        sleep(delay)
                    continue
                raise NodeExecutionError(
                    f"map node {node_spec.name!r} failed at {label} "
                    f"after {attempt} attempt(s): {exc}"
                ) from exc
            except NodeExecutionError as exc:
                raise NodeExecutionError(
                    f"map node {node_spec.name!r} failed at {label}: {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001 - wrapped for node-level reporting
                raise NodeExecutionError(
                    f"map node {node_spec.name!r} failed at {label}: {exc}"
                ) from exc
            _check_cancelled(token)
            try:
                canonical_json_bytes(result)
            except (TypeError, ValueError) as exc:
                raise NodeExecutionError(
                    f"map node {node_spec.name!r} result at {label} "
                    f"is not JSON-serializable: {exc}"
                ) from exc
            if cache_enabled:
                _write_item_cache(cache_path, result)
            return result, False, retries_used

    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=node_spec.max_concurrency,
        thread_name_prefix=f"struaxis-map-{node_spec.name}",
    )
    futures: list[concurrent.futures.Future[tuple[Any, bool, int]]] = []
    results: list[Any] = []
    cached_count = 0
    retry_count = 0
    try:
        for index, item in enumerate(items):
            futures.append(pool.submit(run_item, index, item))
        for future in futures:
            result, was_cached, retries_used = future.result()
            results.append(result)
            if was_cached:
                cached_count += 1
            retry_count += retries_used
    except BaseException:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    stats = {
        "items": len(items),
        "cached_items": cached_count,
        "executed_items": len(items) - cached_count,
        "retries": retry_count,
    }
    return results, stats
