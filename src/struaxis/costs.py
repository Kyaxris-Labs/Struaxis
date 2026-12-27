"""Read-only cost and token usage reporting from the run ledger.

``cost_report`` aggregates usage rows (teacher/batch/LLM calls) and remote GPU
leases without mutating the ledger. Active lease cost is an estimate based on
``hourly_cost`` and elapsed lease time; released lease cost uses the recorded
release time, so both are clearly labeled estimates rather than billed
amounts. Arbitrary lease/usage metadata is not copied into the report, and
lease metadata that is included is passed through redaction.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from struaxis.adapters.lifecycle import (
    LeaseRecord,
    format_timestamp,
    lease_is_active,
    lease_spend_usd,
    parse_timestamp,
)
from struaxis.redaction import redact_value

__all__ = ["cost_report"]


def _round_usd(value: float) -> float:
    return round(float(value), 10) + 0.0


def _resolve_now(now: Any) -> float:
    value = now
    if callable(value):
        value = value()
    if value is None:
        return time.time()
    return parse_timestamp(value)


def _new_bucket() -> dict[str, Any]:
    return {
        "spend_usd": 0.0,
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_requests": 0,
        "uncached_requests": 0,
    }


def _accumulate(bucket: dict[str, Any], row: Mapping[str, Any]) -> None:
    prompt = int(row.get("prompt_tokens") or 0)
    completion = int(row.get("completion_tokens") or 0)
    try:
        cost = float(row.get("cost_usd") or 0.0)
    except (TypeError, ValueError):
        cost = 0.0
    cached = bool(row.get("cached"))
    bucket["requests"] += 1
    bucket["prompt_tokens"] += prompt
    bucket["completion_tokens"] += completion
    bucket["total_tokens"] += prompt + completion
    bucket["spend_usd"] = _round_usd(bucket["spend_usd"] + cost)
    if cached:
        bucket["cached_requests"] += 1
    else:
        bucket["uncached_requests"] += 1


def _group_bucket(groups: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
    bucket = groups.get(key)
    if bucket is None:
        bucket = _new_bucket()
        groups[key] = bucket
    return bucket


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def cost_report(
    ledger: Any, *, run_id: str | None = None, now: Any = None
) -> dict[str, Any]:
    """Return a JSON-safe cost/token report from ``ledger`` without mutating it.

    ``run_id`` filters usage rows to that run and leases whose metadata carries
    a matching ``run_id``. ``now`` (epoch seconds, ``datetime`` or ISO string)
    controls elapsed-time estimates for active leases and ``generated_at``.
    """

    if ledger is None:
        raise ValueError("ledger is required for cost_report")
    list_usage = getattr(ledger, "list_usage", None)
    list_leases = getattr(ledger, "list_leases", None)
    if not callable(list_usage):
        raise ValueError("ledger does not provide list_usage()")
    if not callable(list_leases):
        raise ValueError("ledger does not provide list_leases()")

    now_epoch = _resolve_now(now)
    generated_at = format_timestamp(now_epoch)

    raw_usage = list_usage(run_id)
    usage_rows = (
        [row for row in raw_usage if isinstance(row, Mapping)]
        if isinstance(raw_usage, list)
        else []
    )

    usage_totals = _new_bucket()
    cached_bucket = _new_bucket()
    uncached_bucket = _new_bucket()
    by_provider: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    by_run_id: dict[str, dict[str, Any]] = {}
    by_node_name: dict[str, dict[str, Any]] = {}

    for row in usage_rows:
        _accumulate(usage_totals, row)
        if bool(row.get("cached")):
            _accumulate(cached_bucket, row)
        else:
            _accumulate(uncached_bucket, row)
        provider_key = str(row.get("provider") or "unknown")
        model_key = str(row.get("model") or "unknown")
        raw_run_key = row.get("run_id")
        run_key = "unassigned" if raw_run_key is None or raw_run_key == "" else str(raw_run_key)
        raw_node_key = row.get("node_name")
        node_key = (
            "unassigned" if raw_node_key is None or raw_node_key == "" else str(raw_node_key)
        )
        _accumulate(_group_bucket(by_provider, provider_key), row)
        _accumulate(_group_bucket(by_model, model_key), row)
        _accumulate(_group_bucket(by_run_id, run_key), row)
        _accumulate(_group_bucket(by_node_name, node_key), row)

    raw_leases = list_leases()
    lease_rows = (
        [row for row in raw_leases if isinstance(row, Mapping)]
        if isinstance(raw_leases, list)
        else []
    )
    if run_id is not None:
        filtered_leases: list[Mapping[str, Any]] = []
        for row in lease_rows:
            meta = row.get("metadata")
            if isinstance(meta, Mapping) and str(meta.get("run_id")) == str(run_id):
                filtered_leases.append(row)
        lease_rows = filtered_leases

    lease_items: list[dict[str, Any]] = []
    lease_by_provider: dict[str, dict[str, Any]] = {}
    lease_spend_total = 0.0
    active_count = 0
    released_count = 0

    for row in lease_rows:
        record = LeaseRecord.from_ledger(row)
        active = lease_is_active(record)
        spend = lease_spend_usd(record, now_epoch=now_epoch)
        metadata = record.metadata
        item = {
            "lease_id": record.lease_id,
            "provider": record.provider,
            "instance_id": record.instance_id,
            "status": record.status,
            "active": active,
            "hourly_cost": record.hourly_cost,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "heartbeat_at": record.heartbeat_at,
            "expires_at": record.expires_at,
            "released_at": record.released_at,
            "closed_at": _json_scalar(metadata.get("closed_at")),
            "run_id": _json_scalar(metadata.get("run_id")),
            "node_name": _json_scalar(metadata.get("node_name")),
            "reason": _json_scalar(metadata.get("reason") or metadata.get("close_reason")),
            "estimated_spend_usd": spend,
            "metadata": redact_value(metadata),
        }
        lease_items.append(item)

        bucket = lease_by_provider.get(record.provider)
        if bucket is None:
            bucket = {
                "count": 0,
                "active": 0,
                "released": 0,
                "estimated_accrued_usd": 0.0,
            }
            lease_by_provider[record.provider] = bucket
        bucket["count"] += 1
        if active:
            bucket["active"] += 1
            active_count += 1
        else:
            bucket["released"] += 1
            released_count += 1
        bucket["estimated_accrued_usd"] = _round_usd(
            bucket["estimated_accrued_usd"] + spend
        )
        lease_spend_total = _round_usd(lease_spend_total + spend)

    usage_spend = usage_totals["spend_usd"]
    total_spend = _round_usd(usage_spend + lease_spend_total)

    totals = {
        "spend_usd": total_spend,
        "usage_spend_usd": usage_spend,
        "lease_spend_usd": lease_spend_total,
        "estimated_lease_spend_usd": lease_spend_total,
        "requests": usage_totals["requests"],
        "prompt_tokens": usage_totals["prompt_tokens"],
        "completion_tokens": usage_totals["completion_tokens"],
        "total_tokens": usage_totals["total_tokens"],
        "cached_requests": usage_totals["cached_requests"],
        "uncached_requests": usage_totals["uncached_requests"],
        "cached_spend_usd": cached_bucket["spend_usd"],
        "uncached_spend_usd": uncached_bucket["spend_usd"],
    }

    active_items = [item for item in lease_items if item["active"]]
    released_items = [item for item in lease_items if not item["active"]]

    return {
        "run_id": run_id,
        "generated_at": generated_at,
        "totals": totals,
        "cached": dict(cached_bucket),
        "uncached": dict(uncached_bucket),
        "by_provider": by_provider,
        "by_model": by_model,
        "by_run_id": by_run_id,
        "by_node_name": by_node_name,
        "usage": {
            "spend_usd": usage_spend,
            "requests": usage_totals["requests"],
            "prompt_tokens": usage_totals["prompt_tokens"],
            "completion_tokens": usage_totals["completion_tokens"],
            "total_tokens": usage_totals["total_tokens"],
            "cached": dict(cached_bucket),
            "uncached": dict(uncached_bucket),
        },
        "leases": {
            "count": len(lease_items),
            "active": active_count,
            "released": released_count,
            "estimated_accrued_usd": lease_spend_total,
            "estimated_spend_usd": lease_spend_total,
            "by_provider": lease_by_provider,
            "items": lease_items,
            "active_leases": active_items,
            "released_leases": released_items,
        },
    }
