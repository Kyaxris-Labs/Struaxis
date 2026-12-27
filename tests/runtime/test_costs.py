"""Tests for read-only ledger cost/token reporting."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from struaxis.adapters.lifecycle import RemoteLeaseManager, format_timestamp
from struaxis.costs import cost_report
from struaxis.ledger import Ledger
from struaxis.redaction import REDACTED

BASE = 1_700_000_000.0


class FakeClock:
    def __init__(self, start: float = BASE) -> None:
        self.value = float(start)

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def ledger(tmp_path: Path):
    led = Ledger(tmp_path / "ledger.sqlite3")
    try:
        yield led
    finally:
        led.close()


def _seed_usage(ledger: Ledger) -> None:
    ledger.create_run("run-1", "pipeline-a")
    ledger.create_run("run-2", "pipeline-b")
    ledger.record_usage(
        "run-1",
        provider="openai",
        model="gpt-4o",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.5,
        node_name="train",
        cached=False,
        metadata={"api_key": "usage-secret-xyz-123", "note": "ok"},
    )
    ledger.record_usage(
        "run-1",
        provider="openai",
        model="gpt-4o",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.1,
        node_name="train",
        cached=True,
    )
    ledger.record_usage(
        "run-2",
        provider="anthropic",
        model="claude",
        prompt_tokens=300,
        completion_tokens=100,
        cost_usd=1.2,
        node_name="eval",
        cached=False,
    )


def test_empty_cost_report_is_zeroed_and_json_safe(ledger):
    report = cost_report(ledger, now=BASE)
    assert report["generated_at"] == format_timestamp(BASE)
    assert report["run_id"] is None
    assert report["totals"]["spend_usd"] == 0.0
    assert report["totals"]["usage_spend_usd"] == 0.0
    assert report["totals"]["lease_spend_usd"] == 0.0
    assert report["totals"]["requests"] == 0
    assert report["totals"]["prompt_tokens"] == 0
    assert report["totals"]["completion_tokens"] == 0
    assert report["totals"]["total_tokens"] == 0
    assert report["leases"]["count"] == 0
    assert report["leases"]["active"] == 0
    assert report["leases"]["released"] == 0
    assert report["leases"]["estimated_accrued_usd"] == 0.0
    assert report["leases"]["items"] == []
    assert report["by_provider"] == {}
    assert report["by_model"] == {}
    assert report["by_run_id"] == {}
    assert report["by_node_name"] == {}
    assert json.loads(json.dumps(report)) == report


def test_cost_report_aggregates_usage_tokens_spend_cached_and_breakdowns(ledger):
    _seed_usage(ledger)
    report = cost_report(ledger, now=BASE)

    totals = report["totals"]
    assert totals["requests"] == 3
    assert totals["prompt_tokens"] == 500
    assert totals["completion_tokens"] == 200
    assert totals["total_tokens"] == 700
    assert totals["spend_usd"] == pytest.approx(1.8)
    assert totals["usage_spend_usd"] == pytest.approx(1.8)
    assert totals["lease_spend_usd"] == 0.0
    assert totals["cached_requests"] == 1
    assert totals["uncached_requests"] == 2
    assert totals["cached_spend_usd"] == pytest.approx(0.1)
    assert totals["uncached_spend_usd"] == pytest.approx(1.7)

    assert report["cached"]["requests"] == 1
    assert report["cached"]["prompt_tokens"] == 100
    assert report["cached"]["completion_tokens"] == 50
    assert report["cached"]["total_tokens"] == 150
    assert report["cached"]["spend_usd"] == pytest.approx(0.1)
    assert report["uncached"]["requests"] == 2
    assert report["uncached"]["prompt_tokens"] == 400
    assert report["uncached"]["completion_tokens"] == 150
    assert report["uncached"]["total_tokens"] == 550
    assert report["uncached"]["spend_usd"] == pytest.approx(1.7)

    assert report["by_provider"]["openai"] == {
        "spend_usd": 0.6,
        "requests": 2,
        "prompt_tokens": 200,
        "completion_tokens": 100,
        "total_tokens": 300,
        "cached_requests": 1,
        "uncached_requests": 1,
    }
    assert report["by_provider"]["anthropic"]["spend_usd"] == pytest.approx(1.2)
    assert report["by_provider"]["anthropic"]["requests"] == 1
    assert report["by_model"]["gpt-4o"]["requests"] == 2
    assert report["by_model"]["gpt-4o"]["total_tokens"] == 300
    assert report["by_model"]["claude"]["spend_usd"] == pytest.approx(1.2)
    assert report["by_run_id"]["run-1"]["requests"] == 2
    assert report["by_run_id"]["run-1"]["spend_usd"] == pytest.approx(0.6)
    assert report["by_run_id"]["run-2"]["spend_usd"] == pytest.approx(1.2)
    assert report["by_node_name"]["train"]["requests"] == 2
    assert report["by_node_name"]["train"]["spend_usd"] == pytest.approx(0.6)
    assert report["by_node_name"]["eval"]["spend_usd"] == pytest.approx(1.2)

    serialized = json.dumps(report)
    assert "usage-secret-xyz-123" not in serialized
    assert json.loads(serialized) == report


def test_cost_report_filters_usage_and_leases_by_run_id(ledger):
    _seed_usage(ledger)
    clock = FakeClock(BASE)
    manager = RemoteLeaseManager(
        ledger,
        {"vast": lambda instance_id: None, "runpod": lambda instance_id: None},
        clock=clock,
    )
    active = manager.open_lease(
        "vast",
        "1",
        hourly_cost=2.0,
        ttl_seconds=3600,
        metadata={"run_id": "run-1", "node_name": "gpu-train"},
    )
    clock.advance(900)
    released = manager.open_lease(
        "runpod",
        "pod-2",
        hourly_cost=1.0,
        ttl_seconds=3600,
        metadata={"run_id": "run-1"},
    )
    clock.advance(900)
    manager.close_lease(released.lease_id)
    clock.advance(900)
    manager.open_lease(
        "vast",
        "3",
        hourly_cost=4.0,
        ttl_seconds=3600,
        metadata={"run_id": "run-2"},
    )
    # At BASE+3600: active run-1 lease accrued 3600s at $2/h = $2.0; released
    # runpod accrued 900s at $1/h = $0.25; run-2 lease accrued 900s at $4/h = $1.0.
    clock.advance(900)
    now = clock.value

    report = cost_report(ledger, now=now)
    assert report["totals"]["usage_spend_usd"] == pytest.approx(1.8)
    assert report["totals"]["lease_spend_usd"] == pytest.approx(2.0 + 0.25 + 1.0)
    assert report["totals"]["spend_usd"] == pytest.approx(1.8 + 3.25)
    leases = report["leases"]
    assert leases["count"] == 3
    assert leases["active"] == 2
    assert leases["released"] == 1
    assert leases["estimated_accrued_usd"] == pytest.approx(3.25)
    assert leases["estimated_spend_usd"] == pytest.approx(3.25)
    assert len(leases["active_leases"]) == 2
    assert len(leases["released_leases"]) == 1
    assert leases["by_provider"]["vast"]["count"] == 2
    assert leases["by_provider"]["vast"]["active"] == 2
    assert leases["by_provider"]["vast"]["estimated_accrued_usd"] == pytest.approx(3.0)
    assert leases["by_provider"]["runpod"]["count"] == 1
    assert leases["by_provider"]["runpod"]["released"] == 1
    assert leases["by_provider"]["runpod"]["estimated_accrued_usd"] == pytest.approx(0.25)

    items = {item["lease_id"]: item for item in leases["items"]}
    active_item = items[active.lease_id]
    assert active_item["active"] is True
    assert active_item["status"] == "active"
    assert active_item["run_id"] == "run-1"
    assert active_item["node_name"] == "gpu-train"
    assert active_item["estimated_spend_usd"] == pytest.approx(2.0)
    assert active_item["expires_at"] == format_timestamp(BASE + 3600)
    assert active_item["metadata"]["opened_at"] == format_timestamp(BASE)

    released_item = items[released.lease_id]
    assert released_item["active"] is False
    assert released_item["status"] == "released"
    assert released_item["estimated_spend_usd"] == pytest.approx(0.25)
    assert released_item["closed_at"] == format_timestamp(BASE + 1800)
    assert released_item["reason"] == "finished"

    filtered = cost_report(ledger, run_id="run-1", now=now)
    assert filtered["run_id"] == "run-1"
    assert filtered["totals"]["requests"] == 2
    assert filtered["totals"]["usage_spend_usd"] == pytest.approx(0.6)
    assert filtered["totals"]["lease_spend_usd"] == pytest.approx(2.25)
    assert filtered["totals"]["spend_usd"] == pytest.approx(2.85)
    assert set(filtered["by_provider"]) == {"openai"}
    assert set(filtered["by_run_id"]) == {"run-1"}
    assert filtered["leases"]["count"] == 2
    assert filtered["leases"]["active"] == 1
    assert filtered["leases"]["released"] == 1
    assert filtered["leases"]["estimated_accrued_usd"] == pytest.approx(2.25)
    assert {item["lease_id"] for item in filtered["leases"]["items"]} == {
        active.lease_id,
        released.lease_id,
    }

    filtered_run2 = cost_report(ledger, run_id="run-2", now=now)
    assert filtered_run2["totals"]["requests"] == 1
    assert filtered_run2["totals"]["usage_spend_usd"] == pytest.approx(1.2)
    assert filtered_run2["totals"]["lease_spend_usd"] == pytest.approx(1.0)
    assert filtered_run2["leases"]["count"] == 1

    missing = cost_report(ledger, run_id="no-such-run", now=now)
    assert missing["totals"]["requests"] == 0
    assert missing["leases"]["count"] == 0


def test_cost_report_is_idempotent_and_does_not_mutate_ledger(ledger):
    _seed_usage(ledger)
    clock = FakeClock(BASE)
    manager = RemoteLeaseManager(ledger, {"vast": lambda instance_id: None}, clock=clock)
    manager.open_lease(
        "vast",
        "1",
        hourly_cost=2.0,
        ttl_seconds=60,
        metadata={"run_id": "run-1", "api_key": "lease-secret-xyz-456"},
    )
    clock.advance(30)

    usage_before = ledger.list_usage()
    leases_before = ledger.list_leases()

    first = cost_report(ledger, now=clock.value)
    second = cost_report(ledger, now=clock.value)
    assert first == second
    assert ledger.list_usage() == usage_before
    assert ledger.list_leases() == leases_before

    serialized = json.dumps(first)
    assert "lease-secret-xyz-456" not in serialized
    assert REDACTED in serialized
    assert first["leases"]["items"][0]["metadata"]["api_key"] == REDACTED


def test_cost_report_accepts_datetime_and_iso_now(ledger):
    dt = datetime.fromtimestamp(BASE, UTC)
    from_dt = cost_report(ledger, now=dt)
    from_iso = cost_report(ledger, now=format_timestamp(BASE))
    from_float = cost_report(ledger, now=BASE)
    assert from_dt == from_iso == from_float
    assert from_dt["generated_at"] == format_timestamp(BASE)


def test_cost_report_combines_usage_and_active_lease_estimate(ledger):
    _seed_usage(ledger)
    clock = FakeClock(BASE)
    manager = RemoteLeaseManager(ledger, {"vast": lambda instance_id: None}, clock=clock)
    manager.open_lease(
        "vast",
        "9",
        hourly_cost=1.0,
        ttl_seconds=3600,
        metadata={"run_id": "run-1", "node_name": "gpu"},
    )
    clock.advance(3600)
    report = cost_report(ledger, run_id="run-1", now=clock.value)
    assert report["totals"]["usage_spend_usd"] == pytest.approx(0.6)
    assert report["totals"]["lease_spend_usd"] == pytest.approx(1.0)
    assert report["totals"]["spend_usd"] == pytest.approx(1.6)
    assert report["leases"]["active"] == 1
    assert report["leases"]["estimated_accrued_usd"] == pytest.approx(1.0)
    assert report["leases"]["items"][0]["node_name"] == "gpu"
    assert report["leases"]["items"][0]["active"] is True
