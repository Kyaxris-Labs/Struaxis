"""Tests for the provider-agnostic remote lease lifecycle manager."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from struaxis.adapters.lifecycle import (
    LeasePolicy,
    LeaseRecord,
    RemoteLeaseError,
    RemoteLeaseManager,
    format_timestamp,
    parse_timestamp,
)
from struaxis.ledger import Ledger

BASE = 1_700_000_000.0


class FakeClock:
    def __init__(self, start: float = BASE) -> None:
        self.value = float(start)
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds


@pytest.fixture
def ledger(tmp_path: Path):
    led = Ledger(tmp_path / "ledger.sqlite3")
    try:
        yield led
    finally:
        led.close()


def _manager(ledger: Ledger, clock: FakeClock, callbacks: dict[str, Any] | None = None, **kwargs: Any):
    return RemoteLeaseManager(
        ledger,
        callbacks if callbacks is not None else {"vast": lambda instance_id: None},
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )


def test_lease_policy_defaults_frozen_and_validation():
    policy = LeasePolicy()
    assert policy.ttl_seconds is None
    assert policy.heartbeat_interval_seconds is None
    assert policy.auto_stop is True
    assert policy.max_spend_usd is None

    with pytest.raises(FrozenInstanceError):
        policy.ttl_seconds = 10  # type: ignore[misc]

    configured = LeasePolicy(
        ttl_seconds=60,
        heartbeat_interval_seconds=10,
        auto_stop=False,
        max_spend_usd=0,
    )
    assert configured.ttl_seconds == 60.0
    assert configured.heartbeat_interval_seconds == 10.0
    assert configured.auto_stop is False
    assert configured.max_spend_usd == 0.0

    for name in ("ttl_seconds", "heartbeat_interval_seconds"):
        for bad in (0, -1, float("nan"), float("inf"), True, "60"):
            with pytest.raises(ValueError, match=name):
                LeasePolicy(**{name: bad})  # type: ignore[arg-type]
    for bad in (-0.01, float("nan"), float("inf"), True, "5"):
        with pytest.raises(ValueError, match="max_spend_usd"):
            LeasePolicy(max_spend_usd=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auto_stop"):
        LeasePolicy(auto_stop=1)  # type: ignore[arg-type]


def test_timestamp_helpers_round_trip_and_reject_invalid():
    epoch = 1_700_000_000.25
    text = format_timestamp(epoch)
    assert text.endswith("Z")
    assert parse_timestamp(text) == pytest.approx(epoch)
    assert parse_timestamp(text.replace("Z", "+00:00")) == pytest.approx(epoch)
    assert parse_timestamp(epoch) == epoch
    with pytest.raises(ValueError):
        parse_timestamp("not-a-timestamp")
    with pytest.raises(ValueError):
        parse_timestamp(True)
    with pytest.raises(ValueError):
        parse_timestamp(float("nan"))


def test_open_lease_stores_ttl_timestamps_and_hourly_cost_in_ledger_metadata(ledger):
    clock = FakeClock()
    manager = _manager(
        ledger,
        clock,
        policy=LeasePolicy(
            ttl_seconds=3600,
            heartbeat_interval_seconds=60,
            max_spend_usd=5.0,
        ),
    )

    record = manager.open_lease("vast", 42, hourly_cost=1.5, metadata={"run_id": "run-x"})

    assert isinstance(record, LeaseRecord)
    assert record.lease_id == "vast:42"
    assert record.provider == "vast"
    assert record.instance_id == "42"
    assert record.status == "active"
    assert record.hourly_cost == 1.5
    assert record.heartbeat_at == format_timestamp(BASE)
    assert record.expires_at == format_timestamp(BASE + 3600)
    assert record.metadata["opened_at"] == format_timestamp(BASE)
    assert record.metadata["ttl_seconds"] == 3600.0
    assert record.metadata["heartbeat_interval_seconds"] == 60.0
    assert record.metadata["auto_stop"] is True
    assert record.metadata["max_spend_usd"] == 5.0
    assert record.metadata["hourly_cost"] == 1.5
    assert record.metadata["run_id"] == "run-x"

    row = ledger.get_lease("vast:42")
    assert row is not None
    assert row["provider"] == "vast"
    assert row["instance_id"] == "42"
    assert row["status"] == "active"
    assert row["hourly_cost"] == 1.5
    assert row["released_at"] is None
    assert row["metadata"]["expires_at"] == format_timestamp(BASE + 3600)
    assert row["metadata"]["heartbeat_at"] == format_timestamp(BASE)
    assert row["metadata"]["hourly_cost"] == 1.5
    assert json.loads(json.dumps(record.to_dict()))


def test_open_lease_without_ttl_sets_no_expiry_and_allows_custom_lease_id(ledger):
    clock = FakeClock()
    manager = _manager(ledger, clock)
    record = manager.open_lease("vast", "i-1", lease_id="custom-lease")
    assert record.lease_id == "custom-lease"
    assert record.expires_at is None
    assert record.metadata["expires_at"] is None
    assert record.hourly_cost is None
    assert ledger.get_lease("custom-lease") is not None


def test_open_lease_validates_stop_callback_and_inputs(ledger):
    clock = FakeClock()
    manager = _manager(ledger, clock, callbacks={})
    with pytest.raises(RemoteLeaseError, match="stop callback"):
        manager.open_lease("vast", "1")
    assert ledger.list_leases() == []

    no_auto = manager.open_lease("vast", "1", auto_stop=False)
    assert no_auto.metadata["auto_stop"] is False

    policy_off = _manager(ledger, clock, callbacks={}, policy=LeasePolicy(auto_stop=False))
    allowed = policy_off.open_lease("unknown", "x-1", hourly_cost=0)
    assert allowed.provider == "unknown"
    assert allowed.hourly_cost == 0.0

    with pytest.raises(RemoteLeaseError, match="provider"):
        manager.open_lease("", "1", auto_stop=False)
    with pytest.raises(RemoteLeaseError, match="instance_id"):
        manager.open_lease("vast", None, auto_stop=False)
    with pytest.raises(RemoteLeaseError, match="hourly_cost"):
        manager.open_lease("vast", "1", hourly_cost=-1, auto_stop=False)
    with pytest.raises(RemoteLeaseError, match="hourly_cost"):
        manager.open_lease("vast", "1", hourly_cost=True, auto_stop=False)  # type: ignore[arg-type]
    with pytest.raises(RemoteLeaseError, match="ttl_seconds"):
        manager.open_lease("vast", "1", ttl_seconds=0, auto_stop=False)
    with pytest.raises(RemoteLeaseError, match="metadata"):
        manager.open_lease("vast", "1", metadata=["bad"], auto_stop=False)  # type: ignore[arg-type]
    with pytest.raises(RemoteLeaseError, match="lease_id"):
        manager.open_lease("vast", "1", lease_id="  ", auto_stop=False)
    with pytest.raises(RemoteLeaseError, match="not callable"):
        RemoteLeaseManager(ledger, {"vast": "not-callable"})  # type: ignore[dict-item]
    with pytest.raises(RemoteLeaseError, match="ledger"):
        RemoteLeaseManager(None, {})
    with pytest.raises(RemoteLeaseError, match="lease methods"):
        RemoteLeaseManager(object(), {})


def test_heartbeat_extends_expiry_and_rejects_released_or_unknown_leases(ledger):
    clock = FakeClock()
    manager = _manager(ledger, clock)
    record = manager.open_lease("vast", "1", hourly_cost=1.0, ttl_seconds=600, metadata={"tag": "x"})

    clock.advance(100)
    extended = manager.heartbeat(record.lease_id, extend_seconds=120)
    assert extended.heartbeat_at == format_timestamp(BASE + 100)
    assert extended.expires_at == format_timestamp(BASE + 720)
    assert extended.metadata["tag"] == "x"

    clock.advance(50)
    renewed = manager.heartbeat(record.lease_id)
    assert renewed.heartbeat_at == format_timestamp(BASE + 150)
    assert renewed.expires_at == format_timestamp(BASE + 750)
    assert ledger.get_lease(record.lease_id)["metadata"]["expires_at"] == format_timestamp(
        BASE + 750
    )

    with pytest.raises(RemoteLeaseError, match="extend_seconds"):
        manager.heartbeat(record.lease_id, extend_seconds=0)
    with pytest.raises(RemoteLeaseError, match="not found"):
        manager.heartbeat("does-not-exist")

    assert manager.close_lease(record.lease_id) is True
    with pytest.raises(RemoteLeaseError, match="not active"):
        manager.heartbeat(record.lease_id)


def test_managed_lease_normal_exit_closes_once_and_estimates_spend(ledger):
    clock = FakeClock()
    stopped: list[str] = []
    manager = _manager(ledger, clock, callbacks={"vast": stopped.append})

    with manager.managed_lease("vast", 7, hourly_cost=2.0, ttl_seconds=60) as lease:
        assert lease.active is True
        assert stopped == []
        clock.advance(1800)

    assert stopped == ["7"]
    row = ledger.get_lease("vast:7")
    assert row is not None
    assert row["status"] == "released"
    assert row["released_at"] is not None
    assert row["metadata"]["reason"] == "finished"
    assert row["metadata"]["close_reason"] == "finished"
    assert row["metadata"]["closed_at"] == format_timestamp(BASE + 1800)
    assert row["metadata"]["stopped"] is True
    assert row["metadata"]["stop_attempted"] is True
    assert manager.close_lease("vast:7") is False
    assert stopped == ["7"]
    assert manager.estimate_spend(lease) == pytest.approx(1.0)
    assert manager.estimate_spend("vast:7") == pytest.approx(1.0)
    assert manager.estimate_spend(row) == pytest.approx(1.0)


def test_managed_lease_exception_and_cancellation_close_and_reraises(ledger):
    clock = FakeClock()
    stopped: list[str] = []
    manager = _manager(ledger, clock, callbacks={"vast": stopped.append})

    with pytest.raises(ValueError, match="boom"), manager.managed_lease("vast", "err-1", ttl_seconds=60):
        clock.advance(30)
        raise ValueError("boom")

    assert stopped == ["err-1"]
    row = ledger.get_lease("vast:err-1")
    assert row["status"] == "released"
    assert row["released_at"] is not None
    assert row["metadata"]["reason"] == "error"
    assert row["metadata"]["stopped"] is True

    with pytest.raises(KeyboardInterrupt), manager.managed_lease("vast", "cancel-1", ttl_seconds=60):
        raise KeyboardInterrupt()

    assert stopped == ["err-1", "cancel-1"]
    row = ledger.get_lease("vast:cancel-1")
    assert row["status"] == "released"
    assert row["metadata"]["reason"] == "cancelled"
    assert row["metadata"]["stopped"] is True


def test_close_lease_unknown_and_missing_callback_are_tolerated(ledger):
    clock = FakeClock()
    manager = _manager(ledger, clock, callbacks={})
    assert manager.close_lease("missing") is False
    assert manager.close_lease("missing", reason="finished") is False

    manager.open_lease("vast", "9", auto_stop=False, hourly_cost=1.0)
    assert manager.close_lease("vast:9", reason="manual") is True
    row = ledger.get_lease("vast:9")
    assert row["status"] == "released"
    assert row["released_at"] is not None
    assert row["metadata"]["stopped"] is False
    assert row["metadata"]["stop_attempted"] is False
    assert row["metadata"]["stop_skipped"] == "missing_stop_callback"
    assert row["metadata"]["reason"] == "manual"
    assert manager.close_lease("vast:9") is False


def test_close_lease_stop_failure_releases_records_metadata_and_raises_redacted(ledger):
    clock = FakeClock()
    calls: list[str] = []

    def failing_stop(instance_id: str) -> None:
        calls.append(instance_id)
        raise RuntimeError("stop failed with token=super-secret-value-123")

    manager = _manager(ledger, clock, callbacks={"vast": failing_stop})
    lease = manager.open_lease("vast", "5", hourly_cost=1.0, ttl_seconds=60)

    with pytest.raises(RemoteLeaseError) as excinfo:
        manager.close_lease(lease.lease_id)

    message = str(excinfo.value)
    assert "super-secret-value-123" not in message
    assert "[REDACTED]" in message
    assert "vast:5" in message
    assert calls == ["5"]
    row = ledger.get_lease("vast:5")
    assert row["status"] == "released"
    assert row["released_at"] is not None
    assert row["metadata"]["stopped"] is False
    assert row["metadata"]["stop_attempted"] is True
    assert "super-secret-value-123" not in row["metadata"]["stop_error"]
    assert "[REDACTED]" in row["metadata"]["stop_error"]
    assert row["metadata"]["reason"] == "finished"
    # Already released: callback is never invoked a second time.
    assert manager.close_lease("vast:5") is False
    assert calls == ["5"]


def test_managed_lease_stop_failure_on_normal_exit_propagates(ledger):
    clock = FakeClock()

    def failing_stop(instance_id: str) -> None:
        raise RuntimeError("cannot stop")

    manager = _manager(ledger, clock, callbacks={"vast": failing_stop})
    with (
        pytest.raises(RemoteLeaseError, match="cannot stop"),
        manager.managed_lease("vast", "6", ttl_seconds=60),
    ):
        pass
    row = ledger.get_lease("vast:6")
    assert row["status"] == "released"
    assert row["metadata"]["stopped"] is False
    assert row["metadata"]["stop_error"] == "cannot stop"


def test_managed_lease_body_error_wins_over_stop_failure_but_lease_released(ledger):
    clock = FakeClock()
    calls: list[str] = []

    def failing_stop(instance_id: str) -> None:
        calls.append(instance_id)
        raise RuntimeError("stop also failed")

    manager = _manager(ledger, clock, callbacks={"vast": failing_stop})
    with (
        pytest.raises(ValueError, match="body failed"),
        manager.managed_lease("vast", "8", ttl_seconds=60),
    ):
        raise ValueError("body failed")
    assert calls == ["8"]
    row = ledger.get_lease("vast:8")
    assert row["status"] == "released"
    assert row["metadata"]["reason"] == "error"
    assert row["metadata"]["stop_error"] == "stop also failed"


def test_enforce_expired_reaps_only_expired_and_reports_fields(ledger):
    clock = FakeClock()
    stopped: list[str] = []
    manager = _manager(ledger, clock, callbacks={"vast": stopped.append})

    first = manager.open_lease("vast", "1", hourly_cost=2.0, ttl_seconds=60)
    second = manager.open_lease("vast", "2", hourly_cost=1.0, ttl_seconds=600)
    released = manager.open_lease("vast", "3", ttl_seconds=60)
    manager.close_lease(released.lease_id)

    clock.advance(61)
    reports = manager.reap_orphans()

    assert [report["lease_id"] for report in reports] == ["vast:1"]
    report = reports[0]
    assert report["lease_id"] == first.lease_id
    assert report["provider"] == "vast"
    assert report["instance_id"] == "1"
    assert report["expired"] is True
    assert report["closed"] is True
    assert report["released"] is True
    assert report["stopped"] is True
    assert report["stop_attempted"] is True
    assert report["reason"] == "expired"
    assert report["status"] == "released"
    assert report["error"] is None
    assert report["expires_at"] == format_timestamp(BASE + 60)
    assert report["now"] == format_timestamp(BASE + 61)
    assert report["hourly_cost"] == 2.0
    assert report["estimated_spend_usd"] == pytest.approx(2.0 * 61 / 3600, rel=1e-6)

    # The manually closed lease also invoked its stop callback once ("3").
    assert stopped == ["3", "1"]
    first_row = ledger.get_lease(first.lease_id)
    assert first_row["status"] == "released"
    assert first_row["released_at"] is not None
    assert first_row["metadata"]["reason"] == "expired"
    assert first_row["metadata"]["stopped"] is True
    assert ledger.get_lease(second.lease_id)["status"] == "active"

    # Later, explicit now (ISO string) reaps the second lease without waiting.
    later_reports = manager.enforce_expired(now=format_timestamp(BASE + 601))
    assert [r["lease_id"] for r in later_reports] == ["vast:2"]
    assert later_reports[0]["now"] == format_timestamp(BASE + 601)
    assert later_reports[0]["stopped"] is True
    assert stopped == ["3", "1", "2"]
    assert ledger.get_lease(second.lease_id)["status"] == "released"


def test_enforce_expired_tolerates_missing_callback_and_callback_failure(ledger):
    clock = FakeClock()
    calls: list[str] = []

    def failing_stop(instance_id: str) -> None:
        calls.append(instance_id)
        raise RuntimeError("stop failed token=secret-xyz-999")

    manager = _manager(ledger, clock, callbacks={"vast": failing_stop})
    manager.open_lease("vast", "bad", hourly_cost=1.0, ttl_seconds=10)
    manager.open_lease("other", "no-cb", hourly_cost=1.0, ttl_seconds=10, auto_stop=False)
    manager.open_lease("vast", "good", hourly_cost=1.0, ttl_seconds=10)

    # Make the final lease succeed by swapping callbacks after opening.
    manager.stop_callbacks["vast"] = lambda instance_id: (
        calls.append(instance_id) if instance_id == "good" else failing_stop(instance_id)
    )

    clock.advance(11)
    reports = manager.enforce_expired(now=clock.value)
    by_id = {report["lease_id"]: report for report in reports}
    assert set(by_id) == {"vast:bad", "other:no-cb", "vast:good"}

    assert by_id["vast:bad"]["stopped"] is False
    assert by_id["vast:bad"]["released"] is True
    assert by_id["vast:bad"]["closed"] is True
    assert "secret-xyz-999" not in by_id["vast:bad"]["error"]
    assert "[REDACTED]" in by_id["vast:bad"]["error"]
    assert "secret-xyz-999" not in ledger.get_lease("vast:bad")["metadata"]["stop_error"]

    assert by_id["other:no-cb"]["stopped"] is False
    assert by_id["other:no-cb"]["stop_attempted"] is False
    assert by_id["other:no-cb"]["released"] is True
    assert by_id["other:no-cb"]["error"] == "missing_stop_callback"
    assert ledger.get_lease("other:no-cb")["status"] == "released"

    assert by_id["vast:good"]["stopped"] is True
    assert by_id["vast:good"]["error"] is None
    assert set(calls) == {"bad", "good"}
    assert all(row["status"] == "released" for row in ledger.list_leases())
    assert manager.enforce_expired(now=clock.value) == []


def test_enforce_expired_reaps_ledger_leases_created_without_manager(ledger):
    clock = FakeClock(BASE)
    stopped: list[str] = []
    ledger.upsert_lease(
        "vast:99",
        provider="vast",
        instance_id="99",
        status="active",
        hourly_cost=1.0,
        metadata={
            "opened_at": format_timestamp(BASE - 3600),
            "expires_at": format_timestamp(BASE - 1),
        },
    )
    manager = _manager(ledger, clock, callbacks={"vast": stopped.append})

    reports = manager.enforce_expired(now=BASE)
    assert len(reports) == 1
    report = reports[0]
    assert report["lease_id"] == "vast:99"
    assert report["stopped"] is True
    assert report["estimated_spend_usd"] == pytest.approx(1.0)
    row = ledger.get_lease("vast:99")
    assert row["status"] == "released"
    assert row["metadata"]["reason"] == "expired"
    assert stopped == ["99"]


def test_estimate_spend_active_released_and_missing_cost(ledger):
    clock = FakeClock()
    manager = _manager(ledger, clock)

    lease = manager.open_lease("vast", "1", hourly_cost=2.0, ttl_seconds=3600)
    assert manager.estimate_spend(lease) == 0.0
    clock.advance(900)
    assert manager.estimate_spend(lease) == pytest.approx(0.5)
    assert manager.estimate_spend(lease, now=BASE + 1800) == pytest.approx(1.0)
    clock.advance(900)
    assert manager.estimate_spend(lease.lease_id) == pytest.approx(1.0)
    manager.close_lease(lease.lease_id)
    released = manager.estimate_spend(lease.lease_id)
    clock.advance(10_000)
    assert manager.estimate_spend(lease.lease_id) == pytest.approx(released)
    assert released == pytest.approx(1.0)

    no_cost = manager.open_lease("vast", "2")
    clock.advance(100)
    assert manager.estimate_spend(no_cost) == 0.0
    with pytest.raises(RemoteLeaseError, match="not found"):
        manager.estimate_spend("unknown")
    with pytest.raises(RemoteLeaseError, match="LeaseRecord"):
        manager.estimate_spend(123)  # type: ignore[arg-type]


def test_events_are_recorded_when_metadata_has_existing_run_id(ledger):
    ledger.create_run("run-1", "pipeline")
    clock = FakeClock()
    stopped: list[str] = []
    manager = _manager(ledger, clock, callbacks={"vast": stopped.append})

    with manager.managed_lease(
        "vast", "12", hourly_cost=1.0, ttl_seconds=60, metadata={"run_id": "run-1", "node_name": "gpu"}
    ):
        clock.advance(10)
        manager.heartbeat("vast:12", extend_seconds=60)

    events = ledger.list_events("run-1", limit=None)
    event_types = [event["event_type"] for event in events]
    assert "lease_opened" in event_types
    assert "lease_heartbeat" in event_types
    assert "lease_closed" in event_types
    assert all(event["node_name"] == "gpu" for event in events)
    assert any(event["data"].get("lease_id") == "vast:12" for event in events)

    # A missing run row never breaks lease management.
    with manager.managed_lease("vast", "13", metadata={"run_id": "missing-run"}):
        pass
    assert ledger.get_lease("vast:13")["status"] == "released"


def test_injected_now_callable_and_sleep_are_used(ledger):
    clock = FakeClock()
    manager = RemoteLeaseManager(
        ledger,
        {"vast": lambda instance_id: None},
        now=clock,
        sleep=clock.sleep,
    )
    record = manager.open_lease("vast", "1", ttl_seconds=30)
    assert record.expires_at == format_timestamp(BASE + 30)
    manager.sleep(5)
    assert clock.value == BASE + 5
    assert clock.sleeps == [5]
