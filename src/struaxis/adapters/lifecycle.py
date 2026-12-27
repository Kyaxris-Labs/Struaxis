"""Provider-agnostic remote GPU lease lifecycle management.

The manager layers TTL tracking, heartbeats, idempotent stop/release and
cost estimation on top of the SQLite ledger's existing lease methods. It is
deliberately provider-agnostic: callers register one stop callback per
provider (for example a Vast/Runpod guard's ``safe_stop`` or a client's
``stop_instance``/``stop_pod`` wrapper).

Lease metadata stored in the ledger includes ``opened_at``, ``heartbeat_at``,
``expires_at``, ``ttl_seconds``, ``hourly_cost`` and close details such as
``closed_at``, ``reason`` and any ``stop_error``. Timestamps use the same
UTC ISO-8601 ``Z`` format as ``struaxis.ledger.schema.utc_now`` so they work
with fake clocks in tests as well as real ledger row timestamps.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from struaxis.core.errors import CancelledError as StruaxisCancelledError
from struaxis.core.errors import StruaxisError
from struaxis.redaction import redact_text

logger = logging.getLogger(__name__)

__all__ = [
    "LeasePolicy",
    "LeaseRecord",
    "RemoteLeaseError",
    "RemoteLeaseManager",
]

_INACTIVE_STATUSES = frozenset(
    {
        "released",
        "stopped",
        "destroyed",
        "error",
        "terminated",
        "cancelled",
        "expired",
        "closed",
    }
)


class RemoteLeaseError(StruaxisError):
    """A remote lease operation failed or was rejected."""

    def __init__(self, message: str, *, lease_id: str | None = None) -> None:
        self.lease_id = lease_id
        super().__init__(redact_text(str(message)))


def format_timestamp(epoch: float) -> str:
    """Format UTC epoch seconds like the ledger's ``utc_now`` helper."""

    return datetime.fromtimestamp(float(epoch), UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_timestamp(value: Any) -> float:
    """Convert an ISO-8601 string, ``datetime`` or epoch number to UTC seconds."""

    if isinstance(value, datetime):
        parsed = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return parsed.timestamp()
    if isinstance(value, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(value, (int, float)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("timestamp must be finite")
        return result
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp must not be empty")
        candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError as exc:
            raise ValueError(f"invalid timestamp {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    raise ValueError(f"unsupported timestamp value: {value!r}")


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _validate_positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _validate_non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


@dataclass(frozen=True)
class LeasePolicy:
    """Default TTL, heartbeat and auto-stop policy for managed leases."""

    ttl_seconds: float | None = None
    heartbeat_interval_seconds: float | None = None
    auto_stop: bool = True
    max_spend_usd: float | None = None

    def __post_init__(self) -> None:
        if self.ttl_seconds is not None:
            object.__setattr__(
                self, "ttl_seconds", _validate_positive_number(self.ttl_seconds, "ttl_seconds")
            )
        if self.heartbeat_interval_seconds is not None:
            object.__setattr__(
                self,
                "heartbeat_interval_seconds",
                _validate_positive_number(
                    self.heartbeat_interval_seconds, "heartbeat_interval_seconds"
                ),
            )
        if not isinstance(self.auto_stop, bool):
            raise ValueError("auto_stop must be a boolean")
        if self.max_spend_usd is not None:
            object.__setattr__(
                self,
                "max_spend_usd",
                _validate_non_negative_number(self.max_spend_usd, "max_spend_usd"),
            )


@dataclass
class LeaseRecord:
    """Normalized view of a ledger lease row plus manager timing metadata."""

    lease_id: str
    provider: str
    instance_id: str | None
    status: str
    hourly_cost: float | None = None
    created_at: str | None = None
    updated_at: str | None = None
    released_at: str | None = None
    heartbeat_at: str | None = None
    expires_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_ledger(cls, row: Mapping[str, Any]) -> LeaseRecord:
        raw_meta = row.get("metadata")
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        hourly = _optional_float(row.get("hourly_cost"))
        if hourly is None:
            hourly = _optional_float(metadata.get("hourly_cost"))
        return cls(
            lease_id=str(row.get("lease_id")),
            provider=str(row.get("provider")),
            instance_id=_optional_str(row.get("instance_id")),
            status=str(row.get("status") or "unknown"),
            hourly_cost=hourly,
            created_at=_optional_str(row.get("created_at")),
            updated_at=_optional_str(row.get("updated_at")),
            released_at=_optional_str(row.get("released_at")),
            heartbeat_at=_optional_str(metadata.get("heartbeat_at")),
            expires_at=_optional_str(metadata.get("expires_at")),
            metadata=metadata,
        )

    @property
    def active(self) -> bool:
        return lease_is_active(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "provider": self.provider,
            "instance_id": self.instance_id,
            "status": self.status,
            "hourly_cost": self.hourly_cost,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "released_at": self.released_at,
            "heartbeat_at": self.heartbeat_at,
            "expires_at": self.expires_at,
            "metadata": dict(self.metadata),
        }


def lease_is_active(lease: LeaseRecord) -> bool:
    """Return True when a lease has not been released or moved to an end state."""

    if lease.released_at not in (None, ""):
        return False
    return lease.status.strip().lower() not in _INACTIVE_STATUSES


def lease_spend_usd(lease: LeaseRecord, *, now_epoch: float) -> float:
    """Estimate accrued spend for a lease using its metadata timestamps."""

    cost = lease.hourly_cost
    if cost is None:
        cost = _optional_float(lease.metadata.get("hourly_cost"))
    if cost is None or not math.isfinite(cost) or cost <= 0:
        return 0.0

    start_raw: Any = (
        lease.metadata.get("opened_at")
        or lease.metadata.get("started_at")
        or lease.metadata.get("created_at")
        or lease.created_at
    )
    if start_raw is None:
        return 0.0
    try:
        start_epoch = parse_timestamp(start_raw)
    except ValueError:
        return 0.0

    end_raw: Any = (
        lease.metadata.get("closed_at")
        or lease.metadata.get("released_at")
        or lease.metadata.get("ended_at")
    )
    if end_raw is None:
        end_raw = lease.released_at

    end_epoch = now_epoch
    if end_raw is not None:
        try:
            end_epoch = parse_timestamp(end_raw)
        except ValueError:
            end_epoch = now_epoch

    elapsed_hours = max(0.0, end_epoch - start_epoch) / 3600.0
    return round(cost * elapsed_hours, 10) + 0.0


def _is_cancellation(exc: BaseException) -> bool:
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        return True
    if isinstance(exc, StruaxisCancelledError):
        return True
    try:
        import asyncio

        if isinstance(exc, asyncio.CancelledError):
            return True
    except ImportError:  # pragma: no cover - asyncio is stdlib on supported Pythons
        pass
    return False


class RemoteLeaseManager:
    """Ledger-backed lease manager with TTL, heartbeat, auto-stop and reaping.

    ``ledger`` must expose ``upsert_lease``, ``get_lease``, ``list_leases`` and
    ``release_lease`` (the methods on :class:`struaxis.ledger.Ledger`).
    ``stop_callbacks`` maps a provider name to ``callable(instance_id: str)``.
    """

    def __init__(
        self,
        ledger: Any,
        stop_callbacks: Mapping[str, Callable[[str], Any]] | None = None,
        *,
        policy: LeasePolicy | None = None,
        now: Any = None,
        sleep: Callable[[float], None] | None = None,
        clock: Any = None,
    ) -> None:
        if ledger is None:
            raise RemoteLeaseError("ledger is required for remote lease management")
        missing = [
            name
            for name in ("upsert_lease", "get_lease", "list_leases", "release_lease")
            if not callable(getattr(ledger, name, None))
        ]
        if missing:
            raise RemoteLeaseError(
                "ledger is missing required lease methods: " + ", ".join(missing)
            )
        self.ledger = ledger
        self.stop_callbacks: dict[str, Callable[[str], Any]] = {}
        for provider, callback in dict(stop_callbacks or {}).items():
            if not callable(callback):
                raise RemoteLeaseError(f"stop callback for provider {provider!r} is not callable")
            self.stop_callbacks[str(provider)] = callback
        self.policy = policy if policy is not None else LeasePolicy()
        if not isinstance(self.policy, LeasePolicy):
            raise TypeError("policy must be a LeasePolicy")
        self._time_source: Any = clock if clock is not None else (now if now is not None else time.time)
        self.sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep

    # -- clock helpers -----------------------------------------------------

    def _now_epoch(self, now: Any = None) -> float:
        value = self._time_source if now is None else now
        if callable(value):
            value = value()
        try:
            return parse_timestamp(value)
        except ValueError as exc:
            raise RemoteLeaseError(f"invalid lease clock value: {value!r}") from exc

    def _load_record(self, lease_id: str) -> LeaseRecord | None:
        row = self.ledger.get_lease(lease_id)
        if row is None:
            return None
        if not isinstance(row, Mapping):
            raise RemoteLeaseError(f"ledger returned an invalid lease row for {lease_id!r}")
        return LeaseRecord.from_ledger(row)

    def _require_lease(self, lease_id: str) -> LeaseRecord:
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise RemoteLeaseError("lease_id must be a non-empty string")
        record = self._load_record(lease_id)
        if record is None:
            raise RemoteLeaseError(f"lease {lease_id!r} was not found", lease_id=lease_id)
        return record

    def has_stop_callback(self, provider: str) -> bool:
        """Return True when a callable stop callback is registered for ``provider``."""

        return callable(self.stop_callbacks.get(str(provider).strip()))

    # -- events ------------------------------------------------------------

    def _record_event(
        self,
        record: LeaseRecord,
        event_type: str,
        *,
        message: str,
        data: Mapping[str, Any],
    ) -> None:
        run_id = record.metadata.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return
        record_event = getattr(self.ledger, "record_event", None)
        if not callable(record_event):
            return
        raw_node = record.metadata.get("node_name")
        node_name = raw_node if isinstance(raw_node, str) and raw_node else None
        payload = {key: value for key, value in data.items() if value is not None}
        try:
            record_event(
                run_id,
                event_type,
                node_name=node_name,
                message=redact_text(message),
                data=payload,
            )
        except Exception:
            # Event recording is best-effort; the lease state itself is already
            # persisted in the ledger and must not be rolled back because a run
            # row is missing or an event insert failed.
            logger.debug(
                "lease event %s could not be recorded for lease %s",
                event_type,
                record.lease_id,
            )

    # -- lifecycle ---------------------------------------------------------

    def open_lease(
        self,
        provider: str,
        instance_id: Any,
        *,
        hourly_cost: float | None = None,
        ttl_seconds: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        lease_id: str | None = None,
        auto_stop: bool | None = None,
    ) -> LeaseRecord:
        """Create or reset a lease row and return its normalized record."""

        if not isinstance(provider, str) or not provider.strip():
            raise RemoteLeaseError("provider must be a non-empty string")
        provider_name = provider.strip()
        if instance_id is None or isinstance(instance_id, bool) or not str(instance_id).strip():
            raise RemoteLeaseError("instance_id must be a non-empty value")
        instance = str(instance_id).strip()

        cost: float | None = None
        if hourly_cost is not None:
            try:
                cost = _validate_non_negative_number(hourly_cost, "hourly_cost")
            except ValueError as exc:
                raise RemoteLeaseError(str(exc)) from exc

        effective_ttl = self.policy.ttl_seconds if ttl_seconds is None else ttl_seconds
        if effective_ttl is not None:
            try:
                effective_ttl = _validate_positive_number(effective_ttl, "ttl_seconds")
            except ValueError as exc:
                raise RemoteLeaseError(str(exc)) from exc

        effective_auto_stop = self.policy.auto_stop if auto_stop is None else auto_stop
        if not isinstance(effective_auto_stop, bool):
            raise RemoteLeaseError("auto_stop must be a boolean")
        if effective_auto_stop and not self.has_stop_callback(provider_name):
            raise RemoteLeaseError(
                f"no stop callback registered for provider {provider_name!r}; "
                "cannot open an auto-stop lease"
            )

        if lease_id is not None:
            if not isinstance(lease_id, str) or not lease_id.strip():
                raise RemoteLeaseError("lease_id must be a non-empty string when provided")
            lease_key = lease_id.strip()
        else:
            lease_key = f"{provider_name}:{instance}"

        if metadata is not None and not isinstance(metadata, Mapping):
            raise RemoteLeaseError("metadata must be a mapping")

        now_epoch = self._now_epoch()
        opened_at = format_timestamp(now_epoch)
        expires_at = (
            format_timestamp(now_epoch + float(effective_ttl))
            if effective_ttl is not None
            else None
        )

        stored_metadata: dict[str, Any] = dict(metadata) if metadata else {}
        stored_metadata.update(
            {
                "lease_id": lease_key,
                "opened_at": opened_at,
                "heartbeat_at": opened_at,
                "expires_at": expires_at,
                "ttl_seconds": float(effective_ttl) if effective_ttl is not None else None,
                "heartbeat_interval_seconds": self.policy.heartbeat_interval_seconds,
                "auto_stop": effective_auto_stop,
                "max_spend_usd": self.policy.max_spend_usd,
                "hourly_cost": cost,
            }
        )

        self.ledger.upsert_lease(
            lease_key,
            provider=provider_name,
            instance_id=instance,
            status="active",
            hourly_cost=cost,
            metadata=stored_metadata,
            released=False,
        )
        record = self._load_record(lease_key)
        if record is None:
            record = LeaseRecord(
                lease_id=lease_key,
                provider=provider_name,
                instance_id=instance,
                status="active",
                hourly_cost=cost,
                created_at=opened_at,
                updated_at=opened_at,
                heartbeat_at=opened_at,
                expires_at=expires_at,
                metadata=stored_metadata,
            )
        self._record_event(
            record,
            "lease_opened",
            message=f"lease {lease_key} opened for {provider_name} instance {instance}",
            data={
                "lease_id": lease_key,
                "provider": provider_name,
                "instance_id": instance,
                "hourly_cost": cost,
                "expires_at": expires_at,
            },
        )
        return record

    def heartbeat(self, lease_id: str, *, extend_seconds: float | None = None) -> LeaseRecord:
        """Refresh ``heartbeat_at`` and extend ``expires_at`` for an active lease."""

        record = self._require_lease(lease_id)
        if not lease_is_active(record):
            raise RemoteLeaseError(
                f"lease {lease_id!r} is not active (status={record.status!r})",
                lease_id=lease_id,
            )

        extension: float | None = None
        if extend_seconds is not None:
            try:
                extension = _validate_positive_number(extend_seconds, "extend_seconds")
            except ValueError as exc:
                raise RemoteLeaseError(str(exc)) from exc

        now_epoch = self._now_epoch()
        now_iso = format_timestamp(now_epoch)
        metadata = dict(record.metadata)
        metadata["heartbeat_at"] = now_iso

        if extension is not None:
            old_expiry: float | None = None
            if record.expires_at is not None:
                try:
                    old_expiry = parse_timestamp(record.expires_at)
                except ValueError:
                    old_expiry = None
            base = max(old_expiry, now_epoch) if old_expiry is not None else now_epoch
            metadata["expires_at"] = format_timestamp(base + extension)
        else:
            ttl: float | None = None
            raw_ttl = metadata.get("ttl_seconds")
            if raw_ttl is not None:
                try:
                    ttl = _validate_positive_number(raw_ttl, "ttl_seconds")
                except ValueError:
                    ttl = None
            if ttl is None and record.expires_at is None and self.policy.ttl_seconds is not None:
                ttl = self.policy.ttl_seconds
            if ttl is not None:
                metadata["expires_at"] = format_timestamp(now_epoch + ttl)

        self.ledger.upsert_lease(
            record.lease_id,
            provider=record.provider,
            instance_id=record.instance_id,
            status=record.status,
            hourly_cost=record.hourly_cost,
            metadata=metadata,
            released=False,
        )
        updated = self._load_record(record.lease_id)
        if updated is None:  # pragma: no cover - defensive against disappearing rows
            updated = LeaseRecord(
                lease_id=record.lease_id,
                provider=record.provider,
                instance_id=record.instance_id,
                status=record.status,
                hourly_cost=record.hourly_cost,
                created_at=record.created_at,
                updated_at=now_iso,
                released_at=record.released_at,
                heartbeat_at=now_iso,
                expires_at=_optional_str(metadata.get("expires_at")),
                metadata=metadata,
            )
        self._record_event(
            updated,
            "lease_heartbeat",
            message=f"lease {updated.lease_id} heartbeat",
            data={
                "lease_id": updated.lease_id,
                "provider": updated.provider,
                "instance_id": updated.instance_id,
                "expires_at": updated.expires_at,
            },
        )
        return updated

    def _perform_close(
        self, lease_id: str, *, reason: str, status: str
    ) -> tuple[dict[str, Any], BaseException | None]:
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise RemoteLeaseError("lease_id must be a non-empty string")
        row = self.ledger.get_lease(lease_id)
        detail: dict[str, Any] = {
            "lease_id": lease_id,
            "provider": None,
            "instance_id": None,
            "closed": False,
            "released": False,
            "stopped": False,
            "stop_attempted": False,
            "reason": reason,
            "status": None,
            "error": None,
        }
        if row is None:
            detail["error"] = "lease_not_found"
            return detail, None
        if not isinstance(row, Mapping):
            raise RemoteLeaseError(f"ledger returned an invalid lease row for {lease_id!r}")
        record = LeaseRecord.from_ledger(row)
        detail.update(
            provider=record.provider,
            instance_id=record.instance_id,
            status=record.status,
        )
        if not lease_is_active(record):
            return detail, None

        now_epoch = self._now_epoch()
        now_iso = format_timestamp(now_epoch)
        metadata = dict(record.metadata)
        callback = self.stop_callbacks.get(record.provider)
        stop_attempted = False
        stopped = False
        missing_callback = False
        error_message: str | None = None
        stop_exc: BaseException | None = None

        if callable(callback):
            stop_attempted = True
            try:
                if record.instance_id is None:
                    raise RemoteLeaseError(
                        f"lease {lease_id!r} has no instance_id to stop", lease_id=lease_id
                    )
                callback(record.instance_id)
                stopped = True
            except Exception as exc:
                stop_exc = exc
                error_message = redact_text(str(exc) or exc.__class__.__name__)
                logger.warning(
                    "remote.lease_stop_failed lease_id=%s provider=%s error=%s",
                    lease_id,
                    record.provider,
                    error_message,
                )
        else:
            missing_callback = True
            error_message = "missing_stop_callback"
            logger.warning(
                "remote.lease_stop_skipped lease_id=%s provider=%s reason=missing_stop_callback",
                lease_id,
                record.provider,
            )

        metadata["reason"] = reason
        metadata["close_reason"] = reason
        metadata["closed_at"] = now_iso
        metadata["stopped"] = stopped
        metadata["stop_attempted"] = stop_attempted
        if stop_exc is not None:
            metadata["stop_error"] = error_message
            metadata.pop("stop_skipped", None)
        elif missing_callback:
            metadata["stop_skipped"] = "missing_stop_callback"
            metadata.pop("stop_error", None)
        else:
            metadata.pop("stop_error", None)
            metadata.pop("stop_skipped", None)

        # Persist close metadata first, then mark the lease released. Always
        # releasing even when the callback fails prevents an infinite retry loop
        # and accurately records that the lease is no longer managed; the
        # stop failure is stored in metadata and surfaced to the caller.
        self.ledger.upsert_lease(
            lease_id,
            provider=record.provider,
            instance_id=record.instance_id,
            status=record.status,
            hourly_cost=record.hourly_cost,
            metadata=metadata,
            released=False,
        )
        self.ledger.release_lease(lease_id, status=status)

        final_record = self._load_record(lease_id)
        final_status = final_record.status if final_record is not None else status
        detail.update(
            closed=True,
            released=True,
            stopped=stopped,
            stop_attempted=stop_attempted,
            status=final_status,
            error=error_message,
        )
        if final_record is not None:
            event_type = "lease_expired" if reason == "expired" else "lease_closed"
            self._record_event(
                final_record,
                event_type,
                message=f"lease {lease_id} closed: {reason}",
                data={
                    "lease_id": lease_id,
                    "provider": record.provider,
                    "instance_id": record.instance_id,
                    "reason": reason,
                    "status": final_status,
                    "stopped": stopped,
                    "stop_attempted": stop_attempted,
                    "error": error_message,
                },
            )
        return detail, stop_exc

    def close_lease(
        self, lease_id: str, *, reason: str = "finished", status: str = "released"
    ) -> bool:
        """Release an active lease and invoke its provider stop callback once.

        Returns ``True`` when an active lease was closed by this call and
        ``False`` when the lease is unknown or already released (idempotent).
        If the stop callback raises, the lease is still released and close
        metadata is recorded, then ``RemoteLeaseError`` is raised so the
        failure is not silently swallowed. A missing callback is tolerated:
        the lease is released and ``stop_skipped`` is recorded in metadata.
        """

        detail, stop_exc = self._perform_close(lease_id, reason=reason, status=status)
        if stop_exc is not None:
            raise RemoteLeaseError(
                f"failed to stop {detail['provider']} instance {detail['instance_id']} "
                f"for lease {lease_id!r}: {detail['error']}",
                lease_id=lease_id,
            ) from stop_exc
        return bool(detail["closed"])

    @contextmanager
    def managed_lease(
        self,
        provider: str,
        instance_id: Any,
        *,
        hourly_cost: float | None = None,
        ttl_seconds: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        lease_id: str | None = None,
        auto_stop: bool | None = None,
    ) -> Iterator[LeaseRecord]:
        """Open a lease, yield it, and always close it on exit.

        Normal exit closes with ``reason="finished"``. An exception closes with
        ``reason="error"`` (or ``"cancelled"`` for ``BaseException``
        cancellation types) and re-raises the original exception. If the stop
        callback fails while unwinding a body exception, the lease is still
        released and the stop failure is recorded in ledger metadata/logs, but
        the original body exception wins (it is not masked). On a normal exit,
        a stop callback failure propagates as ``RemoteLeaseError``.
        """

        record = self.open_lease(
            provider,
            instance_id,
            hourly_cost=hourly_cost,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
            lease_id=lease_id,
            auto_stop=auto_stop,
        )
        try:
            yield record
        except BaseException as exc:
            reason = "cancelled" if _is_cancellation(exc) else "error"
            try:
                self.close_lease(record.lease_id, reason=reason)
            except Exception as close_exc:
                logger.warning(
                    "remote.lease_cleanup_failed lease_id=%s error=%s",
                    record.lease_id,
                    redact_text(str(close_exc)),
                )
            raise
        else:
            self.close_lease(record.lease_id, reason="finished")

    # -- expiry / reaping --------------------------------------------------

    def _list_active_rows(self) -> list[Mapping[str, Any]]:
        try:
            rows = self.ledger.list_leases(active_only=True)
        except TypeError:
            rows = self.ledger.list_leases()
        if not isinstance(rows, list):
            return []
        return [row for row in rows if isinstance(row, Mapping)]

    def enforce_expired(self, now: Any = None) -> list[dict[str, Any]]:
        """Stop and release every active lease whose ``expires_at`` has passed.

        Returns one JSON-safe report per expired lease with fields including
        ``lease_id``, ``provider``, ``instance_id``, ``expired``, ``closed``,
        ``released``, ``stopped``, ``stop_attempted``, ``reason``, ``status``,
        ``error``, ``expires_at``, ``now``, ``hourly_cost`` and
        ``estimated_spend_usd``. Missing callbacks and already-released states
        are tolerated; a callback failure releases the lease and is reported in
        ``error`` without aborting the remaining leases.
        """

        now_epoch = self._now_epoch(now)
        now_iso = format_timestamp(now_epoch)
        reports: list[dict[str, Any]] = []
        for row in self._list_active_rows():
            record = LeaseRecord.from_ledger(row)
            if not lease_is_active(record):
                continue
            expires_raw: Any = record.expires_at or record.metadata.get("expires_at")
            if expires_raw is None:
                continue
            try:
                expires_epoch = parse_timestamp(expires_raw)
            except ValueError:
                continue
            if expires_epoch > now_epoch:
                continue

            try:
                detail, _stop_exc = self._perform_close(
                    record.lease_id, reason="expired", status="released"
                )
            except Exception as exc:
                error_text = redact_text(str(exc) or exc.__class__.__name__)
                reports.append(
                    {
                        "lease_id": record.lease_id,
                        "provider": record.provider,
                        "instance_id": record.instance_id,
                        "expired": True,
                        "closed": False,
                        "released": False,
                        "stopped": False,
                        "stop_attempted": False,
                        "reason": "expired",
                        "status": record.status,
                        "error": error_text,
                        "expires_at": _optional_str(expires_raw),
                        "now": now_iso,
                        "hourly_cost": record.hourly_cost,
                        "estimated_spend_usd": self.estimate_spend(record, now=now_epoch),
                    }
                )
                continue

            reports.append(
                {
                    "lease_id": record.lease_id,
                    "provider": detail.get("provider", record.provider),
                    "instance_id": detail.get("instance_id", record.instance_id),
                    "expired": True,
                    "closed": bool(detail.get("closed")),
                    "released": bool(detail.get("released")),
                    "stopped": bool(detail.get("stopped")),
                    "stop_attempted": bool(detail.get("stop_attempted")),
                    "reason": "expired",
                    "status": detail.get("status"),
                    "error": detail.get("error"),
                    "expires_at": _optional_str(expires_raw),
                    "now": now_iso,
                    "hourly_cost": record.hourly_cost,
                    "estimated_spend_usd": self.estimate_spend(record, now=now_epoch),
                }
            )
        return reports

    def reap_orphans(self, now: Any = None) -> list[dict[str, Any]]:
        """Alias for :meth:`enforce_expired`."""

        return self.enforce_expired(now=now)

    # -- cost estimation ---------------------------------------------------

    def estimate_spend(
        self, lease: LeaseRecord | Mapping[str, Any] | str, now: Any = None
    ) -> float:
        """Estimate accrued USD spend for a lease record, row or lease id."""

        if isinstance(lease, str):
            record = self._require_lease(lease)
        elif isinstance(lease, LeaseRecord):
            record = lease
        elif isinstance(lease, Mapping):
            record = LeaseRecord.from_ledger(lease)
        else:
            raise RemoteLeaseError("lease must be a LeaseRecord, mapping or lease_id")
        now_epoch = self._now_epoch(now)
        return lease_spend_usd(record, now_epoch=now_epoch)
