"""Observability sink protocol and dependency-free sink implementations."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from struaxis.adapters.observability._common import as_str_tuple, sanitize_attributes
from struaxis.adapters.observability.errors import (
    ObservabilityConfigError,
    ObservabilityError,
)
from struaxis.adapters.observability.models import EventRecord, MetricRecord, SpanRecord
from struaxis.redaction import redact_value

Record = MetricRecord | EventRecord | SpanRecord


@runtime_checkable
class Sink(Protocol):
    """Destination for observability records."""

    def emit(self, record: Record) -> None:
        """Emit one record."""
        ...

    def flush(self) -> None:
        """Flush buffered records."""
        ...

    def close(self) -> None:
        """Release resources; closing an already-closed sink is a no-op."""
        ...


class MemorySink:
    """In-memory sink useful for tests, fakes and local inspection."""

    def __init__(self) -> None:
        self._records: list[Record] = []
        self._closed = False
        self._lock = threading.Lock()

    @property
    def records(self) -> list[Record]:
        """Return a shallow copy of collected records."""
        with self._lock:
            return list(self._records)

    @property
    def closed(self) -> bool:
        """Whether the sink has been closed."""
        return self._closed

    def emit(self, record: Record) -> None:
        with self._lock:
            if self._closed:
                raise ObservabilityError("memory sink is closed")
            self._records.append(record)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            self._closed = True


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class JsonlSink:
    """Append redacted JSON Lines records to a UTF-8 file with UTC timestamps.

    The sink is safe for concurrent ``emit`` calls from multiple threads. Parent
    directories are created on first write. Record attributes and text fields are
    redacted with :mod:`struaxis.redaction` before serialization, including any
    configured ``sensitive_keys``. Caller records and mappings are never mutated.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sensitive_keys: Sequence[str] | None = None,
    ) -> None:
        if isinstance(path, Path):
            candidate = path
        elif isinstance(path, str):
            if not path.strip():
                raise ObservabilityConfigError("jsonl sink path must be a non-empty path")
            candidate = Path(path)
        else:
            raise ObservabilityConfigError("jsonl sink path must be a non-empty path")
        if not str(candidate).strip():
            raise ObservabilityConfigError("jsonl sink path must be a non-empty path")
        if candidate.exists() and candidate.is_dir():
            raise ObservabilityConfigError("jsonl sink path must not be a directory")
        self.path = candidate
        self._sensitive_keys = as_str_tuple(sensitive_keys, "sensitive_keys")
        self._handle: TextIO | None = None
        self._closed = False
        self._lock = threading.Lock()

    @property
    def closed(self) -> bool:
        """Whether the sink has been closed."""
        return self._closed

    def _encode(self, record: Any) -> str:
        attributes = sanitize_attributes(getattr(record, "attributes", None))
        if isinstance(record, MetricRecord):
            payload: dict[str, Any] = {
                "type": "metric",
                "name": record.name,
                "value": record.value,
                "unit": record.unit,
                "attributes": attributes,
            }
        elif isinstance(record, EventRecord):
            payload = {
                "type": "event",
                "name": record.name,
                "attributes": attributes,
            }
        elif isinstance(record, SpanRecord):
            payload = {
                "type": "span",
                "name": record.name,
                "status": record.status,
                "duration_ms": record.duration_ms,
                "error": record.error,
                "attributes": attributes,
            }
        else:
            raise ObservabilityError("unsupported observability record type")
        redacted = redact_value(payload, secret_keys=self._sensitive_keys)
        if not isinstance(redacted, dict):
            redacted = {}
        redacted["timestamp"] = _utc_timestamp()
        try:
            return (
                json.dumps(
                    redacted,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
        except (TypeError, ValueError):
            raise ObservabilityError("observability record is not JSON serializable") from None

    def _ensure_handle(self) -> TextIO:
        if self._handle is not None:
            return self._handle
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", newline="\n")
        return self._handle

    def emit(self, record: Record) -> None:
        with self._lock:
            if self._closed:
                raise ObservabilityError("jsonl sink is closed")
            line = self._encode(record)
            try:
                handle = self._ensure_handle()
                handle.write(line)
                handle.flush()
            except OSError as exc:
                if self._handle is not None:
                    with suppress(OSError):
                        self._handle.close()
                    self._handle = None
                raise ObservabilityError(
                    f"jsonl sink write failed ({type(exc).__name__})"
                ) from None

    def flush(self) -> None:
        with self._lock:
            if self._closed or self._handle is None:
                return
            try:
                self._handle.flush()
            except OSError as exc:
                raise ObservabilityError(
                    f"jsonl sink flush failed ({type(exc).__name__})"
                ) from None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._handle
            self._handle = None
            if handle is None:
                return
            try:
                handle.flush()
                handle.close()
            except OSError as exc:
                with suppress(OSError):
                    handle.close()
                raise ObservabilityError(
                    f"jsonl sink close failed ({type(exc).__name__})"
                ) from None

    def __enter__(self) -> JsonlSink:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "JsonlSink",
    "MemorySink",
    "Record",
    "Sink",
]
