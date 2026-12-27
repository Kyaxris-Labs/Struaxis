"""Dependency-free structured observability facade."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any, cast

from struaxis.adapters.observability._common import (
    as_str_tuple,
    redact_attributes,
    redact_error_text,
    validate_metric_value,
    validate_name,
    validate_status,
    validate_unit,
)
from struaxis.adapters.observability.errors import (
    ObservabilityConfigError,
    ObservabilityError,
)
from struaxis.adapters.observability.models import (
    EventRecord,
    MetricRecord,
    SpanHandle,
    SpanRecord,
)
from struaxis.adapters.observability.sinks import Record, Sink


class ObservabilityAdapter:
    """Emit redacted events, metrics and spans to one or more sinks.

    All attributes are sanitized and redacted before any sink sees them, and
    caller mappings are never mutated. Sink failures are swallowed by default
    (``fail_open=True``) while incrementing ``error_count``; with
    ``fail_open=False`` they raise :class:`ObservabilityError` without embedding
    sink exception messages. Configuration, name and value validation errors
    raise :class:`ObservabilityConfigError` regardless of ``fail_open``.
    """

    def __init__(
        self,
        sinks: Iterable[Sink] | Sink,
        *,
        service_name: str = "struaxis",
        sensitive_keys: Iterable[str] | str | None = None,
        fail_open: bool = True,
        secrets: Iterable[str] | str = (),
        on_error: Callable[[str, BaseException], None] | None = None,
    ) -> None:
        self.service_name = validate_name(service_name, "service_name")
        if not isinstance(fail_open, bool):
            raise ObservabilityConfigError("fail_open must be a bool")
        self.fail_open = fail_open
        self.sensitive_keys = as_str_tuple(sensitive_keys, "sensitive_keys")
        self._secrets = as_str_tuple(secrets, "secrets")
        if on_error is not None and not callable(on_error):
            raise ObservabilityConfigError("on_error must be callable or None")
        self._on_error = on_error

        if sinks is None:
            raise ObservabilityConfigError("sinks must be a sink or iterable of sinks")
        if (
            callable(getattr(sinks, "emit", None))
            and not isinstance(sinks, (str, bytes, bytearray, Mapping))
        ):
            sink_list: list[Any] = [sinks]
        elif isinstance(sinks, (str, bytes, bytearray, Mapping)):
            raise ObservabilityConfigError("sinks must be a sink or iterable of sinks")
        else:
            try:
                sink_list = list(cast(Iterable[Sink], sinks))
            except TypeError:
                raise ObservabilityConfigError(
                    "sinks must be a sink or iterable of sinks"
                ) from None
        for index, sink in enumerate(sink_list):
            if not callable(getattr(sink, "emit", None)):
                raise ObservabilityConfigError(
                    f"sink {index} must define a callable emit(record) method"
                )
        self.sinks: tuple[Sink, ...] = tuple(sink_list)
        self._closed = False
        self._error_count = 0
        self._lock = threading.Lock()

    @property
    def error_count(self) -> int:
        """Number of swallowed sink failures (or raised failures when not fail-open)."""
        with self._lock:
            return self._error_count

    @property
    def errors(self) -> int:
        """Alias for :attr:`error_count`."""
        return self.error_count

    @property
    def closed(self) -> bool:
        """Whether the adapter has been closed."""
        return self._closed

    def _handle_sink_error(self, operation: str, exc: BaseException) -> None:
        with self._lock:
            self._error_count += 1
        if self.fail_open:
            if self._on_error is not None:
                with suppress(Exception):
                    self._on_error(operation, exc)
            return
        raise ObservabilityError(
            f"observability {operation} failed ({type(exc).__name__})"
        ) from None

    def _emit(self, record: Record) -> None:
        with self._lock:
            if self._closed:
                raise ObservabilityError("observability adapter is closed")
            sinks = self.sinks
        for sink in sinks:
            try:
                sink.emit(record)
            except Exception as exc:
                self._handle_sink_error("emit", exc)

    def _redact(self, attributes: Mapping[str, Any] | None) -> dict[str, Any]:
        return redact_attributes(
            attributes,
            secrets=self._secrets,
            sensitive_keys=self.sensitive_keys,
        )

    def emit_event(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> EventRecord:
        """Emit a structured event after redacting its attributes."""
        validated_name = validate_name(name, "event name")
        record = EventRecord(name=validated_name, attributes=self._redact(attributes))
        self._emit(record)
        return record

    def record_metric(
        self,
        name: str,
        value: float,
        unit: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> MetricRecord:
        """Record a finite numeric metric after redacting its attributes."""
        validated_name = validate_name(name, "metric name")
        number, _ = validate_metric_value(value)
        validated_unit = validate_unit(unit)
        record = MetricRecord(
            name=validated_name,
            value=number,
            unit=validated_unit,
            attributes=self._redact(attributes),
        )
        self._emit(record)
        return record

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> SpanHandle:
        """Start a span handle; the span record is emitted by ``finish_span``."""
        validated_name = validate_name(name, "span name")
        return SpanHandle(name=validated_name, attributes=self._redact(attributes))

    def finish_span(
        self,
        handle: SpanHandle,
        status: str = "ok",
        attributes: Mapping[str, Any] | None = None,
        error: BaseException | str | None = None,
    ) -> SpanRecord | None:
        """Finish a span and emit one span record; repeated calls are no-ops."""
        if not isinstance(handle, SpanHandle):
            raise ObservabilityConfigError("handle must be a SpanHandle")
        if handle.ended:
            return None
        normalized_status = validate_status(status)
        if error is not None and normalized_status == "ok":
            normalized_status = "error"
        finish_attributes = self._redact(attributes) if attributes is not None else {}
        merged_attributes = dict(handle.attributes)
        merged_attributes.update(finish_attributes)
        error_text = (
            redact_error_text(error, secrets=self._secrets)
            if error is not None
            else None
        )
        duration_ms = max(0.0, (time.monotonic() - handle.start_time) * 1000.0)
        handle._ended = True
        record = SpanRecord(
            name=handle.name,
            attributes=merged_attributes,
            status=normalized_status,
            duration_ms=duration_ms,
            error=error_text,
        )
        self._emit(record)
        return record

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Context manager recording an exception and re-raising it."""
        handle = self.start_span(name, attributes)
        try:
            yield handle
        except BaseException as exc:
            self.finish_span(handle, status="error", error=exc)
            raise
        else:
            self.finish_span(handle, status="ok")

    def flush(self) -> None:
        """Flush all sinks that expose a callable ``flush`` method."""
        with self._lock:
            if self._closed:
                return
            sinks = self.sinks
        for sink in sinks:
            flush = getattr(sink, "flush", None)
            if not callable(flush):
                continue
            try:
                flush()
            except Exception as exc:
                self._handle_sink_error("flush", exc)

    def close(self) -> None:
        """Close all sinks once; repeated calls are no-ops."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sinks = self.sinks
        for sink in sinks:
            close = getattr(sink, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception as exc:
                self._handle_sink_error("close", exc)

    def __enter__(self) -> ObservabilityAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "ObservabilityAdapter",
]
