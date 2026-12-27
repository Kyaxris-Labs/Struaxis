"""Optional OpenTelemetry bridge with lazy imports and injected-client support."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from struaxis.adapters.observability._common import (
    as_str_tuple,
    redact_attributes,
    redact_error_text,
    safe_exception,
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
from struaxis.core.errors import AdapterUnavailableError

_OTEL_HINT = (
    "OpenTelemetryObserver requires the optional 'opentelemetry-api' package. "
    "Install it with: pip install 'struaxis[otel]'"
)


class _FallbackStatusCode(IntEnum):
    UNSET = 0
    OK = 1
    ERROR = 2


@dataclass(frozen=True)
class _FallbackStatus:
    status_code: _FallbackStatusCode = _FallbackStatusCode.UNSET
    description: str | None = None


def _status_types_from_loaded_modules() -> tuple[Any, Any]:
    """Use Status/StatusCode from an already-imported OpenTelemetry module, if any."""
    trace_module = sys.modules.get("opentelemetry.trace")
    if trace_module is None:
        package = sys.modules.get("opentelemetry")
        trace_module = getattr(package, "trace", None) if package is not None else None
    if trace_module is not None:
        status_class = getattr(trace_module, "Status", None)
        status_code = getattr(trace_module, "StatusCode", None)
        if status_class is not None and status_code is not None:
            return status_class, status_code
    return _FallbackStatus, _FallbackStatusCode


def _load_otel_api() -> tuple[Any, Any]:
    try:
        from opentelemetry import metrics, trace
    except ImportError as exc:
        raise AdapterUnavailableError(_OTEL_HINT) from exc
    return trace, metrics


def _status_types_from_module(trace_module: Any) -> tuple[Any, Any]:
    status_class = getattr(trace_module, "Status", None)
    status_code = getattr(trace_module, "StatusCode", None)
    if status_class is not None and status_code is not None:
        return status_class, status_code
    return _FallbackStatus, _FallbackStatusCode


class OpenTelemetryObserver:
    """Bridge events, metrics and spans to OpenTelemetry tracer/meter clients.

    This mirrors the :class:`ObservabilityAdapter` facade but writes through the
    OpenTelemetry API instead of sinks. ``tracer`` and ``meter`` may be injected
    (for tests or custom providers); otherwise they are obtained lazily from
    ``opentelemetry.trace.get_tracer`` / ``opentelemetry.metrics.get_meter``.
    Importing this module never imports OpenTelemetry.

    Attributes are redacted before reaching OpenTelemetry, and exceptions passed
    to spans are redacted before ``record_exception``. Unitless non-negative
    integer-valued metrics (including ``3.0``) use a cached counter; all other
    finite numeric metrics use a cached histogram. Calls are protected by
    ``fail_open`` (default ``True``): backend failures are counted in
    ``error_count`` and swallowed instead of breaking a pipeline.
    """

    def __init__(
        self,
        service_name: str = "struaxis",
        *,
        tracer: Any = None,
        meter: Any = None,
        fail_open: bool = True,
        sensitive_keys: Iterable[str] | str | None = None,
        secrets: Iterable[str] | str = (),
    ) -> None:
        self.service_name = validate_name(service_name, "service_name")
        if not isinstance(fail_open, bool):
            raise ObservabilityConfigError("fail_open must be a bool")
        self.fail_open = fail_open
        self.sensitive_keys = as_str_tuple(sensitive_keys, "sensitive_keys")
        self._secrets = as_str_tuple(secrets, "secrets")

        if tracer is not None and not callable(getattr(tracer, "start_span", None)):
            raise ObservabilityConfigError(
                "tracer must define a callable start_span method"
            )
        if meter is not None and not (
            callable(getattr(meter, "create_counter", None))
            or callable(getattr(meter, "create_histogram", None))
        ):
            raise ObservabilityConfigError(
                "meter must define a callable create_counter or create_histogram method"
            )
        if tracer is None or meter is None:
            trace_module, metrics_module = _load_otel_api()
            self._status_types = _status_types_from_module(trace_module)
            if tracer is None:
                tracer = trace_module.get_tracer(self.service_name)
            if meter is None:
                meter = metrics_module.get_meter(self.service_name)
        else:
            self._status_types = _status_types_from_loaded_modules()
        self._tracer = tracer
        self._meter = meter
        self._counters: dict[tuple[str, str | None], Any] = {}
        self._histograms: dict[tuple[str, str | None], Any] = {}
        self._active_backends: list[Any] = []
        self._closed = False
        self._error_count = 0
        self._lock = threading.Lock()

    @property
    def error_count(self) -> int:
        """Number of swallowed backend failures (or raised ones when not fail-open)."""
        with self._lock:
            return self._error_count

    @property
    def errors(self) -> int:
        """Alias for :attr:`error_count`."""
        return self.error_count

    @property
    def closed(self) -> bool:
        """Whether the observer has been closed."""
        return self._closed

    def _ensure_open(self) -> None:
        with self._lock:
            if self._closed:
                raise ObservabilityError("open telemetry observer is closed")

    def _safe_call(self, operation: str, call: Any, default: Any = None) -> Any:
        try:
            return call()
        except Exception as exc:
            with self._lock:
                self._error_count += 1
            if self.fail_open:
                return default
            raise ObservabilityError(
                f"opentelemetry {operation} failed ({type(exc).__name__})"
            ) from None

    def _redact(self, attributes: Mapping[str, Any] | None) -> dict[str, Any]:
        return redact_attributes(
            attributes,
            secrets=self._secrets,
            sensitive_keys=self.sensitive_keys,
        )

    def _get_instrument(
        self,
        cache: dict[tuple[str, str | None], Any],
        key: tuple[str, str | None],
        operation: str,
        create: Any,
    ) -> Any:
        with self._lock:
            instrument = cache.get(key)
        if instrument is not None:
            return instrument
        instrument = self._safe_call(operation, create, default=None)
        if instrument is not None:
            with self._lock:
                cache[key] = instrument
        return instrument

    def emit_event(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> EventRecord:
        """Add an event to the active span, or to a short one-shot span."""
        validated_name = validate_name(name, "event name")
        attrs = self._redact(attributes)
        self._ensure_open()
        with self._lock:
            active = self._active_backends[-1] if self._active_backends else None
        if active is not None:
            add_event = getattr(active, "add_event", None)
            if callable(add_event):
                self._safe_call(
                    "add_event",
                    lambda: add_event(validated_name, attributes=attrs),
                )
            return EventRecord(name=validated_name, attributes=attrs)

        backend = self._safe_call(
            "start_span",
            lambda: self._tracer.start_span(validated_name, attributes=attrs),
            default=None,
        )
        if backend is not None:
            add_event = getattr(backend, "add_event", None)
            if callable(add_event):
                self._safe_call(
                    "add_event",
                    lambda: add_event(validated_name, attributes=attrs),
                )
            end = getattr(backend, "end", None)
            if callable(end):
                self._safe_call("end", end)
        return EventRecord(name=validated_name, attributes=attrs)

    def record_metric(
        self,
        name: str,
        value: float,
        unit: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> MetricRecord:
        """Record a finite metric through a cached counter or histogram."""
        validated_name = validate_name(name, "metric name")
        number, is_non_negative_int = validate_metric_value(value)
        validated_unit = validate_unit(unit)
        attrs = self._redact(attributes)
        self._ensure_open()
        record = MetricRecord(
            name=validated_name,
            value=number,
            unit=validated_unit,
            attributes=attrs,
        )

        create_counter = getattr(self._meter, "create_counter", None)
        create_histogram = getattr(self._meter, "create_histogram", None)
        key = (validated_name, validated_unit)

        if (
            is_non_negative_int
            and validated_unit is None
            and callable(create_counter)
        ):
            instrument = self._get_instrument(
                self._counters,
                key,
                "create_counter",
                lambda: create_counter(validated_name, unit=""),
            )
            if instrument is not None:
                add = getattr(instrument, "add", None)
                if callable(add):
                    self._safe_call(
                        "metric_add",
                        lambda: add(number, attributes=attrs),
                    )
            return record

        if callable(create_histogram):
            instrument = self._get_instrument(
                self._histograms,
                key,
                "create_histogram",
                lambda: create_histogram(
                    validated_name,
                    unit=validated_unit or "",
                ),
            )
            if instrument is not None:
                record_value = getattr(instrument, "record", None)
                if callable(record_value):
                    self._safe_call(
                        "metric_record",
                        lambda: record_value(number, attributes=attrs),
                    )
            return record

        if callable(create_counter) and number >= 0:
            instrument = self._get_instrument(
                self._counters,
                key,
                "create_counter",
                lambda: create_counter(validated_name, unit=validated_unit or ""),
            )
            if instrument is not None:
                add = getattr(instrument, "add", None)
                if callable(add):
                    self._safe_call(
                        "metric_add",
                        lambda: add(number, attributes=attrs),
                    )
            return record
        raise ObservabilityConfigError(
            "meter must define a callable create_histogram or create_counter method"
        )

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> SpanHandle:
        """Start an OpenTelemetry span and return a safe handle."""
        validated_name = validate_name(name, "span name")
        attrs = self._redact(attributes)
        self._ensure_open()
        backend = self._safe_call(
            "start_span",
            lambda: self._tracer.start_span(validated_name, attributes=attrs),
            default=None,
        )
        handle = SpanHandle(
            name=validated_name,
            attributes=attrs,
            _backend=backend,
        )
        if backend is not None:
            with self._lock:
                self._active_backends.append(backend)
        return handle

    def _remove_active_backend(self, backend: Any) -> None:
        with self._lock:
            for index in range(len(self._active_backends) - 1, -1, -1):
                if self._active_backends[index] is backend:
                    del self._active_backends[index]
                    break

    def finish_span(
        self,
        handle: SpanHandle,
        status: str = "ok",
        attributes: Mapping[str, Any] | None = None,
        error: BaseException | str | None = None,
    ) -> SpanRecord | None:
        """Finish a span, recording sanitized error/status; repeated calls no-op."""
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
        backend = handle._backend
        if backend is not None:
            setter = getattr(backend, "set_attribute", None)
            if callable(setter):
                for key, value in finish_attributes.items():
                    self._safe_call(
                        "set_attribute",
                        lambda key=key, value=value: setter(key, value),
                    )
            if error is not None:
                record_exception = getattr(backend, "record_exception", None)
                if callable(record_exception):
                    sanitized_error = safe_exception(error, secrets=self._secrets)
                    self._safe_call(
                        "record_exception",
                        lambda: record_exception(sanitized_error),
                    )
            status_class, status_code = self._status_types
            if normalized_status == "ok":
                code = status_code.OK
            elif normalized_status == "error":
                code = status_code.ERROR
            else:
                code = status_code.UNSET
            description = error_text
            if description is None and normalized_status not in ("ok", "unset"):
                description = normalized_status
            try:
                status_object = status_class(status_code=code, description=description)
            except TypeError:
                try:
                    status_object = status_class(code, description)
                except Exception:
                    status_object = None
            set_status = getattr(backend, "set_status", None)
            if status_object is not None and callable(set_status):
                self._safe_call("set_status", lambda: set_status(status_object))
            end = getattr(backend, "end", None)
            if callable(end):
                self._safe_call("end", end)
            self._remove_active_backend(backend)
        return SpanRecord(
            name=handle.name,
            attributes=merged_attributes,
            status=normalized_status,
            duration_ms=duration_ms,
            error=error_text,
        )

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Context manager recording exceptions (redacted) and re-raising them."""
        handle = self.start_span(name, attributes)
        try:
            yield handle
        except BaseException as exc:
            self.finish_span(handle, status="error", error=exc)
            raise
        else:
            self.finish_span(handle, status="ok")

    def flush(self) -> None:
        """No-op for API compatibility; OpenTelemetry providers own flushing."""
        return None

    def close(self) -> None:
        """Mark the observer closed; repeated calls are no-ops."""
        with self._lock:
            self._closed = True


__all__ = [
    "OpenTelemetryObserver",
]
