"""Dependency-free observability facade with JSONL and optional OpenTelemetry bridges."""

from __future__ import annotations

from struaxis.adapters.observability._common import redact_attributes, sanitize_attributes
from struaxis.adapters.observability.adapter import ObservabilityAdapter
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
from struaxis.adapters.observability.otel import OpenTelemetryObserver
from struaxis.adapters.observability.sinks import JsonlSink, MemorySink, Record, Sink

__all__ = [
    "EventRecord",
    "JsonlSink",
    "MemorySink",
    "MetricRecord",
    "ObservabilityAdapter",
    "ObservabilityConfigError",
    "ObservabilityError",
    "OpenTelemetryObserver",
    "Record",
    "Sink",
    "SpanHandle",
    "SpanRecord",
    "redact_attributes",
    "sanitize_attributes",
]
