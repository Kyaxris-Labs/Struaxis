"""Safe structured observability records and span handles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MetricRecord:
    """One numeric metric observation with redacted attributes."""

    name: str
    value: float
    unit: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:
        return (
            f"MetricRecord(name={self.name!r}, value={self.value!r}, "
            f"unit={self.unit!r}, attributes=<{len(self.attributes)}>)"
        )


@dataclass(frozen=True)
class EventRecord:
    """One structured event with redacted attributes."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict, repr=False)

    def __repr__(self) -> str:
        return (
            f"EventRecord(name={self.name!r}, attributes=<{len(self.attributes)}>)"
        )


@dataclass(frozen=True)
class SpanRecord:
    """One completed span summary with redacted attributes and error text."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict, repr=False)
    status: str = "ok"
    duration_ms: float = 0.0
    error: str | None = None

    def __repr__(self) -> str:
        return (
            f"SpanRecord(name={self.name!r}, status={self.status!r}, "
            f"duration_ms={self.duration_ms!r}, error={bool(self.error)!r}, "
            f"attributes=<{len(self.attributes)}>)"
        )


@dataclass
class SpanHandle:
    """In-flight span state returned by ``start_span``."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict, repr=False)
    start_time: float = field(default_factory=time.monotonic, repr=False)
    _ended: bool = field(default=False, repr=False)
    _backend: Any = field(default=None, repr=False, compare=False)

    @property
    def ended(self) -> bool:
        """Whether the span has already been finished."""
        return self._ended

    def __repr__(self) -> str:
        return (
            f"SpanHandle(name={self.name!r}, ended={self._ended!r}, "
            f"attributes=<{len(self.attributes)}>)"
        )


__all__ = [
    "EventRecord",
    "MetricRecord",
    "SpanHandle",
    "SpanRecord",
]
