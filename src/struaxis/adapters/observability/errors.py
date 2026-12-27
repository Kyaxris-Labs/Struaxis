"""Observability errors."""

from __future__ import annotations

from struaxis.core.errors import StruaxisError


class ObservabilityError(StruaxisError):
    """An observability operation, sink or configuration failed."""


class ObservabilityConfigError(ObservabilityError, ValueError):
    """Observability names, values, attributes or options are invalid."""


__all__ = [
    "ObservabilityConfigError",
    "ObservabilityError",
]
