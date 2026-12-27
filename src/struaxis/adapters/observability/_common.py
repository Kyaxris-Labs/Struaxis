"""Shared validation and redaction helpers for observability adapters."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from struaxis.adapters.observability.errors import ObservabilityConfigError
from struaxis.redaction import redact_text, redact_value


def as_str_tuple(
    value: Iterable[str] | str | None,
    label: str,
) -> tuple[str, ...]:
    """Normalize an optional string or iterable of strings."""
    if value is None:
        return ()
    if isinstance(value, str):
        items: tuple[Any, ...] = (value,)
    elif isinstance(value, (bytes, bytearray)):
        raise ObservabilityConfigError(f"{label} must be a string or iterable of strings")
    else:
        try:
            items = tuple(value)
        except TypeError:
            raise ObservabilityConfigError(
                f"{label} must be a string or iterable of strings"
            ) from None
    result: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ObservabilityConfigError(f"{label} entries must be non-empty strings")
        result.append(item.strip())
    return tuple(result)


def validate_name(name: Any, label: str = "name") -> str:
    """Validate a non-empty string name without echoing its value in errors."""
    if not isinstance(name, str) or not name.strip():
        raise ObservabilityConfigError(f"{label} must be a non-empty string")
    return name


def validate_metric_value(value: Any) -> tuple[float, bool]:
    """Return ``(float_value, is_non_negative_integer)`` for a finite numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObservabilityConfigError("metric value must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ObservabilityConfigError("metric value must be a finite number")
    return number, number >= 0 and number.is_integer()


def validate_unit(unit: Any) -> str | None:
    """Validate an optional metric unit."""
    if unit is None:
        return None
    if not isinstance(unit, str):
        raise ObservabilityConfigError("metric unit must be a string or None")
    return unit


def validate_status(status: Any) -> str:
    """Validate and normalize a span status string to lowercase."""
    if not isinstance(status, str) or not status.strip():
        raise ObservabilityConfigError("span status must be a non-empty string")
    return status.strip().lower()


def _sanitize_value(value: Any, depth: int) -> Any:
    if depth > 32:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_value(child, depth + 1)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(child, depth + 1) for child in value]
    if isinstance(value, (set, frozenset)):
        cleaned = [_sanitize_value(child, depth + 1) for child in value]
        return sorted(cleaned, key=lambda item: repr(item))
    try:
        rendered = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    if not isinstance(rendered, str):
        return f"<{type(value).__name__}>"
    return rendered


def sanitize_attributes(attributes: Any) -> dict[str, Any]:
    """Convert a mapping into a fresh JSON-safe dict without mutating input."""
    if attributes is None:
        return {}
    if not isinstance(attributes, Mapping):
        raise ObservabilityConfigError("attributes must be a mapping")
    return {
        str(key): _sanitize_value(value, 0)
        for key, value in attributes.items()
    }


def redact_attributes(
    attributes: Any,
    *,
    secrets: Iterable[str] = (),
    sensitive_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Sanitize and redact an attributes mapping, returning a fresh dict."""
    sanitized = sanitize_attributes(attributes)
    redacted = redact_value(
        sanitized,
        tuple(secrets),
        secret_keys=tuple(sensitive_keys),
    )
    if not isinstance(redacted, dict):
        return {}
    return redacted


def redact_error_text(error: Any, *, secrets: Iterable[str] = ()) -> str:
    """Render an error as a safe redacted string (never includes raw text input)."""
    detail = (
        f"{type(error).__name__}: {error}"
        if isinstance(error, BaseException)
        else str(error)
    )
    return redact_text(detail, tuple(secrets))


def safe_exception(error: Any, *, secrets: Iterable[str] = ()) -> BaseException:
    """Return the original benign exception, or a redacted equivalent copy."""
    if not isinstance(error, BaseException):
        message = redact_text(str(error), tuple(secrets))
        return Exception(message)
    original_message = str(error)
    redacted_message = redact_text(original_message, tuple(secrets))
    if redacted_message == original_message:
        return error
    error_type = type(error)
    try:
        candidate = error_type(redacted_message)
    except Exception:
        candidate = None
    if isinstance(candidate, BaseException) and str(candidate) == redacted_message:
        return candidate
    return RuntimeError(f"{error_type.__name__}: {redacted_message}")
