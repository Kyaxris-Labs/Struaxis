"""Generic webhook notifier with an optional, lazily imported httpx dependency."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import REDACTED, redact_text, redact_value

_VALID_FORMATS = frozenset({"generic", "slack", "discord"})
_RETRYABLE_STATUSES = frozenset({408, 425, 429})
_DISCORD_CONTENT_LIMIT = 2000
_MAX_ERROR_CHARS = 500
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_HTTP_INSTALL_HINT = (
    "The webhook notifier requires the optional 'httpx' package. "
    "Install it with: pip install 'struaxis[http]'"
)


def _sanitize_error_text(text: str, secrets: Iterable[str] = ()) -> str:
    out = redact_text(str(text), secrets)
    out = _URL_RE.sub(REDACTED, out)
    out = " ".join(out.split())
    if len(out) > _MAX_ERROR_CHARS:
        out = out[:_MAX_ERROR_CHARS] + "..."
    return out


class WebhookError(StruaxisError):
    """Base class for webhook notifier failures."""

    def __init__(self, message: str, *, secrets: Iterable[str] = ()) -> None:
        self.message = _sanitize_error_text(str(message), secrets)
        super().__init__(self.message)


class WebhookConfigError(WebhookError):
    """Invalid webhook configuration, missing URL or invalid notify arguments."""


class WebhookDeliveryError(WebhookError):
    """A webhook delivery failed when raised through ``notify_or_raise``."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        attempts: int | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        self.status_code = status_code
        self.attempts = attempts
        super().__init__(message, secrets=secrets)

    def __repr__(self) -> str:
        return (
            f"WebhookDeliveryError(status_code={self.status_code!r}, "
            f"attempts={self.attempts!r}, message={str(self)!r})"
        )


def _load_httpx() -> Any:
    """Import httpx lazily so stdlib-only installs can import this module."""

    try:
        import httpx
    except ImportError as exc:
        raise AdapterUnavailableError(_HTTP_INSTALL_HINT) from exc
    return httpx


def _is_positive_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _is_non_negative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0
    )


def _normalize_webhook_url(url: Any) -> str:
    if not isinstance(url, str):
        raise WebhookConfigError("webhook url must be an http(s) URL")
    text = url.strip()
    if not text or any(char.isspace() for char in text):
        raise WebhookConfigError("webhook url must be an http(s) URL")
    parsed = urlsplit(text)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise WebhookConfigError("webhook url must be an http(s) URL")
    return text


def _normalize_headers(headers: Any, *, name: str = "headers") -> dict[str, str] | None:
    if headers is None:
        return None
    if not isinstance(headers, Mapping):
        raise WebhookConfigError(f"{name} must be a mapping of header names to values")
    normalized: dict[str, str] = {}
    for key, value in headers.items():
        if not isinstance(key, str) or not key.strip():
            raise WebhookConfigError(f"{name} keys must be non-empty strings")
        if not isinstance(value, str):
            raise WebhookConfigError(f"{name} values must be strings")
        if "\r" in value or "\n" in value or "\x00" in value:
            raise WebhookConfigError(f"{name} values must not contain control characters")
        normalized[key] = value
    return normalized


def _merge_headers(*mappings: Mapping[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for mapping in mappings:
        for key, value in mapping.items():
            for existing in list(merged):
                if existing.lower() == key.lower():
                    del merged[existing]
            merged[key] = value
    return merged


def _url_secrets(url: str) -> tuple[str, ...]:
    candidates: list[str] = [url]
    stripped = url.rstrip("/")
    if stripped and stripped != url:
        candidates.append(stripped)
    parsed = urlsplit(url)
    candidates.extend([parsed.netloc, parsed.hostname or "", parsed.path, parsed.query])
    for segment in parsed.path.split("/"):
        candidates.append(segment)
    for key, value in parse_qsl(parsed.query, keep_blank_values=False):
        candidates.append(key)
        candidates.append(value)
    secrets: list[str] = []
    for candidate in candidates:
        if candidate and len(candidate) >= 4 and candidate not in secrets:
            secrets.append(candidate)
    return tuple(secrets)


@dataclass(frozen=True)
class WebhookConfig:
    """Configuration for a webhook notifier.

    ``url_env`` names the environment variable read at call time when no
    explicit ``url`` is set. A webhook URL is treated as a secret: it is never
    exposed in reprs or error messages, and explicit header values are treated
    as sensitive and masked in reprs.
    """

    url_env: str = "STRUAXIS_WEBHOOK_URL"
    url: str | None = field(default=None, repr=False)
    timeout: float = 10.0
    max_attempts: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    format: str = "generic"
    headers: Mapping[str, str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.url_env, str) or not self.url_env.strip():
            raise WebhookConfigError("url_env must be a non-empty string")
        if self.url is not None:
            object.__setattr__(self, "url", _normalize_webhook_url(self.url))
        if not _is_positive_number(self.timeout):
            raise WebhookConfigError("timeout must be a positive finite number")
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise WebhookConfigError("max_attempts must be an integer >= 1")
        if not _is_non_negative_number(self.backoff_base):
            raise WebhookConfigError("backoff_base must be a non-negative finite number")
        if not _is_non_negative_number(self.backoff_max):
            raise WebhookConfigError("backoff_max must be a non-negative finite number")
        if not isinstance(self.format, str):
            raise WebhookConfigError("format must be one of: generic, slack, discord")
        fmt = self.format.strip().lower()
        if fmt not in _VALID_FORMATS:
            raise WebhookConfigError("format must be one of: generic, slack, discord")
        object.__setattr__(self, "format", fmt)
        normalized_headers = _normalize_headers(self.headers, name="headers")
        if normalized_headers is not None:
            object.__setattr__(self, "headers", normalized_headers)

    def resolve_url(self, environ: Mapping[str, str] | None = None) -> str:
        """Resolve the webhook URL without exposing its value in errors."""

        if self.url is not None:
            return self.url
        env = os.environ if environ is None else environ
        raw = env.get(self.url_env)
        if not isinstance(raw, str) or not raw.strip():
            raise WebhookConfigError(
                f"Missing webhook URL; set environment variable {self.url_env!r}"
            )
        return _normalize_webhook_url(raw)

    def __repr__(self) -> str:
        masked_url = REDACTED if self.url is not None else None
        headers_repr = (
            "None"
            if self.headers is None
            else repr({key: REDACTED for key in self.headers})
        )
        return (
            f"WebhookConfig(url_env={self.url_env!r}, url={masked_url!r}, "
            f"timeout={self.timeout!r}, max_attempts={self.max_attempts!r}, "
            f"backoff_base={self.backoff_base!r}, backoff_max={self.backoff_max!r}, "
            f"format={self.format!r}, headers={headers_repr})"
        )


@dataclass(frozen=True)
class NotificationResult:
    """Result of one best-effort webhook notification."""

    delivered: bool
    status_code: int | None = None
    attempts: int = 0
    error: str | None = None

    def __repr__(self) -> str:
        return (
            f"NotificationResult(delivered={self.delivered!r}, "
            f"status_code={self.status_code!r}, attempts={self.attempts!r}, "
            f"error={self.error!r})"
        )


def _validate_optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise WebhookConfigError(f"{name} must be a string or None")
    return value


def _validate_event(event: Any) -> str:
    if not isinstance(event, str) or not event.strip():
        raise WebhookConfigError("event must be a non-empty string")
    return event.strip()


def _format_summary(
    event: str,
    run_id: str | None,
    status: str | None,
    message: str | None,
) -> str:
    parts = [f"[{event}]"]
    if run_id:
        parts.append(f"run={run_id}")
    if status:
        parts.append(f"status={status}")
    summary = " ".join(parts)
    if message:
        summary = f"{summary}: {message}"
    return summary


def _retry_after_seconds(response: Any) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw: Any = None
    for name in ("retry-after", "Retry-After"):
        try:
            candidate = headers.get(name)
        except Exception:
            candidate = None
        if candidate is not None:
            raw = candidate
            break
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _is_transport_error(exc: BaseException) -> bool:
    try:
        import httpx
    except ImportError:
        return isinstance(exc, (OSError, TimeoutError))
    error_types: list[type[BaseException]] = []
    for name in ("TransportError", "TimeoutException"):
        candidate = getattr(httpx, name, None)
        if (
            isinstance(candidate, type)
            and issubclass(candidate, BaseException)
            and candidate not in error_types
        ):
            error_types.append(candidate)
    return bool(error_types) and isinstance(exc, tuple(error_types))


class WebhookNotifier:
    """Synchronous webhook notifier for generic, Slack and Discord formats.

    Delivery retries transport errors and HTTP 408/425/429/5xx up to
    ``config.max_attempts``. Between attempts it sleeps for a numeric,
    non-negative ``Retry-After`` header when present (honored as given) or for
    deterministic exponential backoff ``min(backoff_max, backoff_base * 2**(n-1))``
    after failure ``n``. Other non-2xx responses are not retried. ``notify`` is
    best-effort and returns a failure ``NotificationResult``; configuration
    errors and a missing optional dependency still raise.
    """

    def __init__(
        self,
        config: WebhookConfig | None = None,
        *,
        client: Any = None,
        sleep: Callable[[float], None] | None = None,
        headers: Mapping[str, str] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if config is None:
            config = WebhookConfig()
        elif not isinstance(config, WebhookConfig):
            raise WebhookConfigError("config must be a WebhookConfig instance")
        self.config = config
        extra_headers = _normalize_headers(headers, name="headers")
        self._extra_headers = extra_headers
        self._client = client
        self._owned = False
        self._sleep = sleep if sleep is not None else time.sleep
        self._environ = environ
        parts: list[Mapping[str, str]] = [{"Content-Type": "application/json"}]
        if config.headers is not None:
            parts.append(config.headers)
        if extra_headers is not None:
            parts.append(extra_headers)
        self._request_headers = _merge_headers(*parts)
        self._header_secrets = tuple(
            value
            for source in (config.headers, extra_headers)
            if source is not None
            for value in source.values()
            if value
        )

    def __repr__(self) -> str:
        header_keys = {key: REDACTED for key in self._request_headers}
        return f"WebhookNotifier(config={self.config!r}, headers={header_keys!r})"

    def __enter__(self) -> WebhookNotifier:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client only when it was created by this instance."""

        if not self._owned or self._client is None:
            return
        client = self._client
        self._client = None
        self._owned = False
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        httpx_mod = _load_httpx()
        self._client = httpx_mod.Client(timeout=self.config.timeout)
        self._owned = True
        return self._client

    def _secrets_for(self, url: str) -> tuple[str, ...]:
        secrets: list[str] = []
        for value in (*_url_secrets(url), *self._header_secrets):
            if value and value not in secrets:
                secrets.append(value)
        return tuple(secrets)

    def _backoff_delay(self, attempt: int) -> float:
        base = self.config.backoff_base * float(2 ** min(attempt - 1, 60))
        return max(0.0, min(self.config.backoff_max, base))

    def _build_payload(
        self,
        event: str,
        *,
        run_id: str | None,
        status: str | None,
        message: str | None,
        metadata: Mapping[str, Any] | None,
        fields: Mapping[str, Any] | None,
        secrets: Iterable[str],
    ) -> dict[str, Any]:
        event_text = redact_text(event, secrets)
        run_text = None if run_id is None else redact_text(run_id, secrets)
        status_text = None if status is None else redact_text(status, secrets)
        message_text = None if message is None else redact_text(message, secrets)
        if self.config.format == "slack":
            return {
                "text": _format_summary(event_text, run_text, status_text, message_text)
            }
        if self.config.format == "discord":
            content = _format_summary(event_text, run_text, status_text, message_text)
            if len(content) > _DISCORD_CONTENT_LIMIT:
                content = content[: _DISCORD_CONTENT_LIMIT - 3] + "..."
            return {"content": content}
        redacted_metadata = (
            {}
            if metadata is None
            else redact_value(dict(metadata), secrets=secrets)
        )
        if not isinstance(redacted_metadata, dict):
            redacted_metadata = {}
        payload: dict[str, Any] = {
            "event": event_text,
            "run_id": run_text,
            "status": status_text,
            "message": message_text,
            "metadata": redacted_metadata,
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
        if fields is not None:
            redacted_fields = redact_value(dict(fields), secrets=secrets)
            if not isinstance(redacted_fields, dict):
                redacted_fields = {}
            payload["fields"] = redacted_fields
        return payload

    def notify(
        self,
        event: str,
        *,
        run_id: str | None = None,
        status: str | None = None,
        message: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        fields: Mapping[str, Any] | None = None,
    ) -> NotificationResult:
        """Best-effort notification; returns a failure result on delivery errors."""

        event_text = _validate_event(event)
        run_text = _validate_optional_text(run_id, "run_id")
        status_text = _validate_optional_text(status, "status")
        message_text = _validate_optional_text(message, "message")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise WebhookConfigError("metadata must be a mapping or None")
        if fields is not None and not isinstance(fields, Mapping):
            raise WebhookConfigError("fields must be a mapping or None")
        url = self.config.resolve_url(self._environ)
        secrets = self._secrets_for(url)
        payload = self._build_payload(
            event_text,
            run_id=run_text,
            status=status_text,
            message=message_text,
            metadata=metadata,
            fields=fields,
            secrets=secrets,
        )
        try:
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise WebhookConfigError("webhook payload must be JSON-serializable") from exc
        client = self._ensure_client()
        headers = dict(self._request_headers)
        max_attempts = self.config.max_attempts
        last_error: str | None = None
        last_status: int | None = None
        for attempt in range(1, max_attempts + 1):
            response: Any = None
            caught: BaseException | None = None
            try:
                response = client.post(url, json=payload, headers=headers)
            except Exception as exc:
                if not _is_transport_error(exc):
                    raise
                caught = exc
            if caught is not None:
                last_status = None
                last_error = _sanitize_error_text(
                    f"Webhook transport error: {type(caught).__name__}: {caught}",
                    secrets,
                )
                if attempt >= max_attempts:
                    return NotificationResult(
                        delivered=False,
                        status_code=None,
                        attempts=attempt,
                        error=last_error,
                    )
                self._sleep(self._backoff_delay(attempt))
                continue
            status_code = int(response.status_code)
            if 200 <= status_code < 300:
                return NotificationResult(
                    delivered=True,
                    status_code=status_code,
                    attempts=attempt,
                    error=None,
                )
            last_status = status_code
            last_error = _sanitize_error_text(
                f"Webhook delivery failed with HTTP {status_code}", secrets
            )
            retryable = status_code in _RETRYABLE_STATUSES or status_code >= 500
            if not retryable or attempt >= max_attempts:
                return NotificationResult(
                    delivered=False,
                    status_code=status_code,
                    attempts=attempt,
                    error=last_error,
                )
            delay = _retry_after_seconds(response)
            if delay is None:
                delay = self._backoff_delay(attempt)
            self._sleep(delay)
        return NotificationResult(
            delivered=False,
            status_code=last_status,
            attempts=max_attempts,
            error=last_error,
        )

    def notify_run(
        self,
        run_id: str,
        status: str,
        *,
        message: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        fields: Mapping[str, Any] | None = None,
    ) -> NotificationResult:
        """Convenience wrapper that sends a ``run.status`` event."""

        return self.notify(
            "run.status",
            run_id=run_id,
            status=status,
            message=message,
            metadata=metadata,
            fields=fields,
        )

    def notify_or_raise(
        self,
        event: str,
        *,
        run_id: str | None = None,
        status: str | None = None,
        message: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        fields: Mapping[str, Any] | None = None,
    ) -> NotificationResult:
        """Send a notification and raise ``WebhookDeliveryError`` on failure."""

        result = self.notify(
            event,
            run_id=run_id,
            status=status,
            message=message,
            metadata=metadata,
            fields=fields,
        )
        if result.delivered:
            return result
        error_text = result.error
        if not error_text:
            if result.status_code is not None:
                error_text = f"Webhook delivery failed with HTTP {result.status_code}"
            else:
                error_text = "Webhook delivery failed"
        raise WebhookDeliveryError(
            f"Webhook delivery failed after {result.attempts} attempt(s): {error_text}",
            status_code=result.status_code,
            attempts=result.attempts,
        )


__all__ = [
    "NotificationResult",
    "WebhookConfig",
    "WebhookConfigError",
    "WebhookDeliveryError",
    "WebhookError",
    "WebhookNotifier",
]
