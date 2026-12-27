"""Provider-neutral framework for asynchronous batch API adapters.

The framework is synchronous, uses an injected or lazily created ``httpx.Client``
and never stores provider credentials. API keys are read from the configured
environment variable at request time and are redacted from errors, logs and reprs.

Optional ledger and budget integration is available through ``ledger``,
``run_id``, ``node_name``, per-million token pricing and ``budget`` constructor
arguments. When configured, batch lifecycle events and aggregate usage are
recorded idempotently; when omitted, providers keep their original network-only
behavior. :meth:`BatchProvider.attach` resumes an existing batch ID without
resubmitting.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text

logger = logging.getLogger("struaxis.batch")

MAX_ERROR_BODY = 500

TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "canceled"})
FAILED_TERMINAL_STATUSES = frozenset({"failed", "expired", "canceled"})

_STATUS_ALIASES: dict[str, str] = {
    "pending": "pending",
    "queued": "pending",
    "validating": "pending",
    "in_progress": "in_progress",
    "in-progress": "in_progress",
    "running": "in_progress",
    "processing": "in_progress",
    "finalizing": "in_progress",
    "canceling": "canceling",
    "cancelling": "canceling",
    "completed": "completed",
    "succeeded": "completed",
    "success": "completed",
    "ended": "completed",
    "failed": "failed",
    "failure": "failed",
    "error": "failed",
    "expired": "expired",
    "canceled": "canceled",
    "cancelled": "canceled",
}

_PROVIDER_STATUS_ALIASES: dict[str, dict[str, str]] = {
    "openai": {
        "validating": "pending",
        "in_progress": "in_progress",
        "finalizing": "in_progress",
        "cancelling": "canceling",
        "completed": "completed",
        "failed": "failed",
        "expired": "expired",
        "cancelled": "canceled",
    },
    "anthropic": {
        "in_progress": "in_progress",
        "canceling": "canceling",
        "cancelling": "canceling",
        "ended": "completed",
    },
    "gemini": {
        "batch_state_unspecified": "unknown",
        "job_state_unspecified": "unknown",
        "pending": "pending",
        "queued": "pending",
        "batch_state_pending": "pending",
        "job_state_pending": "pending",
        "running": "in_progress",
        "in_progress": "in_progress",
        "batch_state_running": "in_progress",
        "job_state_running": "in_progress",
        "succeeded": "completed",
        "completed": "completed",
        "batch_state_succeeded": "completed",
        "job_state_succeeded": "completed",
        "failed": "failed",
        "batch_state_failed": "failed",
        "job_state_failed": "failed",
        "cancelled": "canceled",
        "canceled": "canceled",
        "batch_state_cancelled": "canceled",
        "job_state_cancelled": "canceled",
        "batch_state_canceled": "canceled",
        "job_state_canceled": "canceled",
        "expired": "expired",
        "batch_state_expired": "expired",
        "job_state_expired": "expired",
    },
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class BatchError(StruaxisError):
    """Base class for batch adapter failures."""


class BatchConfigError(BatchError, ValueError):
    """Invalid batch provider configuration or missing credentials."""


class BatchValidationError(BatchError, ValueError):
    """Invalid batch request arguments or wait parameters."""


class BatchAPIError(BatchError):
    """A batch API call failed, or a batch ended in a failed terminal state."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str | None = None,
        *,
        secrets: Iterable[str] = (),
        batch_status: str | None = None,
    ) -> None:
        secret_list = tuple(secrets)
        self.status_code = status_code
        self.code = None if code is None else redact_text(str(code), secret_list)
        self.batch_status = batch_status
        self.message = redact_text(str(message), secret_list)
        super().__init__(self.message)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status_code={self.status_code!r}, "
            f"code={self.code!r}, batch_status={self.batch_status!r}, "
            f"message={str(self)!r})"
        )


class BatchTimeoutError(BatchError):
    """wait() did not observe a terminal batch state before the timeout."""

    def __init__(
        self,
        message: str,
        *,
        batch_id: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.batch_id = batch_id
        self.timeout = timeout
        super().__init__(message)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


def _validate_messages(messages: Any) -> list[dict[str, Any]]:
    if (
        isinstance(messages, (str, bytes, bytearray, Mapping))
        or not isinstance(messages, Sequence)
        or len(messages) == 0
    ):
        raise BatchValidationError("messages must be a non-empty sequence of message mappings")
    normalized: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise BatchValidationError(f"messages[{index}] must be a mapping")
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise BatchValidationError(f"messages[{index}] must have a non-empty string 'role'")
        if "content" not in message:
            raise BatchValidationError(f"messages[{index}] must have a 'content' field")
        try:
            copied = copy.deepcopy(dict(message))
        except Exception:
            raise BatchValidationError(f"messages[{index}] must be copyable") from None
        normalized.append(copied)
    return normalized


@dataclass(frozen=True)
class BatchRequest:
    """One provider-neutral batch request with role/content messages and extra params."""

    custom_id: str
    messages: Sequence[Mapping[str, Any]]
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.custom_id, str) or not self.custom_id.strip():
            raise BatchValidationError("custom_id must be a non-empty string")
        normalized_messages = _validate_messages(self.messages)
        if not isinstance(self.params, Mapping):
            raise BatchValidationError("params must be a mapping")
        try:
            copied_params = copy.deepcopy(dict(self.params))
        except Exception:
            raise BatchValidationError("params must be copyable") from None
        object.__setattr__(self, "messages", normalized_messages)
        object.__setattr__(self, "params", copied_params)


@dataclass
class BatchJob:
    """A normalized batch job status with raw provider status and payload preserved.

    ``status`` is the normalized status; ``raw_status`` is the provider's raw value.
    ``request_counts`` uses provider-neutral integer keys where reported:
    ``total``, ``completed``, ``failed`` and, when applicable, ``processing``,
    ``canceled`` and ``expired``.
    """

    batch_id: str
    status: str
    provider: str
    request_counts: dict[str, int] = field(default_factory=dict)
    output_file_id: str | None = None
    error_file_id: str | None = None
    canceled_at: str | int | float | None = None
    expires_at: str | int | float | None = None
    raw_status: str | None = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class BatchResult:
    """One normalized per-request batch result.

    Token ``usage`` is normalized to ``prompt_tokens``, ``completion_tokens`` and
    ``total_tokens`` when the provider reports usage. Per-request failures,
    cancellations and expirations are returned as results with ``error`` set and
    ``content`` as ``None`` rather than raising.
    """

    custom_id: str
    content: str | None = None
    error: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Status normalization
# ---------------------------------------------------------------------------


def normalize_status(
    raw_status: Any,
    provider: str | None = None,
    *,
    request_counts: Mapping[str, Any] | None = None,
) -> str:
    """Map a provider status string to a neutral status while callers keep the raw value.

    Neutral statuses are ``pending``, ``in_progress``, ``canceling``,
    ``completed``, ``failed``, ``expired``, ``canceled`` and ``unknown``.
    Terminal statuses are ``completed``, ``failed``, ``expired`` and ``canceled``.

    For Anthropic, ``processing_status="ended"`` becomes ``completed`` unless
    every request was canceled or every request expired (per ``request_counts``).
    Provider-specific raw statuses remain available on :attr:`BatchJob.raw_status`.
    """

    if raw_status is None:
        return "unknown"
    raw = str(raw_status).strip()
    if not raw:
        return "unknown"
    key = raw.lower()
    provider_key = provider.strip().lower() if isinstance(provider, str) else None

    if provider_key == "anthropic" and key == "ended":
        if isinstance(request_counts, Mapping):
            counts = _coerce_anthropic_counts(request_counts)
            total = sum(counts.values())
            if total > 0 and counts["canceled"] == total:
                return "canceled"
            if total > 0 and counts["expired"] == total:
                return "expired"
        return "completed"

    if provider_key in _PROVIDER_STATUS_ALIASES:
        mapped = _PROVIDER_STATUS_ALIASES[provider_key].get(key)
        if mapped is not None:
            return mapped
    return _STATUS_ALIASES.get(key, "unknown")


def is_terminal_status(status: Any) -> bool:
    """Return True when the normalized status is a terminal batch state."""

    return isinstance(status, str) and status in TERMINAL_STATUSES


def _coerce_anthropic_counts(request_counts: Mapping[str, Any]) -> dict[str, int]:
    processing = _non_negative_int(request_counts.get("processing", 0))
    succeeded = _non_negative_int(request_counts.get("succeeded", 0))
    errored = _non_negative_int(request_counts.get("errored", 0))
    canceled = _non_negative_int(request_counts.get("canceled", 0)) + _non_negative_int(
        request_counts.get("cancelled", 0)
    )
    expired = _non_negative_int(request_counts.get("expired", 0))
    return {
        "processing": processing,
        "succeeded": succeeded,
        "errored": errored,
        "canceled": canceled,
        "expired": expired,
    }


# ---------------------------------------------------------------------------
# Small shared helpers (also used by provider modules)
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _positive_number(value: Any) -> bool:
    return _is_number(value) and value > 0


def _non_negative_number(value: Any) -> bool:
    return _is_number(value) and value >= 0


def _non_negative_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def _coerce_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if value >= 0 else 0
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError:
            return 0
        return parsed if parsed >= 0 else 0
    return 0


def _load_httpx() -> Any:
    """Import httpx lazily so stdlib-only installs can import this package."""

    try:
        import httpx
    except ImportError as exc:
        raise AdapterUnavailableError(
            "Batch adapters require the optional 'httpx' dependency; "
            "install it with: pip install 'struaxis[http]'"
        ) from exc
    return httpx


def _response_text(response: Any) -> str:
    try:
        text = response.text
    except Exception:
        text = ""
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="replace")
    if isinstance(text, str):
        return text
    try:
        content = response.content
    except Exception:
        return ""
    if isinstance(content, (bytes, bytearray)):
        return bytes(content).decode("utf-8", errors="replace")
    return ""


def _collapse_redacted(
    text: Any, secrets: Sequence[str] = (), *, limit: int = MAX_ERROR_BODY
) -> str:
    redacted = redact_text("" if text is None else str(text), secrets)
    collapsed = " ".join(redacted.split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "..."
    return collapsed


def _extract_error_fields(payload: Any) -> tuple[str | None, str | None]:
    """Extract (message, code) from common provider error envelopes."""

    if not isinstance(payload, Mapping):
        return None, None
    err = payload.get("error")
    message: str | None = None
    code: str | None = None
    if isinstance(err, Mapping):
        raw_message = err.get("message")
        if raw_message is not None:
            message = str(raw_message)
        code = _preferred_error_code(err)
    elif isinstance(err, str):
        message = err
        code = _preferred_error_code(payload)
    else:
        raw_message = payload.get("message")
        if raw_message is not None:
            message = str(raw_message)
        code = _preferred_error_code(payload)
    return message, code


def _preferred_error_code(payload: Mapping[str, Any]) -> str | None:
    """Pick a meaningful string error code across provider error envelopes.

    String ``code`` (OpenAI), ``type`` (Anthropic), or ``status`` (Gemini) win
    over numeric HTTP-like codes; a numeric code is the final fallback.
    """

    for key in ("code", "type", "status"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    value = payload.get("code")
    if value is not None and not isinstance(value, bool) and str(value) != "":
        return str(value)
    return None


def _format_error_value(
    value: Any, secrets: Sequence[str] = (), fallback: str | None = None
) -> str | None:
    """Format a provider error value into a redacted single-line summary."""

    if value is None:
        return fallback
    if isinstance(value, Mapping):
        message, code = _extract_error_fields(value)
        if message and code:
            text = f"{code}: {message}"
        elif message:
            text = message
        elif code:
            text = code
        else:
            text = str(dict(value))
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)
    collapsed = _collapse_redacted(text, secrets)
    return collapsed or fallback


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


# ---------------------------------------------------------------------------
# Base provider
# ---------------------------------------------------------------------------


class BatchProvider(ABC):
    """Base class for synchronous batch providers.

    Shared behavior:

    * credentials are read from ``api_key_env`` on every request and redacted;
    * ``client`` may be injected (never closed by the provider) or created lazily
      with ``httpx`` (closed by :meth:`close`);
    * retryable HTTP statuses (408, 425, 429, 5xx) and httpx timeout/transport
      errors are retried up to ``max_retries`` times. A finite numeric
      ``Retry-After`` header is honored verbatim; otherwise the delay for attempt
      ``n`` (0-based) is ``min(backoff_max, backoff_base * 2**n)`` with no jitter;
    * :meth:`wait` polls :meth:`get` until the normalized status is ``completed``.
      Terminal ``failed``, ``expired`` and ``canceled`` statuses raise
      :class:`BatchAPIError`; exceeding ``timeout`` raises :class:`BatchTimeoutError`;
    * :meth:`results` is only valid for ``completed`` batches. Non-terminal
      batches raise :class:`BatchError`; terminal failed/expired/canceled batches
      raise :class:`BatchAPIError`.
    """

    provider_name: ClassVar[str] = "batch"
    default_max_requests: ClassVar[int] = 50_000

    def __init__(
        self,
        *,
        api_key_env: str,
        base_url: str,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        max_requests: int | None = None,
        max_result_lines: int = 100_000,
        client: Any = None,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], Any] | None = None,
        monotonic: Callable[[], float] | None = None,
        ledger: Any = None,
        run_id: str | None = None,
        node_name: str | None = None,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        budget: Any = None,
    ) -> None:
        if not isinstance(api_key_env, str) or not api_key_env.strip():
            raise BatchConfigError("api_key_env must be a non-empty string")
        if not isinstance(base_url, str) or not base_url.strip():
            raise BatchConfigError("base_url must be a non-empty string")
        cleaned_base_url = base_url.strip().rstrip("/")
        if not cleaned_base_url:
            raise BatchConfigError("base_url must be a non-empty URL")
        if not _positive_number(timeout):
            raise BatchConfigError("timeout must be a positive finite number")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise BatchConfigError("max_retries must be an integer >= 0")
        if not _non_negative_number(backoff_base):
            raise BatchConfigError("backoff_base must be a non-negative finite number")
        if not _non_negative_number(backoff_max):
            raise BatchConfigError("backoff_max must be a non-negative finite number")
        limit = self.default_max_requests if max_requests is None else max_requests
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise BatchConfigError("max_requests must be an integer >= 1")
        if (
            isinstance(max_result_lines, bool)
            or not isinstance(max_result_lines, int)
            or max_result_lines < 1
        ):
            raise BatchConfigError("max_result_lines must be an integer >= 1")
        if environ is not None and not isinstance(environ, Mapping):
            raise BatchConfigError("environ must be a mapping or None")
        if sleep is not None and not callable(sleep):
            raise BatchConfigError("sleep must be callable")
        if monotonic is not None and not callable(monotonic):
            raise BatchConfigError("monotonic must be callable")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise BatchConfigError("run_id must be a non-empty string or None")
        if node_name is not None and (not isinstance(node_name, str) or not node_name.strip()):
            raise BatchConfigError("node_name must be a non-empty string or None")
        if input_cost_per_million is not None and not _non_negative_number(
            input_cost_per_million
        ):
            raise BatchConfigError(
                "input_cost_per_million must be a non-negative finite number or None"
            )
        if output_cost_per_million is not None and not _non_negative_number(
            output_cost_per_million
        ):
            raise BatchConfigError(
                "output_cost_per_million must be a non-negative finite number or None"
            )
        if budget is not None:
            has_preflight = callable(getattr(budget, "require_preflight", None)) or callable(
                getattr(budget, "preflight", None)
            )
            has_record = callable(getattr(budget, "record_response", None)) or callable(
                getattr(budget, "record", None)
            )
            if not (has_preflight and has_record):
                raise BatchConfigError(
                    "budget must expose require_preflight() and record_response() or record()"
                )

        self.api_key_env = api_key_env.strip()
        self.base_url = cleaned_base_url
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.backoff_base = float(backoff_base)
        self.backoff_max = float(backoff_max)
        self.max_requests = limit
        self.max_result_lines = max_result_lines
        self._client = client
        self._owns_client = False
        self._environ: Mapping[str, str] | None = environ
        self._sleep = sleep
        self._monotonic = monotonic
        self.ledger = ledger
        self.run_id = run_id.strip() if isinstance(run_id, str) else None
        self.node_name = node_name.strip() if isinstance(node_name, str) else None
        self.input_cost_per_million = (
            float(input_cost_per_million) if input_cost_per_million is not None else None
        )
        self.output_cost_per_million = (
            float(output_cost_per_million) if output_cost_per_million is not None else None
        )
        self.budget = budget
        self._attached_batch_id: str | None = None
        self._batch_models: dict[str, str] = {}
        self._accounted_batches: set[str] = set()
        self._terminal_events_recorded: set[str] = set()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.provider_name!r}, "
            f"api_key_env={self.api_key_env!r}, base_url={self.base_url!r}, "
            f"timeout={self.timeout!r})"
        )

    # -- client lifecycle ---------------------------------------------------

    @property
    def client(self) -> Any:
        """The underlying HTTP client, or None before lazy creation."""

        return self._client

    def __enter__(self) -> BatchProvider:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client only when this provider created it."""

        if self._client is not None and self._owns_client:
            client = self._client
            self._client = None
            self._owns_client = False
            client.close()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        httpx_mod = _load_httpx()
        self._client = httpx_mod.Client(timeout=self.timeout)
        self._owns_client = True
        return self._client

    # -- credentials --------------------------------------------------------

    def _read_api_key(self) -> str:
        environ = os.environ if self._environ is None else self._environ
        raw = environ.get(self.api_key_env)
        if not isinstance(raw, str) or not raw.strip():
            raise BatchConfigError(
                f"API key environment variable {self.api_key_env!r} is missing or empty"
            )
        return raw.strip()

    def _optional_secrets(self) -> tuple[str, ...]:
        environ = os.environ if self._environ is None else self._environ
        try:
            raw = environ.get(self.api_key_env)
        except Exception:
            return ()
        if isinstance(raw, str) and raw.strip():
            return (raw.strip(),)
        return ()

    # -- HTTP plumbing ------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _retry_delay(self, attempt: int, response: Any) -> float:
        if response is not None:
            retry_after = _retry_after_seconds(response)
            if retry_after is not None:
                return retry_after
        base = min(self.backoff_max, self.backoff_base * float(2 ** min(attempt, 60)))
        return max(0.0, base)

    def _sleep_sync(self, delay: float) -> None:
        sleep_fn = self._sleep if self._sleep is not None else time.sleep
        sleep_fn(delay)

    @staticmethod
    def _retryable_exceptions() -> tuple[type[BaseException], ...]:
        try:
            import httpx
        except ImportError:
            return ()
        return (httpx.TimeoutException, httpx.TransportError)

    def _request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str],
        secrets: Sequence[str] = (),
        json_body: Any = None,
        content: Any = None,
        data: Any = None,
        files: Any = None,
        params: Mapping[str, Any] | None = None,
        context: str | None = None,
    ) -> Any:
        client = self._ensure_client()
        url = self._url(path)
        label = context or f"{method} {path}"
        retryable = self._retryable_exceptions()
        max_attempts = self.max_retries + 1
        for attempt in range(max_attempts):
            kwargs: dict[str, Any] = {"headers": dict(headers)}
            if params is not None:
                kwargs["params"] = dict(params)
            if json_body is not None:
                kwargs["json"] = json_body
            if content is not None:
                kwargs["content"] = content
            if data is not None:
                kwargs["data"] = data
            if files is not None:
                kwargs["files"] = files
            caught: BaseException | None = None
            response: Any = None
            try:
                response = client.request(method, url, **kwargs)
            except retryable as exc:
                caught = exc
            if caught is not None:
                if attempt >= self.max_retries:
                    message = (
                        f"{self.provider_name} request failed after {max_attempts} attempt(s) "
                        f"for {label}: {type(caught).__name__}: {caught}"
                    )
                    raise BatchAPIError(message, status_code=None, secrets=secrets) from None
                delay = self._retry_delay(attempt, response=None)
                logger.warning(
                    "%s request retry attempt=%d/%d method=%s status=None delay=%.3f",
                    self.provider_name,
                    attempt + 1,
                    max_attempts,
                    method,
                    delay,
                )
                self._sleep_sync(delay)
                continue

            status = int(response.status_code)
            if 200 <= status < 300:
                return response

            retryable_status = status in (408, 425, 429) or 500 <= status <= 599
            if retryable_status and attempt < self.max_retries:
                delay = self._retry_delay(attempt, response=response)
                logger.warning(
                    "%s request retry attempt=%d/%d method=%s status=%d delay=%.3f",
                    self.provider_name,
                    attempt + 1,
                    max_attempts,
                    method,
                    status,
                    delay,
                )
                self._sleep_sync(delay)
                continue

            self._raise_api_error(response, status_code=status, secrets=secrets, context=label)
        raise BatchAPIError(  # pragma: no cover - loop always returns or raises
            f"{self.provider_name} request failed: retry loop exhausted",
            secrets=secrets,
        )

    def _raise_api_error(
        self,
        response: Any,
        *,
        status_code: int,
        secrets: Sequence[str],
        context: str,
    ) -> None:
        raw_text = _response_text(response)
        payload: Any = None
        try:
            payload = response.json()
        except Exception:
            payload = None
        message, code = _extract_error_fields(payload) if payload is not None else (None, None)
        if message is not None:
            detail = _collapse_redacted(message, secrets)
        elif raw_text.strip():
            detail = _collapse_redacted(raw_text, secrets)
        else:
            detail = "<empty body>"
        summary = f"{self.provider_name} API returned HTTP {status_code} for {context}"
        if code is not None:
            summary += f" [{redact_text(str(code), secrets)}]"
        summary += f": {detail or '<empty body>'}"
        raise BatchAPIError(summary, status_code=status_code, code=code, secrets=secrets)

    def _json_object(
        self, response: Any, *, context: str, secrets: Sequence[str] = ()
    ) -> dict[str, Any]:
        try:
            data = response.json()
        except Exception:
            snippet = _collapse_redacted(_response_text(response), secrets)
            raise BatchError(
                f"{self.provider_name} returned invalid JSON for {context}: "
                f"{snippet or '<empty body>'}"
            ) from None
        if not isinstance(data, Mapping):
            raise BatchError(
                f"{self.provider_name} returned malformed JSON for {context}: expected an object"
            )
        return dict(data)

    def _parse_jsonl(
        self, text: str, *, context: str, secrets: Sequence[str] = ()
    ) -> list[dict[str, Any]]:
        raw_lines = [line for line in str(text).splitlines() if line.strip()]
        if len(raw_lines) > self.max_result_lines:
            raise BatchError(
                f"{self.provider_name} result for {context} contains {len(raw_lines)} lines, "
                f"exceeding max_result_lines={self.max_result_lines}"
            )
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(raw_lines, start=1):
            try:
                parsed = json.loads(line)
            except (TypeError, ValueError):
                raise BatchError(
                    f"{self.provider_name} returned malformed JSONL for {context} "
                    f"at line {line_number}"
                ) from None
            if not isinstance(parsed, Mapping):
                raise BatchError(
                    f"{self.provider_name} returned malformed JSONL for {context} "
                    f"at line {line_number}: expected an object"
                )
            rows.append(dict(parsed))
        return rows

    # -- accounting, ledger and resumable batches --------------------------

    @property
    def attached_batch_id(self) -> str | None:
        """The most recently submitted or attached batch ID, if any."""

        return self._attached_batch_id

    @property
    def batch_id(self) -> str | None:
        """Alias for :attr:`attached_batch_id`."""

        return self._attached_batch_id

    def _resolve_batch_id(self, batch_id: str | None) -> str:
        if batch_id is None:
            batch_id = self._attached_batch_id
        return self._validate_batch_id(batch_id)

    def attach(self, batch_id: str) -> BatchJob:
        """Attach to an existing batch ID without resubmitting and fetch its state.

        After a successful attach, ``get()``, ``wait()``, ``results()`` and
        ``cancel()`` may be called without a ``batch_id`` argument.
        """

        batch_id = self._validate_batch_id(batch_id)
        job = self.get(batch_id)
        self._attached_batch_id = job.batch_id
        if not (
            self.ledger is not None
            and self.run_id is not None
            and self._ledger_event_exists(
                "batch_attached", batch_id=job.batch_id, provider=self.provider_name
            )
        ):
            self._record_event(
                "batch_attached",
                {
                    "batch_id": job.batch_id,
                    "provider": self.provider_name,
                    "model": self._model_for_batch(job),
                    "status": job.status,
                    "raw_status": job.raw_status,
                    "request_counts": dict(job.request_counts),
                },
            )
        return job

    def resume(self, batch_id: str) -> BatchJob:
        """Alias for :meth:`attach`."""

        return self.attach(batch_id)

    def compute_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Return estimated USD cost from configured per-million token pricing."""

        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            return 0.0
        return (
            int(prompt_tokens) * self.input_cost_per_million
            + int(completion_tokens) * self.output_cost_per_million
        ) / 1_000_000

    def _model_for_batch(self, job: BatchJob) -> str:
        known = self._batch_models.get(job.batch_id)
        if isinstance(known, str) and known:
            return known
        configured = getattr(self, "model", None)
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        raw = job.raw if isinstance(job.raw, Mapping) else {}
        for key in ("model", "model_name"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return "unknown"

    def _record_event(
        self, event_type: str, data: Mapping[str, Any], *, message: str | None = None
    ) -> None:
        if self.ledger is None or self.run_id is None:
            return
        record_event = getattr(self.ledger, "record_event", None)
        if not callable(record_event):
            return
        try:
            record_event(
                self.run_id,
                event_type,
                node_name=self.node_name,
                message=message,
                data=dict(data),
            )
        except TypeError:
            record_event(self.run_id, event_type, data=dict(data))

    def _ledger_events(self) -> list[dict[str, Any]]:
        if self.ledger is None or self.run_id is None:
            return []
        list_events = getattr(self.ledger, "list_events", None)
        if not callable(list_events):
            return []
        try:
            raw_events = list_events(self.run_id, limit=None)
        except TypeError:
            raw_events = list_events(self.run_id)
        if not isinstance(raw_events, Sequence):
            return []
        events: list[dict[str, Any]] = []
        for event in raw_events:
            if isinstance(event, Mapping):
                events.append(dict(event))
        return events

    def _ledger_event_exists(
        self, event_type: str, *, batch_id: str, provider: str | None = None
    ) -> bool:
        for event in self._ledger_events():
            if event.get("event_type") != event_type:
                continue
            data = event.get("data")
            if not isinstance(data, Mapping):
                continue
            if str(data.get("batch_id", "")) != batch_id:
                continue
            if provider is not None and data.get("provider") not in (None, provider):
                continue
            return True
        return False

    def _note_submitted(
        self,
        job: BatchJob,
        *,
        custom_ids: Sequence[str],
        model: str | None = None,
        request_count: int | None = None,
    ) -> None:
        self._attached_batch_id = job.batch_id
        if isinstance(model, str) and model.strip():
            self._batch_models[job.batch_id] = model.strip()
        count = len(custom_ids) if request_count is None else request_count
        if (
            self.ledger is not None
            and self.run_id is not None
            and not self._ledger_event_exists(
                "batch_submitted", batch_id=job.batch_id, provider=self.provider_name
            )
        ):
            self._record_event(
                "batch_submitted",
                {
                    "batch_id": job.batch_id,
                    "provider": self.provider_name,
                    "model": self._model_for_batch(job),
                    "request_count": count,
                    "custom_ids": list(custom_ids),
                    "status": job.status,
                    "raw_status": job.raw_status,
                    "request_counts": dict(job.request_counts),
                },
            )
        self._note_job(job)

    def _note_job(self, job: BatchJob) -> None:
        """Record a terminal batch event once when a batch reaches a terminal state."""

        if job.status not in TERMINAL_STATUSES:
            return
        event_type = f"batch_{job.status}"
        key = f"{event_type}:{job.batch_id}"
        if key in self._terminal_events_recorded:
            return
        if (
            self.ledger is not None
            and self.run_id is not None
            and self._ledger_event_exists(
                event_type, batch_id=job.batch_id, provider=self.provider_name
            )
        ):
            self._terminal_events_recorded.add(key)
            return
        data: dict[str, Any] = {
            "batch_id": job.batch_id,
            "provider": self.provider_name,
            "model": self._model_for_batch(job),
            "status": job.status,
            "raw_status": job.raw_status,
            "request_counts": dict(job.request_counts),
            "output_file_id": job.output_file_id,
            "error_file_id": job.error_file_id,
        }
        if job.error:
            data["error"] = job.error
        self._record_event(event_type, data)
        self._terminal_events_recorded.add(key)

    def _preflight_budget(
        self,
        *,
        requests: int,
        estimated_cost_usd: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        if self.budget is None:
            return
        if estimated_cost_usd is not None:
            if not _non_negative_number(estimated_cost_usd):
                raise BatchValidationError(
                    "estimated_cost_usd must be a non-negative finite number or None"
                )
            estimated: float | None = float(estimated_cost_usd)
        else:
            estimated = None
        require_preflight = getattr(self.budget, "require_preflight", None)
        if not callable(require_preflight):
            require_preflight = getattr(self.budget, "preflight", None)
        if not callable(require_preflight):
            raise BatchConfigError("budget must expose a callable require_preflight() method")
        try:
            decision = require_preflight(
                estimated_cost_usd=estimated,
                requests=requests,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        except TypeError:
            try:
                decision = require_preflight(requests=requests)
            except TypeError:
                decision = require_preflight()
        if getattr(decision, "allowed", True) is False:
            reasons = getattr(decision, "reasons", ())
            if isinstance(reasons, Sequence) and not isinstance(reasons, str):
                detail = "; ".join(str(reason) for reason in reasons)
            else:
                detail = str(reasons)
            raise BatchError(
                f"{self.provider_name} batch budget preflight denied the request: "
                f"{detail or 'denied'}"
            )

    @staticmethod
    def _budget_pricing_cost(budget: Any, prompt_tokens: int, completion_tokens: int) -> float:
        input_price = getattr(budget, "input_cost_per_million", None)
        output_price = getattr(budget, "output_cost_per_million", None)
        if _non_negative_number(input_price) and _non_negative_number(output_price):
            input_value = cast(float, input_price)
            output_value = cast(float, output_price)
            return (
                prompt_tokens * float(input_value) + completion_tokens * float(output_value)
            ) / 1_000_000
        return 0.0

    def _record_budget_usage(
        self,
        *,
        requests: int,
        prompt_tokens: int,
        completion_tokens: int,
        provider_cost_usd: float | None,
    ) -> None:
        if self.budget is None:
            return
        record = getattr(self.budget, "record", None)
        record_response = getattr(self.budget, "record_response", None)
        cost = (
            provider_cost_usd
            if provider_cost_usd is not None
            else self._budget_pricing_cost(self.budget, prompt_tokens, completion_tokens)
        )
        if callable(record):
            try:
                record(
                    requests=requests,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                )
                return
            except TypeError:
                if not callable(record_response):
                    raise
        if callable(record_response):
            usage: dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            if provider_cost_usd is not None:
                usage["cost_usd"] = provider_cost_usd
            elif cost:
                usage["cost_usd"] = cost
            try:
                record_response(usage)
            except TypeError:
                record_response(
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                    cost_usd=provider_cost_usd if provider_cost_usd is not None else cost,
                )

    def _record_results_usage(self, job: BatchJob, results: Sequence[BatchResult]) -> None:
        """Aggregate completed-batch usage once per batch into ledger and/or budget."""

        batch_key = job.batch_id
        if batch_key in self._accounted_batches:
            return
        if job.status != "completed":
            return
        if (
            self.ledger is not None
            and self.run_id is not None
            and self._ledger_event_exists(
                "batch_usage_recorded", batch_id=batch_key, provider=self.provider_name
            )
        ):
            self._accounted_batches.add(batch_key)
            return
        prompt_tokens = 0
        completion_tokens = 0
        for result in results:
            usage = result.usage if isinstance(result.usage, Mapping) else {}
            prompt_tokens += _non_negative_int(usage.get("prompt_tokens"))
            completion_tokens += _non_negative_int(usage.get("completion_tokens"))
        request_count = len(results)
        provider_priced = (
            self.input_cost_per_million is not None
            and self.output_cost_per_million is not None
        )
        provider_cost: float | None = (
            self.compute_cost(prompt_tokens, completion_tokens) if provider_priced else None
        )
        model = self._model_for_batch(job)
        if self.ledger is not None and self.run_id is not None:
            record_usage = getattr(self.ledger, "record_usage", None)
            usage_id: Any = None
            if callable(record_usage):
                usage_id = record_usage(
                    self.run_id,
                    provider=self.provider_name,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=provider_cost if provider_cost is not None else 0.0,
                    node_name=self.node_name,
                    cached=False,
                    metadata={
                        "batch_id": job.batch_id,
                        "request_count": request_count,
                        "result_count": len(results),
                        "failed_results": sum(1 for r in results if r.error is not None),
                        "pricing_configured": provider_priced,
                    },
                )
            self._record_event(
                "batch_usage_recorded",
                {
                    "batch_id": job.batch_id,
                    "provider": self.provider_name,
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "cost_usd": provider_cost if provider_cost is not None else 0.0,
                    "request_count": request_count,
                    "usage_id": usage_id,
                    "cached": False,
                },
            )
        if self.budget is not None:
            self._record_budget_usage(
                requests=request_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                provider_cost_usd=provider_cost,
            )
        self._accounted_batches.add(batch_key)

    # -- validation helpers -------------------------------------------------

    @staticmethod
    def _validate_batch_id(batch_id: Any) -> str:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise BatchValidationError("batch_id must be a non-empty string")
        return batch_id.strip()

    @staticmethod
    def _ensure_json_serializable(value: Any, *, context: str) -> None:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            raise BatchValidationError(f"{context} must be JSON serializable") from None

    def _validate_custom_id(self, custom_id: str, index: int) -> None:
        """Provider hook for additional custom_id constraints."""

        return None

    def _validate_requests(self, requests: Iterable[BatchRequest]) -> list[BatchRequest]:
        if requests is None or isinstance(requests, (str, bytes, bytearray, Mapping)):
            raise BatchValidationError("requests must be a non-empty iterable of BatchRequest")
        try:
            items = list(requests)
        except TypeError:
            raise BatchValidationError(
                "requests must be a non-empty iterable of BatchRequest"
            ) from None
        if not items:
            raise BatchValidationError("requests must not be empty")
        if len(items) > self.max_requests:
            raise BatchValidationError(
                f"batch contains {len(items)} requests, exceeding max_requests={self.max_requests}"
            )
        seen: set[str] = set()
        for index, request in enumerate(items):
            if not isinstance(request, BatchRequest):
                raise BatchValidationError(f"requests[{index}] must be a BatchRequest")
            custom_id = request.custom_id
            if not isinstance(custom_id, str) or not custom_id.strip():
                raise BatchValidationError(
                    f"requests[{index}].custom_id must be a non-empty string"
                )
            if custom_id in seen:
                raise BatchValidationError(f"duplicate custom_id {custom_id!r}")
            seen.add(custom_id)
            # Defensive re-validation catches mutation of the inner list/dicts.
            _validate_messages(request.messages)
            if not isinstance(request.params, Mapping):
                raise BatchValidationError(f"requests[{index}].params must be a mapping")
            self._validate_custom_id(custom_id, index)
        return items

    def _require_completed(self, job: BatchJob) -> None:
        if job.status == "completed":
            return
        if job.status in FAILED_TERMINAL_STATUSES:
            reason = f": {job.error}" if job.error else ""
            raise BatchAPIError(
                f"Batch {job.batch_id!r} from {self.provider_name} ended with status "
                f"{job.status!r}; results are unavailable{reason}",
                code=f"batch_{job.status}",
                batch_status=job.status,
                secrets=self._optional_secrets(),
            )
        raise BatchError(
            f"Batch {job.batch_id!r} from {self.provider_name} is not completed "
            f"(status={job.status!r}); results are not available yet"
        )

    # -- provider interface -------------------------------------------------

    @abstractmethod
    def submit(self, requests: Iterable[BatchRequest], **options: Any) -> BatchJob:
        """Submit requests and return the created batch job."""

    @abstractmethod
    def get(self, batch_id: str | None = None) -> BatchJob:
        """Fetch the current batch job status (uses attached ID when omitted)."""

    @abstractmethod
    def results(self, batch_id: str | None = None) -> list[BatchResult]:
        """Return normalized results for a completed batch."""

    @abstractmethod
    def cancel(self, batch_id: str | None = None) -> BatchJob:
        """Request cancellation and return the resulting batch job."""

    def wait(
        self,
        batch_id: str | None = None,
        *,
        timeout: float = 300.0,
        poll_interval: float = 5.0,
        sleep: Callable[[float], Any] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> BatchJob:
        """Poll ``get(batch_id)`` until completed, failed, canceled/expired or timed out.

        Returns the completed :class:`BatchJob`. A terminal ``failed``, ``expired``
        or ``canceled`` status raises :class:`BatchAPIError` with the normalized
        status in ``batch_status`` and any provider reason in the message.
        Exceeding ``timeout`` raises :class:`BatchTimeoutError`.
        """

        batch_id = self._resolve_batch_id(batch_id)
        if not _positive_number(timeout):
            raise BatchValidationError("timeout must be a positive finite number")
        if not _positive_number(poll_interval):
            raise BatchValidationError("poll_interval must be a positive finite number")
        sleep_fn = sleep if sleep is not None else self._sleep
        if sleep_fn is None:
            sleep_fn = time.sleep
        clock = monotonic if monotonic is not None else self._monotonic
        if clock is None:
            clock = time.monotonic
        if not callable(sleep_fn):
            raise BatchValidationError("sleep must be callable")
        if not callable(clock):
            raise BatchValidationError("monotonic must be callable")

        timeout_value = float(timeout)
        poll_value = float(poll_interval)
        deadline = float(clock()) + timeout_value
        while True:
            job = self.get(batch_id)
            if job.status == "completed":
                self._note_job(job)
                return job
            if job.status in FAILED_TERMINAL_STATUSES:
                self._note_job(job)
                reason = f": {job.error}" if job.error else ""
                raise BatchAPIError(
                    f"Batch {job.batch_id!r} from {self.provider_name} ended with status "
                    f"{job.status!r}{reason}",
                    code=f"batch_{job.status}",
                    batch_status=job.status,
                    secrets=self._optional_secrets(),
                )
            now = float(clock())
            if now >= deadline:
                raise BatchTimeoutError(
                    f"Batch {job.batch_id!r} from {self.provider_name} did not complete within "
                    f"{timeout_value}s (last status: {job.status!r})",
                    batch_id=job.batch_id,
                    timeout=timeout_value,
                )
            delay = min(poll_value, deadline - now)
            if delay <= 0:
                raise BatchTimeoutError(
                    f"Batch {job.batch_id!r} from {self.provider_name} did not complete within "
                    f"{timeout_value}s (last status: {job.status!r})",
                    batch_id=job.batch_id,
                    timeout=timeout_value,
                )
            sleep_fn(delay)
