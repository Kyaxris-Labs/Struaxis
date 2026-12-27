"""Async OpenAI-compatible chat-completions teacher adapter."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text

logger = logging.getLogger("struaxis.teacher")

_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_CACHE_USAGE_KEYS = ("cached_tokens", "cache_creation_tokens")
_MAX_ERROR_BODY = 500


class TeacherError(StruaxisError):
    """Base class for teacher adapter failures."""


class TeacherConfigError(TeacherError, ValueError):
    """Invalid teacher configuration, credentials or request arguments."""


class TeacherHTTPError(TeacherError):
    """The teacher endpoint failed at the HTTP or transport layer."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(status_code={self.status_code!r}, message={str(self)!r})"


class TeacherResponseError(TeacherError):
    """The teacher endpoint returned a malformed response."""


class _TeacherRequestError(TeacherError, ValueError):
    """Invalid request arguments supplied to the teacher adapter."""


def _valid_non_negative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _valid_positive_number(value: Any) -> bool:
    return _valid_non_negative_number(value) and value > 0


@dataclass(frozen=True)
class TeacherConfig:
    """Provider-neutral configuration for an OpenAI-compatible endpoint.

    Credentials are never stored here: ``api_key_env`` names the environment
    variable read at request time.
    """

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    concurrency: int = 8
    timeout: float = 60.0
    max_retries: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    default_params: Mapping[str, Any] = field(default_factory=dict)
    provider: str = "openai-compatible"
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None

    def __post_init__(self) -> None:
        for value, name in (
            (self.model, "model"),
            (self.base_url, "base_url"),
            (self.api_key_env, "api_key_env"),
            (self.provider, "provider"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TeacherConfigError(f"{name} must be a non-empty string")
        if (
            isinstance(self.concurrency, bool)
            or not isinstance(self.concurrency, int)
            or self.concurrency < 1
        ):
            raise TeacherConfigError("concurrency must be an integer >= 1")
        if not _valid_positive_number(self.timeout):
            raise TeacherConfigError("timeout must be a positive finite number")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise TeacherConfigError("max_retries must be an integer >= 0")
        if not _valid_non_negative_number(self.backoff_base):
            raise TeacherConfigError("backoff_base must be a non-negative finite number")
        if not _valid_non_negative_number(self.backoff_max):
            raise TeacherConfigError("backoff_max must be a non-negative finite number")
        if not isinstance(self.default_params, Mapping):
            raise TeacherConfigError("default_params must be a mapping")
        try:
            copied_params = copy.deepcopy(dict(self.default_params))
        except Exception:
            raise TeacherConfigError("default_params must be copyable") from None
        object.__setattr__(self, "default_params", copied_params)
        for cost_value, cost_name in (
            (self.input_cost_per_million, "input_cost_per_million"),
            (self.output_cost_per_million, "output_cost_per_million"),
        ):
            if cost_value is not None and not _valid_non_negative_number(cost_value):
                raise TeacherConfigError(f"{cost_name} must be a non-negative finite number or None")


@dataclass(frozen=True)
class TeacherRequest:
    """A single chat-completions request independent of cache/usage state."""

    messages: Sequence[Mapping[str, Any]]
    params: Mapping[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def __post_init__(self) -> None:
        raw_messages = self.messages
        if isinstance(raw_messages, Sequence) and not isinstance(
            raw_messages, (str, bytes, bytearray, Mapping)
        ):
            object.__setattr__(self, "messages", copy.deepcopy(list(raw_messages)))
        if isinstance(self.params, Mapping):
            object.__setattr__(self, "params", copy.deepcopy(dict(self.params)))


@dataclass(frozen=True)
class TeacherResponse:
    """A normalized chat-completions response with cache and cost metadata.

    ``cached`` is true only for a local response-cache hit (which costs zero
    and does not consume budget). ``cached_tokens`` and
    ``cache_creation_tokens`` are optional provider-reported prompt-cache
    counters, mirrored in ``usage`` under the same keys when reported.
    """

    request_id: str | None
    content: str
    model: str
    usage: dict[str, int]
    cost_usd: float
    request_hash: str
    cached: bool = False
    finish_reason: str | None = None
    cached_tokens: int | None = None
    cache_creation_tokens: int | None = None


def _normalize_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalize_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json(child) for child in value]
    return value


def request_hash(
    messages: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    model: str,
    base_url: str,
) -> str:
    """Return a canonical SHA-256 over messages, merged params, model and base URL."""

    payload = {
        "base_url": base_url,
        "model": model,
        "messages": _normalize_json(messages),
        "params": _normalize_json(params),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        return obj[key]
    except (KeyError, IndexError, TypeError):
        return getattr(obj, key, default)


def _token_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _optional_cache_token(raw: Mapping[str, Any], key: str) -> int | None:
    if key not in raw:
        return None
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _prompt_cache_usage(raw: Mapping[str, Any]) -> dict[str, int]:
    """Normalize provider-reported prompt-cache counters without changing core keys.

    Recognizes already-normalized keys (``cached_tokens``/
    ``cache_creation_tokens``) as well as OpenAI
    ``prompt_tokens_details.cached_tokens``, Anthropic
    ``cache_read_input_tokens``/``cache_creation_input_tokens`` and Gemini
    ``cachedContentTokenCount``. Keys are only added when reported by the
    provider so existing usage dictionaries remain unchanged for providers that
    do not report prompt cache usage.
    """

    cache: dict[str, int] = {}
    cached: int | None = None
    for key in ("cached_tokens", "cache_read_input_tokens", "cachedContentTokenCount"):
        candidate = _optional_cache_token(raw, key)
        if candidate is not None:
            cached = candidate
            break
    if cached is None:
        details = raw.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cached = _optional_cache_token(details, "cached_tokens")
    if cached is not None:
        cache["cached_tokens"] = cached
    for key in ("cache_creation_tokens", "cache_creation_input_tokens"):
        creation = _optional_cache_token(raw, key)
        if creation is not None:
            cache["cache_creation_tokens"] = creation
            break
    return cache


def _normalize_usage(raw: Any) -> dict[str, int]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, Mapping):
        raw = {}
    usage = {key: _token_int(raw.get(key, 0)) for key in _USAGE_KEYS}
    usage.update(_prompt_cache_usage(raw))
    return usage


def _redacted_body(response: Any, secrets: Sequence[str], limit: int = _MAX_ERROR_BODY) -> str:
    try:
        raw = response.text
    except Exception:
        raw = ""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    elif not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    redacted = redact_text(raw, secrets)
    collapsed = " ".join(redacted.split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "..."
    return collapsed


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


def _provider_config(
    config: TeacherConfig,
    *,
    default_base_url: str,
    default_api_key_env: str,
    default_provider: str,
) -> TeacherConfig:
    """Substitute provider defaults for untouched generic TeacherConfig sentinels."""

    if not isinstance(config, TeacherConfig):
        raise TeacherConfigError("config must be a TeacherConfig instance")
    updates: dict[str, Any] = {}
    if config.base_url == "https://api.openai.com/v1":
        updates["base_url"] = default_base_url
    if config.api_key_env == "OPENAI_API_KEY":
        updates["api_key_env"] = default_api_key_env
    if config.provider == "openai-compatible":
        updates["provider"] = default_provider
    if not updates:
        return config
    return replace(config, **updates)


def _decode_response_json(
    response: Any,
    *,
    request_hash_value: str,
    secrets: Sequence[str],
) -> Any:
    try:
        return response.json()
    except Exception:
        snippet = _redacted_body(response, secrets)
        message = redact_text(
            f"Teacher response was not valid JSON for request {request_hash_value}: "
            f"{snippet or '<empty body>'}",
            secrets,
        )
        raise TeacherResponseError(message) from None


class _BaseTeacher:
    """Shared async transport, cache, ledger, retry and batch machinery."""

    @classmethod
    def _normalize_config(cls, config: TeacherConfig) -> TeacherConfig:
        return config

    def __init__(
        self,
        config: TeacherConfig,
        *,
        ledger: Any = None,
        run_id: str | None = None,
        node_name: str | None = None,
        client: Any = None,
        sleep: Callable[[float], Any] | None = None,
        jitter: Callable[[], float] | None = None,
        environ: Mapping[str, str] | None = None,
        budget: Any = None,
        cache: Any = None,
    ) -> None:
        if not isinstance(config, TeacherConfig):
            raise TeacherConfigError("config must be a TeacherConfig instance")
        config = self._normalize_config(config)
        if cache is not None:
            if ledger is not None and cache is not ledger:
                raise TeacherConfigError(
                    "cache and ledger cannot both be provided unless they are the same object"
                )
            if ledger is None:
                ledger = cache
        if budget is not None:
            has_preflight = callable(getattr(budget, "require_preflight", None))
            has_record = callable(getattr(budget, "record_response", None)) or callable(
                getattr(budget, "record", None)
            )
            if not (has_preflight and has_record):
                raise TeacherConfigError("budget must be a TeacherBudgetGuard instance")
        self.config = config
        self.ledger = ledger
        self.run_id = run_id
        self.node_name = node_name
        self.budget = budget
        self._client = client
        self._owns_client = client is None
        self._sleep: Callable[[float], Any] = sleep if sleep is not None else asyncio.sleep
        self._jitter: Callable[[], float] = jitter if jitter is not None else random.random
        self._environ = environ

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(model={self.config.model!r}, "
            f"provider={self.config.provider!r}, base_url={self.config.base_url!r})"
        )

    @property
    def client(self) -> Any:
        """The underlying HTTP client, or ``None`` before lazy creation."""

        return self._client

    async def __aenter__(self) -> _BaseTeacher:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client only if this teacher created it."""

        if self._client is not None and self._owns_client:
            client = self._client
            self._client = None
            await client.aclose()

    async def close(self) -> None:
        """Alias for :meth:`aclose`."""

        await self.aclose()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import httpx
        except ImportError as exc:
            raise AdapterUnavailableError(
                f"{type(self).__name__} requires the optional 'httpx' dependency; "
                "install it with: pip install 'struaxis[http]'"
            ) from exc
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url.rstrip("/"),
            timeout=self.config.timeout,
            limits=httpx.Limits(
                max_connections=self.config.concurrency,
                max_keepalive_connections=self.config.concurrency,
            ),
        )
        self._owns_client = True
        return self._client

    def _read_api_key(self) -> str:
        environ = os.environ if self._environ is None else self._environ
        raw = environ.get(self.config.api_key_env)
        if not isinstance(raw, str) or not raw.strip():
            raise TeacherConfigError(
                f"API key environment variable {self.config.api_key_env!r} is missing or empty"
            )
        return raw.strip()

    @staticmethod
    def _coerce_request(
        messages_or_request: TeacherRequest | Sequence[Mapping[str, Any]],
        *,
        params: Mapping[str, Any] | None,
        request_id: str | None,
    ) -> TeacherRequest:
        if isinstance(messages_or_request, TeacherRequest):
            if params is not None or request_id is not None:
                raise _TeacherRequestError(
                    "params and request_id cannot be combined with a TeacherRequest; "
                    "set them on the TeacherRequest instead"
                )
            return messages_or_request
        if params is not None and not isinstance(params, Mapping):
            raise _TeacherRequestError("params must be a mapping")
        return TeacherRequest(
            messages=messages_or_request,
            params={} if params is None else params,
            request_id=request_id,
        )

    def _prepare(self, request: TeacherRequest) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        raw_messages = request.messages
        if (
            isinstance(raw_messages, (str, bytes, bytearray, Mapping))
            or not isinstance(raw_messages, Sequence)
            or len(raw_messages) == 0
        ):
            raise _TeacherRequestError("messages must be a non-empty sequence of message mappings")
        messages: list[dict[str, Any]] = []
        for index, message in enumerate(raw_messages):
            if not isinstance(message, Mapping):
                raise _TeacherRequestError(f"messages[{index}] must be a mapping")
            role = message.get("role")
            if not isinstance(role, str) or not role.strip():
                raise _TeacherRequestError(f"messages[{index}] must have a non-empty string 'role'")
            if "content" not in message:
                raise _TeacherRequestError(f"messages[{index}] must have a 'content' field")
            normalized = _normalize_json(message)
            if not isinstance(normalized, dict):
                raise _TeacherRequestError(f"messages[{index}] must be a mapping")
            messages.append(normalized)
        if not isinstance(request.params, Mapping):
            raise _TeacherRequestError("params must be a mapping")
        raw_params = _normalize_json(request.params)
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        merged = _normalize_json({**dict(self.config.default_params), **params})
        if not isinstance(merged, dict):
            merged = {}
        # The top-level model/messages fields are always authoritative.
        merged.pop("model", None)
        merged.pop("messages", None)
        return messages, merged

    def _build_url(self) -> str:
        raise NotImplementedError

    def _build_headers(self, api_key: str) -> dict[str, str]:
        raise NotImplementedError

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        merged_params: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _parse_success_response(
        self,
        response: Any,
        *,
        request_hash_value: str,
        secrets: Sequence[str],
    ) -> tuple[str, str, dict[str, int], str | None]:
        raise NotImplementedError

    async def complete(
        self,
        messages_or_request: TeacherRequest | Sequence[Mapping[str, Any]],
        *,
        params: Mapping[str, Any] | None = None,
        request_id: str | None = None,
    ) -> TeacherResponse:
        """Complete one chat request, using the response cache when available.

        Cache hits skip credential lookup, HTTP and budget accounting entirely:
        they add zero requests, tokens and spend to the configured budget guard.
        Uncached requests run the budget preflight once before credentials or
        HTTP are touched, and record the successful response once afterwards.
        """

        request = self._coerce_request(messages_or_request, params=params, request_id=request_id)
        messages, merged_params = self._prepare(request)
        hash_value = request_hash(
            messages,
            merged_params,
            model=self.config.model,
            base_url=self.config.base_url,
        )

        if self.ledger is not None:
            cached_entry = self.ledger.get_llm_response(hash_value)
            if cached_entry is not None:
                response = self._response_from_cache(
                    cached_entry,
                    request_id=request.request_id,
                    request_hash_value=hash_value,
                )
                self._record_usage(response, cached=True)
                return response

        if self.budget is not None:
            self.budget.require_preflight()
        api_key = self._read_api_key()
        secrets = (api_key,)
        client = self._ensure_client()
        headers = self._build_headers(api_key)
        payload = self._build_payload(messages, merged_params)
        http_response = await self._post_with_retries(
            client,
            url=self._build_url(),
            payload=payload,
            headers=headers,
            request_hash_value=hash_value,
            secrets=secrets,
        )
        content, model, usage, finish_reason = self._parse_success_response(
            http_response,
            request_hash_value=hash_value,
            secrets=secrets,
        )
        cost_usd = self._compute_cost(usage)
        response = TeacherResponse(
            request_id=request.request_id,
            content=content,
            model=model,
            usage=usage,
            cost_usd=cost_usd,
            request_hash=hash_value,
            cached=False,
            finish_reason=finish_reason,
            cached_tokens=usage.get("cached_tokens"),
            cache_creation_tokens=usage.get("cache_creation_tokens"),
        )
        if self.budget is not None:
            record_response = getattr(self.budget, "record_response", None)
            if callable(record_response):
                record_response(response)
            else:
                self.budget.record(
                    requests=1,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    cost_usd=cost_usd,
                )
        if self.ledger is not None:
            self.ledger.put_llm_response(
                hash_value,
                provider=self.config.provider,
                model=model,
                response={"content": content, "finish_reason": finish_reason, "usage": usage},
                usage=usage,
                cost_usd=cost_usd,
            )
        self._record_usage(response, cached=False)
        return response

    async def complete_many(
        self,
        requests: Iterable[TeacherRequest | Sequence[Mapping[str, Any]]],
        *,
        concurrency: int | None = None,
        return_exceptions: bool = False,
    ) -> list[TeacherResponse | Exception]:
        """Complete multiple requests with bounded concurrency, preserving order."""

        limit = self.config.concurrency if concurrency is None else concurrency
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise TeacherConfigError("concurrency must be an integer >= 1")
        items = list(requests)
        if not items:
            return []
        semaphore = asyncio.Semaphore(limit)

        async def run_one(item: TeacherRequest | Sequence[Mapping[str, Any]]) -> TeacherResponse:
            async with semaphore:
                return await self.complete(item)

        tasks: list[asyncio.Task[TeacherResponse]] = [
            asyncio.create_task(run_one(item)) for item in items
        ]
        try:
            if return_exceptions:
                gathered = await asyncio.gather(*tasks, return_exceptions=True)
                return cast("list[TeacherResponse | Exception]", list(gathered))
            pending: set[asyncio.Task[TeacherResponse]] = set(tasks)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                first_error = self._first_task_error(tasks, done)
                if first_error is not None:
                    await self._cancel_tasks(tasks)
                    raise first_error
            return [task.result() for task in tasks]
        except BaseException:
            await self._cancel_tasks(tasks)
            raise

    @staticmethod
    def _first_task_error(
        tasks: Sequence[asyncio.Task[TeacherResponse]],
        done: set[asyncio.Task[TeacherResponse]],
    ) -> BaseException | None:
        for task in tasks:
            if task not in done:
                continue
            if task.cancelled():
                return asyncio.CancelledError()
            error = task.exception()
            if error is not None:
                return error
        return None

    @staticmethod
    async def _cancel_tasks(tasks: Sequence[asyncio.Task[TeacherResponse]]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _post_with_retries(
        self,
        client: Any,
        *,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        request_hash_value: str,
        secrets: Sequence[str],
    ) -> Any:
        retryable_exceptions: tuple[type[BaseException], ...] = ()
        try:
            import httpx

            retryable_exceptions = (httpx.TimeoutException, httpx.TransportError)
        except ImportError:
            pass
        max_attempts = self.config.max_retries + 1
        for attempt in range(max_attempts):
            response: Any = None
            caught: BaseException | None = None
            try:
                response = await client.post(url, json=payload, headers=headers)
            except retryable_exceptions as exc:
                caught = exc
            if caught is not None:
                if attempt >= self.config.max_retries:
                    logger.error(
                        "teacher request failed attempt=%d/%d model=%s request_hash=%s "
                        "status=None",
                        attempt + 1,
                        max_attempts,
                        self.config.model,
                        request_hash_value,
                    )
                    message = redact_text(
                        f"Teacher request failed after {max_attempts} attempt(s) for model "
                        f"{self.config.model!r}: {type(caught).__name__}: {caught}",
                        secrets,
                    )
                    raise TeacherHTTPError(message, status_code=None) from caught
                delay = self._compute_retry_delay(attempt, response=None)
                logger.warning(
                    "teacher request retry attempt=%d/%d model=%s request_hash=%s "
                    "status=None delay=%.3f",
                    attempt + 1,
                    max_attempts,
                    self.config.model,
                    request_hash_value,
                    delay,
                )
                await self._sleep_async(delay)
                continue

            status = int(response.status_code)
            if 200 <= status < 300:
                return response
            snippet = _redacted_body(response, secrets)
            message = redact_text(
                f"Teacher API returned HTTP {status} for model {self.config.model!r} "
                f"(request {request_hash_value}): {snippet or '<empty body>'}",
                secrets,
            )
            retryable_status = status in (408, 425, 429) or status >= 500
            if not retryable_status or attempt >= self.config.max_retries:
                logger.error(
                    "teacher request failed attempt=%d/%d model=%s request_hash=%s status=%d",
                    attempt + 1,
                    max_attempts,
                    self.config.model,
                    request_hash_value,
                    status,
                )
                raise TeacherHTTPError(message, status_code=status)
            delay = self._compute_retry_delay(attempt, response=response)
            logger.warning(
                "teacher request retry attempt=%d/%d model=%s request_hash=%s status=%d delay=%.3f",
                attempt + 1,
                max_attempts,
                self.config.model,
                request_hash_value,
                status,
                delay,
            )
            await self._sleep_async(delay)
        raise TeacherHTTPError("Teacher request failed: retry loop exhausted", status_code=None)

    def _compute_retry_delay(self, attempt: int, *, response: Any) -> float:
        if response is not None:
            retry_after = _retry_after_seconds(response)
            if retry_after is not None:
                return retry_after
        base = min(
            self.config.backoff_max,
            self.config.backoff_base * float(2 ** min(attempt, 60)),
        )
        jitter_raw = self._jitter()
        try:
            jitter_value = float(jitter_raw)
        except (TypeError, ValueError):
            jitter_value = 0.0
        if not math.isfinite(jitter_value):
            jitter_value = 0.0
        jitter_value = min(1.0, max(0.0, jitter_value))
        return max(0.0, min(self.config.backoff_max, base * (1.0 + jitter_value)))

    async def _sleep_async(self, delay: float) -> None:
        result = self._sleep(delay)
        if inspect.isawaitable(result):
            await result

    def _compute_cost(self, usage: Mapping[str, int]) -> float:
        input_price = self.config.input_cost_per_million
        output_price = self.config.output_cost_per_million
        if input_price is None or output_price is None:
            return 0.0
        return (
            usage.get("prompt_tokens", 0) * input_price
            + usage.get("completion_tokens", 0) * output_price
        ) / 1_000_000

    def _response_from_cache(
        self,
        entry: Any,
        *,
        request_id: str | None,
        request_hash_value: str,
    ) -> TeacherResponse:
        entry_obj = entry
        if isinstance(entry_obj, str):
            try:
                entry_obj = json.loads(entry_obj)
            except (TypeError, ValueError):
                raise TeacherResponseError(
                    f"Cached teacher response for request {request_hash_value} is malformed"
                ) from None
        raw_response = _field(entry_obj, "response")
        if isinstance(raw_response, str):
            try:
                raw_response = json.loads(raw_response)
            except (TypeError, ValueError):
                raise TeacherResponseError(
                    f"Cached teacher response for request {request_hash_value} is malformed"
                ) from None
        if raw_response is None:
            raw_response = entry_obj
        if not isinstance(raw_response, Mapping):
            raise TeacherResponseError(
                f"Cached teacher response for request {request_hash_value} is malformed"
            )
        content = _field(raw_response, "content")
        if not isinstance(content, str):
            raise TeacherResponseError(
                f"Cached teacher response for request {request_hash_value} is missing content"
            )
        usage_raw = _field(raw_response, "usage")
        if usage_raw is None:
            usage_raw = _field(entry_obj, "usage")
        usage = _normalize_usage(usage_raw)
        cached_model = _field(entry_obj, "model")
        model = (
            cached_model if isinstance(cached_model, str) and cached_model else self.config.model
        )
        raw_finish = _field(raw_response, "finish_reason")
        finish_reason = raw_finish if isinstance(raw_finish, str) else None
        return TeacherResponse(
            request_id=request_id,
            content=content,
            model=model,
            usage=usage,
            cost_usd=0.0,
            request_hash=request_hash_value,
            cached=True,
            finish_reason=finish_reason,
            cached_tokens=usage.get("cached_tokens"),
            cache_creation_tokens=usage.get("cache_creation_tokens"),
        )

    def _record_usage(self, response: TeacherResponse, *, cached: bool) -> None:
        if self.ledger is None or self.run_id is None:
            return
        metadata: dict[str, Any] = {"request_hash": response.request_hash}
        for key in _CACHE_USAGE_KEYS:
            if key in response.usage:
                metadata[key] = response.usage[key]
        self.ledger.record_usage(
            self.run_id,
            provider=self.config.provider,
            model=response.model,
            prompt_tokens=0 if cached else response.usage["prompt_tokens"],
            completion_tokens=0 if cached else response.usage["completion_tokens"],
            cost_usd=0.0 if cached else response.cost_usd,
            node_name=self.node_name,
            cached=cached,
            metadata=metadata,
        )


class OpenAICompatibleTeacher(_BaseTeacher):
    """Async client for OpenAI-compatible ``chat/completions`` endpoints.

    Retry policy: retryable transport errors (``httpx.TimeoutException`` and
    ``httpx.TransportError``) and HTTP 408/425/429/5xx responses are retried up
    to ``config.max_retries`` times. A finite, non-negative numeric
    ``Retry-After`` header takes precedence over computed backoff: it is
    honored as given (not capped by ``backoff_max`` and not jittered).
    Otherwise the delay for attempt ``n`` (0-based) is
    ``min(backoff_max, backoff_base * 2**n) * (1 + jitter())``, capped at
    ``backoff_max``, where ``jitter()`` returns a value in ``[0, 1]``.
    Non-numeric ``Retry-After`` values (including HTTP dates) are ignored.
    """

    def _build_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _build_headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        merged_params: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            **merged_params,
            "model": self.config.model,
            "messages": messages,
        }

    def _parse_success_response(
        self,
        response: Any,
        *,
        request_hash_value: str,
        secrets: Sequence[str],
    ) -> tuple[str, str, dict[str, int], str | None]:
        try:
            data = response.json()
        except Exception:
            snippet = _redacted_body(response, secrets)
            message = redact_text(
                f"Teacher response was not valid JSON for request {request_hash_value}: "
                f"{snippet or '<empty body>'}",
                secrets,
            )
            raise TeacherResponseError(message) from None
        if not isinstance(data, Mapping):
            raise TeacherResponseError(
                f"Malformed teacher response for request {request_hash_value}: "
                "response JSON must be an object"
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise TeacherResponseError(
                f"Malformed teacher response for request {request_hash_value}: "
                "response must include a non-empty 'choices' list"
            )
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise TeacherResponseError(
                f"Malformed teacher response for request {request_hash_value}: "
                "first choice must be an object"
            )
        message_obj = choice.get("message")
        if not isinstance(message_obj, Mapping):
            raise TeacherResponseError(
                f"Malformed teacher response for request {request_hash_value}: "
                "first choice must include a 'message' object"
            )
        content = message_obj.get("content")
        if not isinstance(content, str):
            raise TeacherResponseError(
                f"Malformed teacher response for request {request_hash_value}: "
                "message 'content' must be a string"
            )
        raw_model = data.get("model")
        model = raw_model if isinstance(raw_model, str) and raw_model else self.config.model
        usage = _normalize_usage(data.get("usage"))
        raw_finish_reason = choice.get("finish_reason")
        finish_reason = raw_finish_reason if isinstance(raw_finish_reason, str) else None
        return content, model, usage, finish_reason
