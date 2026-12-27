"""S3-compatible object storage client using plain httpx and stdlib AWS SigV4."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from struaxis.adapters.object_store.base import (
    ObjectAuthError,
    ObjectInfo,
    ObjectNotFoundError,
    ObjectStoreConfigError,
    ObjectStoreError,
    ObjectStoreTimeoutError,
)
from struaxis.core.errors import AdapterUnavailableError
from struaxis.redaction import redact_text

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_MAX_ERROR_BODY_CHARS = 500
_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_BACKOFF_SECONDS = 30.0
_MIN_PART_SIZE = 5 * 1024 * 1024
_DEFAULT_MULTIPART_THRESHOLD = 8 * 1024 * 1024
_DEFAULT_PART_SIZE = 8 * 1024 * 1024
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def _load_httpx() -> Any:
    """Import httpx lazily so stdlib-only installs can import this module."""

    try:
        import httpx
    except ImportError as exc:
        raise AdapterUnavailableError(
            "The S3 object store adapter requires the optional 'httpx' package. "
            "Install it with: pip install 'struaxis[http]'"
        ) from exc
    return httpx


def uri_encode(value: str, *, encode_slash: bool = True) -> str:
    """URI-encode a string using AWS SigV4 rules.

    Only unreserved characters (``A-Z a-z 0-9 - _ . ~``) pass through; spaces
    become ``%20`` and all other bytes are UTF-8 percent-encoded with uppercase
    hexadecimal digits. Forward slashes are preserved only when
    ``encode_slash=False``.
    """

    safe = "-_.~" if encode_slash else "-_.~/"
    return quote(str(value), safe=safe, encoding="utf-8", errors="strict")


def canonical_query_string(
    params: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
) -> str:
    """Return the AWS canonical query string sorted by encoded key then value."""

    if params is None:
        return ""
    items = list(params.items()) if isinstance(params, Mapping) else list(params)
    encoded: list[tuple[str, str]] = []
    for key, value in items:
        if value is None:
            continue
        encoded.append((uri_encode(str(key)), uri_encode(str(value))))
    encoded.sort(key=lambda item: (item[0], item[1]))
    return "&".join(f"{key}={value}" for key, value in encoded)


def _utc_datetime(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise ValueError("now must be a datetime")
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def sigv4_headers(
    *,
    method: str,
    path: str,
    host: str,
    query: Mapping[str, Any] | Sequence[tuple[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
    payload_hash: str,
    region: str,
    access_key: str,
    secret_key: str,
    session_token: str | None = None,
    now: datetime,
    service: str = "s3",
) -> dict[str, str]:
    """Return lowercase request headers plus an AWS Signature Version 4 Authorization.

    ``path`` is the unencoded absolute path (``/`` preserved, all other reserved
    characters percent-encoded). ``headers`` may add extra headers to sign, such
    as ``range`` or ``date``. ``host``, ``x-amz-content-sha256``, ``x-amz-date``
    and, when supplied, ``x-amz-security-token`` are always signed and returned.
    """

    canonical_uri = uri_encode(path, encode_slash=False)
    canonical_query = canonical_query_string(query)
    canonical: dict[str, str] = {}
    if headers:
        for raw_name, raw_value in headers.items():
            name = str(raw_name).strip().lower()
            if not name:
                raise ValueError("header names must be non-empty")
            canonical[name] = " ".join(str(raw_value).strip().split())
    canonical["host"] = " ".join(str(host).strip().split())
    canonical["x-amz-content-sha256"] = str(payload_hash)
    amz_date = _utc_datetime(now).strftime("%Y%m%dT%H%M%SZ")
    canonical["x-amz-date"] = amz_date
    if session_token is not None:
        canonical["x-amz-security-token"] = " ".join(str(session_token).strip().split())

    names = sorted(canonical)
    signed_headers = ";".join(names)
    canonical_headers = "".join(f"{name}:{canonical[name]}\n" for name in names)
    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            str(payload_hash),
        ]
    )
    date_stamp = amz_date[:8]
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    def _sign(key: bytes, message: str) -> bytes:
        return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()

    signing_key = ("AWS4" + secret_key).encode("utf-8")
    for part in (date_stamp, region, service, "aws4_request"):
        signing_key = _sign(signing_key, part)
    signature = hmac.new(
        signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    authorization = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope},"
        f"SignedHeaders={signed_headers},Signature={signature}"
    )
    result = dict(canonical)
    result["authorization"] = authorization
    return result


def _validated_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty string")
    return cleaned


def _validate_endpoint(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("endpoint_url must be a string or None")
    text = value.strip()
    if not text:
        raise ValueError("endpoint_url must be a non-empty URL")
    if any(char.isspace() for char in text):
        raise ValueError("endpoint_url must not contain whitespace")
    try:
        parts = urlsplit(text)
        _ = parts.port
    except ValueError:
        raise ValueError("endpoint_url must be a valid http(s) URL") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("endpoint_url must be a valid http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("endpoint_url must not embed credentials")
    if parts.query or parts.fragment:
        raise ValueError("endpoint_url must not include a query or fragment")
    return text.rstrip("/")


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _clean_content_type(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("content_type must be a non-empty string or None")
    if "\r" in value or "\n" in value:
        raise ValueError("content_type must not contain newline characters")
    return value.strip()


def _validate_prefix(prefix: object) -> str:
    if not isinstance(prefix, str):
        raise ValueError("prefix must be a string")
    normalized = prefix.strip("/")
    if any(segment in (".", "..") for segment in normalized.split("/") if normalized):
        raise ValueError("prefix must not contain '.' or '..' path segments")
    return normalized


@dataclass(frozen=True)
class S3Config:
    """Configuration for an S3-compatible object store.

    Credentials are never stored here: the three ``*_env`` fields name the
    environment variables read at request time. ``endpoint_url`` defaults to the
    regional AWS endpoint derived from ``region`` and may be set explicitly for
    S3-compatible providers. ``path_style=True`` addresses ``endpoint/bucket/key``
    (MinIO/R2 friendly); ``path_style=False`` uses virtual-host addressing.
    """

    bucket: str
    endpoint_url: str | None = None
    region: str = "us-east-1"
    access_key_env: str = "AWS_ACCESS_KEY_ID"
    secret_key_env: str = "AWS_SECRET_ACCESS_KEY"
    session_token_env: str = "AWS_SESSION_TOKEN"
    prefix: str = ""
    path_style: bool = True
    timeout: float = 60.0
    now: Callable[[], datetime] | None = None
    multipart_threshold: int = _DEFAULT_MULTIPART_THRESHOLD
    part_size: int = _DEFAULT_PART_SIZE

    def __post_init__(self) -> None:
        bucket = _validated_text(self.bucket, "bucket")
        if "/" in bucket or any(char.isspace() for char in bucket):
            raise ValueError("bucket must not contain '/' or whitespace")
        region = _validated_text(self.region, "region")
        if any(char.isspace() for char in region):
            raise ValueError("region must not contain whitespace")

        endpoint = self.endpoint_url
        if endpoint is None:
            endpoint = f"https://s3.{region}.amazonaws.com"
        endpoint = _validate_endpoint(endpoint)

        access_key_env = _validated_text(self.access_key_env, "access_key_env")
        secret_key_env = _validated_text(self.secret_key_env, "secret_key_env")
        session_token_env = _validated_text(self.session_token_env, "session_token_env")
        prefix = _validate_prefix(self.prefix)
        if not isinstance(self.path_style, bool):
            raise ValueError("path_style must be a bool")
        timeout = _validate_positive_float(self.timeout, "timeout")
        if self.now is not None and not callable(self.now):
            raise ValueError("now must be callable or None")
        threshold = _validate_positive_int(self.multipart_threshold, "multipart_threshold")
        size = _validate_positive_int(self.part_size, "part_size")
        if size < _MIN_PART_SIZE:
            raise ValueError("part_size must be at least 5 MiB (5242880 bytes)")

        object.__setattr__(self, "bucket", bucket)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "endpoint_url", endpoint)
        object.__setattr__(self, "access_key_env", access_key_env)
        object.__setattr__(self, "secret_key_env", secret_key_env)
        object.__setattr__(self, "session_token_env", session_token_env)
        object.__setattr__(self, "prefix", prefix)
        object.__setattr__(self, "timeout", timeout)
        object.__setattr__(self, "multipart_threshold", threshold)
        object.__setattr__(self, "part_size", size)

    def __repr__(self) -> str:
        return (
            f"S3Config(bucket={self.bucket!r}, region={self.region!r}, "
            f"endpoint_url={self.endpoint_url!r}, "
            f"access_key_env={self.access_key_env!r}, "
            f"secret_key_env={self.secret_key_env!r}, "
            f"session_token_env={self.session_token_env!r}, "
            f"prefix={self.prefix!r}, path_style={self.path_style!r}, "
            f"timeout={self.timeout!r}, "
            f"multipart_threshold={self.multipart_threshold!r}, "
            f"part_size={self.part_size!r})"
        )


def _clean_key(key: object) -> str:
    if not isinstance(key, str):
        raise ValueError("key must be a non-empty string")
    cleaned = key.lstrip("/")
    if not cleaned.strip():
        raise ValueError("key must be a non-empty string")
    if any(segment in (".", "..") for segment in cleaned.split("/")):
        raise ValueError("key must not contain '.' or '..' path segments")
    return cleaned


def _join_list_prefix(configured: str, prefix: str) -> str:
    if not isinstance(prefix, str):
        raise ValueError("prefix must be a string")
    relative = prefix.lstrip("/")
    if configured:
        return f"{configured}/{relative}" if relative else f"{configured}/"
    return relative


def _normalize_etag(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1]
    return cleaned or None


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_child_text(element: ET.Element, name: str) -> str | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child.text
    return None


def _find_descendant_text(element: ET.Element, name: str) -> str | None:
    for node in element.iter():
        if _local_name(node.tag) == name:
            return node.text
    return None


def _response_text(response: Any) -> str:
    try:
        text = response.text
    except Exception:
        text = ""
    if isinstance(text, bytes):
        return text.decode("utf-8", errors="replace")
    if isinstance(text, str):
        return text
    return "" if text is None else str(text)


def _response_bytes(response: Any) -> bytes:
    try:
        content = response.content
    except Exception:
        content = None
    if isinstance(content, (bytes, bytearray, memoryview)):
        return bytes(content)
    return _response_text(response).encode("utf-8")


def _collapse_text(text: str, limit: int = _MAX_ERROR_BODY_CHARS) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "..."
    return collapsed


def _parse_error_payload(response: Any, secrets: Sequence[str]) -> tuple[str | None, str]:
    body_bytes = _response_bytes(response)
    if not body_bytes.strip():
        return None, ""
    root: ET.Element | None = None
    parse_failed = False
    try:
        root = ET.fromstring(body_bytes)
    except ET.ParseError:
        parse_failed = True
    if not parse_failed and root is not None:
        raw_code = _find_descendant_text(root, "Code")
        raw_message = _find_descendant_text(root, "Message")
        code_text = (
            raw_code.strip()
            if isinstance(raw_code, str) and raw_code.strip()
            else None
        )
        message_text = raw_message.strip() if isinstance(raw_message, str) else ""
        if code_text is not None or message_text:
            code = redact_text(code_text, secrets) if code_text is not None else None
            detail = _collapse_text(redact_text(message_text, secrets))
            return code, detail
    text = _response_text(response).strip()
    return None, _collapse_text(redact_text(text, secrets))


class S3ObjectStore:
    """S3-compatible object store over REST with stdlib AWS SigV4 signing.

    Credentials are read from the configured environment variables on each
    request and are never stored on the instance. An injected ``httpx.Client``
    (or compatible object) is never closed by :meth:`close`; a lazily created
    client is owned and closed.
    """

    def __init__(
        self,
        config: S3Config,
        client: Any = None,
        sleep: Callable[[float], None] | None = None,
        *,
        max_retries: int = 0,
        max_pages: int = 1000,
        multipart_threshold: int | None = None,
        part_size: int | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(config, S3Config):
            raise ValueError("config must be an S3Config instance")
        if client is not None and not callable(getattr(client, "request", None)):
            raise ValueError("client must expose a callable request() method")
        if environ is not None:
            if not isinstance(environ, Mapping):
                raise ValueError("environ must be a mapping of strings or None")
            for key, value in environ.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError("environ must map string names to string values")
        if sleep is not None and not callable(sleep):
            raise ValueError("sleep must be callable or None")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be an integer >= 0")
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("max_pages must be a positive integer")
        threshold = _validate_positive_int(
            config.multipart_threshold if multipart_threshold is None else multipart_threshold,
            "multipart_threshold",
        )
        size = _validate_positive_int(
            config.part_size if part_size is None else part_size, "part_size"
        )
        if size < _MIN_PART_SIZE:
            raise ValueError("part_size must be at least 5 MiB (5242880 bytes)")

        self.config = config
        self.multipart_threshold = threshold
        self.part_size = size
        self._client = client
        self._owns_client = False
        self._environ = environ
        self._sleep = sleep
        self._max_retries = max_retries
        self._max_pages = max_pages

    def __repr__(self) -> str:
        config = self.config
        return (
            f"S3ObjectStore(bucket={config.bucket!r}, region={config.region!r}, "
            f"endpoint_url={config.endpoint_url!r}, prefix={config.prefix!r}, "
            f"access_key_env={config.access_key_env!r}, "
            f"secret_key_env={config.secret_key_env!r}, "
            f"session_token_env={config.session_token_env!r}, "
            f"multipart_threshold={self.multipart_threshold!r}, "
            f"part_size={self.part_size!r})"
        )

    @property
    def client(self) -> Any:
        """The underlying HTTP client, or ``None`` before lazy creation."""

        return self._client

    def __enter__(self) -> S3ObjectStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client only when this store created it."""

        if not self._owns_client or self._client is None:
            return
        client = self._client
        self._client = None
        self._owns_client = False
        client.close()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        httpx_mod = _load_httpx()
        self._client = httpx_mod.Client(timeout=self.config.timeout)
        self._owns_client = True
        return self._client

    def _read_credentials(self) -> tuple[str, str, str | None]:
        environ = os.environ if self._environ is None else self._environ
        access = environ.get(self.config.access_key_env)
        if not isinstance(access, str) or not access.strip():
            raise ObjectStoreConfigError(
                f"Missing S3 credential environment variable {self.config.access_key_env!r}"
            )
        secret = environ.get(self.config.secret_key_env)
        if not isinstance(secret, str) or not secret.strip():
            raise ObjectStoreConfigError(
                f"Missing S3 credential environment variable {self.config.secret_key_env!r}"
            )
        token = environ.get(self.config.session_token_env)
        session_token = token.strip() if isinstance(token, str) and token.strip() else None
        return access.strip(), secret.strip(), session_token

    def _now(self) -> datetime:
        now_fn = self.config.now
        if now_fn is None:
            return datetime.now(UTC)
        value = now_fn()
        if not isinstance(value, datetime):
            raise ValueError("config.now must return a datetime")
        return value

    def _build_target(self, full_key: str | None) -> tuple[str, str, str]:
        config = self.config
        parts = urlsplit(config.endpoint_url or "")
        scheme = parts.scheme
        hostname = parts.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        port = parts.port
        host = hostname if port is None else f"{hostname}:{port}"
        base_path = parts.path.rstrip("/")
        if config.path_style:
            raw_path = f"{base_path}/{config.bucket}"
            if full_key is not None:
                raw_path += f"/{full_key}"
        else:
            host = f"{config.bucket}.{host}"
            raw_path = base_path
            if full_key is not None:
                raw_path += f"/{full_key}"
            if not raw_path:
                raw_path = "/"
        if not raw_path.startswith("/"):
            raw_path = "/" + raw_path
        canonical_path = uri_encode(raw_path, encode_slash=False)
        return f"{scheme}://{host}{canonical_path}", host, raw_path

    @staticmethod
    def _secret_values(
        access_key: str,
        secret_key: str,
        session_token: str | None,
        signature: str,
    ) -> tuple[str, ...]:
        values = [access_key, secret_key, signature]
        if session_token:
            values.append(session_token)
        return tuple(value for value in values if value)

    @staticmethod
    def _httpx_types() -> tuple[Any, Any] | None:
        try:
            import httpx
        except ImportError:
            return None
        return httpx.TimeoutException, httpx.HTTPError

    def _is_timeout_exception(self, exc: BaseException) -> bool:
        types = self._httpx_types()
        return types is not None and isinstance(exc, types[0])

    def _is_http_exception(self, exc: BaseException) -> bool:
        types = self._httpx_types()
        return types is not None and isinstance(exc, types[1])

    @staticmethod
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

    def _sleep_for_retry(self, attempt: int, response: Any = None) -> None:
        retry_after = self._retry_after_seconds(response) if response is not None else None
        if retry_after is not None:
            delay = retry_after
        else:
            delay = min(_MAX_BACKOFF_SECONDS, 0.5 * (2 ** min(attempt, 20)))
        sleep_fn = self._sleep if self._sleep is not None else time.sleep
        sleep_fn(delay)

    def _available_secrets(self) -> tuple[str, ...]:
        try:
            environ = os.environ if self._environ is None else self._environ
            values: list[str] = []
            for name in (
                self.config.access_key_env,
                self.config.secret_key_env,
                self.config.session_token_env,
            ):
                raw = environ.get(name)
                if isinstance(raw, str) and raw.strip():
                    values.append(raw.strip())
            return tuple(values)
        except Exception:
            return ()

    def _prepare_signed_request(
        self,
        method: str,
        *,
        full_key: str | None,
        query: Sequence[tuple[str, str]] | None,
        body: bytes | None,
        content_type: str | None,
        extra_headers: Mapping[str, str] | None,
        access_key: str,
        secret_key: str,
        session_token: str | None,
    ) -> tuple[str, dict[str, str], bytes, tuple[str, ...]]:
        url, host, raw_path = self._build_target(full_key)
        canonical_query = canonical_query_string(query)
        if canonical_query:
            url = f"{url}?{canonical_query}"
        payload = b"" if body is None else body
        payload_hash = hashlib.sha256(payload).hexdigest()
        now = self._now()
        signed = sigv4_headers(
            method=method,
            path=raw_path,
            host=host,
            query=query,
            headers=extra_headers,
            payload_hash=payload_hash,
            region=self.config.region,
            access_key=access_key,
            secret_key=secret_key,
            session_token=session_token,
            now=now,
        )
        signature = signed["authorization"].rsplit("Signature=", 1)[-1]
        secrets = self._secret_values(access_key, secret_key, session_token, signature)
        request_headers = dict(signed)
        if content_type is not None:
            request_headers["content-type"] = content_type
        if body is not None:
            request_headers["content-length"] = str(len(payload))
        return url, request_headers, payload, secrets

    def _error_for_response(
        self,
        method: str,
        target_label: str,
        response: Any,
        secrets: Sequence[str],
    ) -> ObjectStoreError:
        status = int(getattr(response, "status_code", 0))
        code, detail = _parse_error_payload(response, secrets)
        message = f"S3 request failed with HTTP {status} for {method} {target_label}"
        if code:
            message += f": {code}"
        if detail:
            message += f": {detail}"
        if status == 404:
            return ObjectNotFoundError(message, status, code, secrets=secrets)
        if status == 403:
            return ObjectAuthError(message, status, code, secrets=secrets)
        return ObjectStoreError(message, status, code, secrets=secrets)

    def _request(
        self,
        method: str,
        *,
        full_key: str | None,
        target_label: str,
        query: Sequence[tuple[str, str]] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Any:
        client = self._ensure_client()
        access_key, secret_key, session_token = self._read_credentials()

        attempt = 0
        while True:
            url, request_headers, payload, secrets = self._prepare_signed_request(
                method,
                full_key=full_key,
                query=query,
                body=body,
                content_type=content_type,
                extra_headers=extra_headers,
                access_key=access_key,
                secret_key=secret_key,
                session_token=session_token,
            )
            request_kwargs: dict[str, Any] = {
                "headers": request_headers,
                "timeout": self.config.timeout,
            }
            if body is not None:
                request_kwargs["content"] = payload

            response: Any = None
            caught: BaseException | None = None
            try:
                response = client.request(method, url, **request_kwargs)
            except Exception as exc:
                caught = exc
            if caught is not None:
                error_name = type(caught).__name__
                if self._is_timeout_exception(caught) or self._is_http_exception(caught):
                    if attempt < self._max_retries:
                        self._sleep_for_retry(attempt)
                        attempt += 1
                        continue
                    message = redact_text(
                        f"S3 request failed for {method} {target_label}: "
                        f"{error_name}: {caught}",
                        secrets,
                    )
                    if self._is_timeout_exception(caught):
                        raise ObjectStoreTimeoutError(
                            message, status_code=None, code=None, secrets=secrets
                        )
                    raise ObjectStoreError(
                        message, status_code=None, code=None, secrets=secrets
                    )
                raise caught

            status = int(getattr(response, "status_code", 0))
            if 200 <= status < 300:
                return response
            if status in _RETRYABLE_STATUSES and attempt < self._max_retries:
                self._sleep_for_retry(attempt, response)
                attempt += 1
                continue
            raise self._error_for_response(method, target_label, response, secrets)

    def _full_key(self, cleaned_key: str) -> str:
        if self.config.prefix:
            return f"{self.config.prefix}/{cleaned_key}"
        return cleaned_key

    def _object_target(self, full_key: str) -> str:
        return f"s3://{self.config.bucket}/{full_key}"

    def put_bytes(
        self,
        key: str,
        data: bytes | bytearray | memoryview,
        content_type: str | None = None,
    ) -> None:
        """Store ``data`` at ``key``, optionally with a Content-Type header."""

        cleaned = _clean_key(key)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like (bytes, bytearray or memoryview)")
        body = bytes(data)
        content_type = _clean_content_type(content_type)
        full_key = self._full_key(cleaned)
        self._request(
            "PUT",
            full_key=full_key,
            target_label=self._object_target(full_key),
            body=body,
            content_type=content_type,
        )

    @staticmethod
    def _parse_upload_id(response: Any) -> str:
        status = getattr(response, "status_code", None)
        body = _response_bytes(response)
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            raise ObjectStoreError(
                "S3 CreateMultipartUpload response was not valid XML", status_code=status
            ) from None
        upload_id = _find_descendant_text(root, "UploadId")
        if not isinstance(upload_id, str) or not upload_id.strip():
            raise ObjectStoreError(
                "S3 CreateMultipartUpload response is missing UploadId", status_code=status
            )
        return upload_id.strip()

    @staticmethod
    def _upload_part_etag(response: Any) -> str:
        headers = getattr(response, "headers", {})
        raw: Any = None
        for name in ("etag", "ETag"):
            try:
                candidate = headers.get(name)
            except Exception:
                candidate = None
            if candidate is not None:
                raw = candidate
                break
        if not isinstance(raw, str) or not raw.strip():
            raise ObjectStoreError(
                "S3 UploadPart response is missing ETag",
                status_code=getattr(response, "status_code", None),
            )
        etag = raw.strip()
        if not (len(etag) >= 2 and etag.startswith('"') and etag.endswith('"')):
            etag = f'"{etag}"'
        return etag

    @staticmethod
    def _complete_multipart_xml(parts: Sequence[tuple[int, str]]) -> bytes:
        root = ET.Element("CompleteMultipartUpload")
        for part_number, etag in parts:
            part = ET.SubElement(root, "Part")
            ET.SubElement(part, "PartNumber").text = str(part_number)
            ET.SubElement(part, "ETag").text = etag
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    def put_file(
        self,
        key: str,
        path: str | os.PathLike[str],
        *,
        content_type: str | None = None,
    ) -> None:
        """Store a local file at ``key`` using single PUT or multipart upload.

        Files smaller than ``multipart_threshold`` are read whole and sent with
        one PUT. Larger files are uploaded in ``part_size`` chunks through the
        S3 multipart API without loading the entire file into memory.
        """

        cleaned = _clean_key(key)
        content_type = _clean_content_type(content_type)
        source = Path(path)
        size = source.stat().st_size
        if size < self.multipart_threshold:
            data = source.read_bytes()
            self.put_bytes(cleaned, data, content_type=content_type)
            return

        full_key = self._full_key(cleaned)
        target_label = self._object_target(full_key)
        create_response = self._request(
            "POST",
            full_key=full_key,
            target_label=target_label,
            query=[("uploads", "")],
            content_type=content_type,
        )
        upload_id = self._parse_upload_id(create_response)
        parts: list[tuple[int, str]] = []
        try:
            with source.open("rb") as handle:
                part_number = 1
                while True:
                    chunk = handle.read(self.part_size)
                    if not chunk:
                        break
                    part_response = self._request(
                        "PUT",
                        full_key=full_key,
                        target_label=target_label,
                        query=[
                            ("partNumber", str(part_number)),
                            ("uploadId", upload_id),
                        ],
                        body=chunk,
                    )
                    etag = self._upload_part_etag(part_response)
                    parts.append((part_number, etag))
                    part_number += 1
            if not parts:
                raise ObjectStoreError(
                    "S3 multipart upload requires at least one part", status_code=None
                )
            complete_body = self._complete_multipart_xml(parts)
            complete_response = self._request(
                "POST",
                full_key=full_key,
                target_label=target_label,
                query=[("uploadId", upload_id)],
                body=complete_body,
                content_type="application/xml",
            )
            self._raise_embedded_complete_error(complete_response)
        except BaseException:
            with suppress(Exception):
                self._request(
                    "DELETE",
                    full_key=full_key,
                    target_label=target_label,
                    query=[("uploadId", upload_id)],
                )
            raise

    def _raise_embedded_complete_error(self, response: Any) -> None:
        body = _response_bytes(response)
        if not body.strip():
            return
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return
        if _local_name(root.tag) != "Error":
            return
        status = getattr(response, "status_code", None)
        secrets = self._available_secrets()
        code, detail = _parse_error_payload(response, secrets)
        message = "S3 CompleteMultipartUpload failed"
        if code:
            message += f": {code}"
        if detail:
            message += f": {detail}"
        raise ObjectStoreError(message, status, code, secrets=secrets)

    def get_bytes(self, key: str) -> bytes:
        """Return the object bytes at ``key``."""

        cleaned = _clean_key(key)
        full_key = self._full_key(cleaned)
        response = self._request(
            "GET",
            full_key=full_key,
            target_label=self._object_target(full_key),
        )
        content = getattr(response, "content", b"")
        if isinstance(content, (bytes, bytearray, memoryview)):
            return bytes(content)
        if isinstance(content, str):
            return content.encode("utf-8")
        return b""

    def get_range(self, key: str, start: int, end: int) -> bytes:
        """Return inclusive byte range ``start..end`` of the object at ``key``.

        Sends a signed ``Range: bytes=start-end`` request and verifies the
        response is ``206 Partial Content`` with a matching ``Content-Range``
        header and body length.
        """

        cleaned = _clean_key(key)
        for name, value in (("start", start), ("end", end)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if end < start:
            raise ValueError("end must be greater than or equal to start")
        full_key = self._full_key(cleaned)
        target_label = self._object_target(full_key)
        response = self._request(
            "GET",
            full_key=full_key,
            target_label=target_label,
            extra_headers={"range": f"bytes={start}-{end}"},
        )
        status = int(getattr(response, "status_code", 0))
        secrets = self._available_secrets()
        if status != 206:
            raise ObjectStoreError(
                f"S3 range request for {target_label} returned HTTP {status}, "
                "expected 206 Partial Content",
                status_code=status,
                secrets=secrets,
            )
        headers = getattr(response, "headers", {})
        raw_range: Any = None
        for name in ("content-range", "Content-Range"):
            try:
                candidate = headers.get(name)
            except Exception:
                candidate = None
            if candidate is not None:
                raw_range = candidate
                break
        if not isinstance(raw_range, str):
            raise ObjectStoreError(
                f"S3 range response for {target_label} is missing Content-Range",
                status_code=status,
                secrets=secrets,
            )
        match = _CONTENT_RANGE_RE.match(raw_range.strip())
        if match is None:
            raise ObjectStoreError(
                f"S3 range response for {target_label} has an invalid Content-Range header",
                status_code=status,
                secrets=secrets,
            )
        resp_start = int(match.group(1))
        resp_end = int(match.group(2))
        total_text = match.group(3)
        if resp_start != start or resp_end < resp_start or resp_end > end:
            raise ObjectStoreError(
                f"S3 range response for {target_label} returned bytes "
                f"{resp_start}-{resp_end}, requested {start}-{end}",
                status_code=status,
                secrets=secrets,
            )
        if total_text != "*":
            total = int(total_text)
            if resp_end >= total or start >= total:
                raise ObjectStoreError(
                    f"S3 range response for {target_label} is outside the object size",
                    status_code=status,
                    secrets=secrets,
                )
        content = getattr(response, "content", b"")
        if isinstance(content, str):
            content_bytes = content.encode("utf-8")
        elif isinstance(content, (bytes, bytearray, memoryview)):
            content_bytes = bytes(content)
        else:
            content_bytes = b""
        expected_length = resp_end - resp_start + 1
        if len(content_bytes) != expected_length:
            raise ObjectStoreError(
                f"S3 range response for {target_label} returned {len(content_bytes)} bytes, "
                f"Content-Range describes {expected_length}",
                status_code=status,
                secrets=secrets,
            )
        return content_bytes

    @contextmanager
    def _stream_request(
        self,
        method: str,
        *,
        full_key: str | None,
        target_label: str,
        extra_headers: Mapping[str, str] | None = None,
    ) -> Iterator[tuple[Any, tuple[str, ...]]]:
        client = self._ensure_client()
        stream_fn = getattr(client, "stream", None)
        if not callable(stream_fn):
            fallback_response = self._request(
                method,
                full_key=full_key,
                target_label=target_label,
                extra_headers=extra_headers,
            )
            yield fallback_response, self._available_secrets()
            return
        access_key, secret_key, session_token = self._read_credentials()
        attempt = 0
        while True:
            url, request_headers, _, secrets = self._prepare_signed_request(
                method,
                full_key=full_key,
                query=None,
                body=None,
                content_type=None,
                extra_headers=extra_headers,
                access_key=access_key,
                secret_key=secret_key,
                session_token=session_token,
            )
            caught: BaseException | None = None
            stack = ExitStack()
            response: Any = None
            try:
                stream_result = stream_fn(
                    method,
                    url,
                    headers=request_headers,
                    timeout=self.config.timeout,
                )
                if hasattr(stream_result, "__enter__"):
                    response = stack.enter_context(stream_result)
                else:
                    response = stream_result
            except Exception as exc:
                caught = exc
            if caught is not None:
                stack.close()
                error_name = type(caught).__name__
                if self._is_timeout_exception(caught) or self._is_http_exception(caught):
                    if attempt < self._max_retries:
                        self._sleep_for_retry(attempt)
                        attempt += 1
                        continue
                    message = redact_text(
                        f"S3 request failed for {method} {target_label}: "
                        f"{error_name}: {caught}",
                        secrets,
                    )
                    if self._is_timeout_exception(caught):
                        raise ObjectStoreTimeoutError(
                            message, status_code=None, code=None, secrets=secrets
                        )
                    raise ObjectStoreError(message, status_code=None, code=None, secrets=secrets)
                raise caught
            status = int(getattr(response, "status_code", 0))
            if 200 <= status < 300:
                try:
                    yield response, secrets
                finally:
                    stack.close()
                return
            if status in _RETRYABLE_STATUSES and attempt < self._max_retries:
                stack.close()
                self._sleep_for_retry(attempt, response)
                attempt += 1
                continue
            try:
                read_method = getattr(response, "read", None)
                if callable(read_method):
                    read_method()
                error = self._error_for_response(method, target_label, response, secrets)
            finally:
                stack.close()
            raise error

    @staticmethod
    def _iter_response_chunks(response: Any) -> Iterator[bytes]:
        iter_bytes = getattr(response, "iter_bytes", None)
        if callable(iter_bytes):
            for chunk in iter_bytes():
                if isinstance(chunk, str):
                    yield chunk.encode("utf-8")
                elif isinstance(chunk, (bytes, bytearray, memoryview)):
                    yield bytes(chunk)
            return
        content: Any = None
        try:
            content = response.content
        except Exception:
            content = None
        if isinstance(content, (bytes, bytearray, memoryview)):
            yield bytes(content)
            return
        if isinstance(content, str):
            yield content.encode("utf-8")
            return
        read_method = getattr(response, "read", None)
        if callable(read_method):
            data = read_method()
            if isinstance(data, (bytes, bytearray, memoryview)):
                yield bytes(data)
            elif isinstance(data, str):
                yield data.encode("utf-8")

    def _write_atomic(self, target: Path, chunks: Iterator[bytes]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        temp_path: Path | None = Path(temp_name)
        closed = False
        try:
            with os.fdopen(fd, "wb") as handle:
                closed = True
                for chunk in chunks:
                    if chunk:
                        handle.write(chunk)
            assert temp_path is not None
            os.replace(temp_path, target)
            temp_path = None
        finally:
            if not closed:
                with suppress(OSError):
                    os.close(fd)
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink()

    def get_file(self, key: str, path: str | os.PathLike[str]) -> None:
        """Download the object at ``key`` to ``path``, creating parent directories.

        Uses a streaming response when the HTTP client exposes ``stream()`` and
        writes to a temporary file in the destination directory before atomically
        replacing ``path``. Clients without ``stream()`` fall back to the
        whole-bytes request path.
        """

        cleaned = _clean_key(key)
        full_key = self._full_key(cleaned)
        target = Path(path)
        client = self._ensure_client()
        if not callable(getattr(client, "stream", None)):
            data = self.get_bytes(cleaned)
            self._write_atomic(target, iter([data]))
            return
        target_label = self._object_target(full_key)
        with self._stream_request(
            "GET", full_key=full_key, target_label=target_label
        ) as (response, secrets):
            def chunks() -> Iterator[bytes]:
                try:
                    yield from self._iter_response_chunks(response)
                except Exception as exc:
                    if self._is_timeout_exception(exc) or self._is_http_exception(exc):
                        message = redact_text(
                            f"S3 request failed for GET {target_label}: "
                            f"{type(exc).__name__}: {exc}",
                            secrets,
                        )
                        if self._is_timeout_exception(exc):
                            raise ObjectStoreTimeoutError(
                                message, status_code=None, code=None, secrets=secrets
                            ) from None
                        raise ObjectStoreError(
                            message, status_code=None, code=None, secrets=secrets
                        ) from None
                    raise
            self._write_atomic(target, chunks())

    def head(self, key: str) -> ObjectInfo:
        """Return object metadata; raises ``ObjectNotFoundError`` when absent."""

        cleaned = _clean_key(key)
        full_key = self._full_key(cleaned)
        response = self._request(
            "HEAD",
            full_key=full_key,
            target_label=self._object_target(full_key),
        )
        headers = getattr(response, "headers", {})
        raw_length = headers.get("content-length")
        size = -1
        if raw_length is not None:
            try:
                size = int(str(raw_length).strip())
            except (TypeError, ValueError):
                size = -1
        if raw_length is None or size < 0:
            status = getattr(response, "status_code", None)
            reason = "missing" if raw_length is None else "invalid"
            raise ObjectStoreError(
                f"S3 HEAD response for {full_key!r} has a {reason} Content-Length",
                status_code=status,
            )
        raw_etag = headers.get("etag")
        raw_modified = headers.get("last-modified")
        last_modified = (
            raw_modified.strip()
            if isinstance(raw_modified, str) and raw_modified.strip()
            else None
        )
        return ObjectInfo(
            key=full_key,
            size=size,
            etag=_normalize_etag(raw_etag),
            last_modified=last_modified,
        )

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists; only 404 is treated as absent."""

        try:
            self.head(key)
        except ObjectNotFoundError:
            return False
        return True

    def delete(self, key: str) -> None:
        """Delete the object at ``key``."""

        cleaned = _clean_key(key)
        full_key = self._full_key(cleaned)
        self._request(
            "DELETE",
            full_key=full_key,
            target_label=self._object_target(full_key),
        )

    @staticmethod
    def _parse_list_response(response: Any) -> tuple[list[ObjectInfo], bool, str | None]:
        status = getattr(response, "status_code", None)
        body = _response_bytes(response)
        root: ET.Element | None = None
        parse_failed = False
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            parse_failed = True
        if parse_failed or root is None:
            raise ObjectStoreError(
                "S3 ListObjectsV2 response was not valid XML", status_code=status
            )
        if _local_name(root.tag) != "ListBucketResult":
            raise ObjectStoreError(
                "S3 ListObjectsV2 response root must be ListBucketResult",
                status_code=status,
            )

        objects: list[ObjectInfo] = []
        is_truncated = False
        next_token: str | None = None
        for child in root:
            child_name = _local_name(child.tag)
            if child_name == "IsTruncated":
                is_truncated = (child.text or "").strip().lower() == "true"
            elif child_name == "NextContinuationToken":
                token_text = (child.text or "").strip()
                next_token = token_text or None
            elif child_name == "Contents":
                key = _find_child_text(child, "Key")
                if not isinstance(key, str) or not key.strip():
                    raise ObjectStoreError(
                        "S3 ListObjectsV2 Contents entry is missing a Key",
                        status_code=status,
                    )
                raw_size = _find_child_text(child, "Size")
                if raw_size is None:
                    raise ObjectStoreError(
                        "S3 ListObjectsV2 Contents entry is missing a Size",
                        status_code=status,
                    )
                try:
                    size = int(raw_size.strip())
                except (TypeError, ValueError):
                    size = -1
                if size < 0:
                    raise ObjectStoreError(
                        "S3 ListObjectsV2 Contents entry has an invalid Size",
                        status_code=status,
                    )
                raw_modified = _find_child_text(child, "LastModified")
                last_modified = (
                    raw_modified.strip()
                    if isinstance(raw_modified, str) and raw_modified.strip()
                    else None
                )
                raw_etag = _find_child_text(child, "ETag")
                objects.append(
                    ObjectInfo(
                        key=key,
                        size=size,
                        etag=_normalize_etag(raw_etag),
                        last_modified=last_modified,
                    )
                )
        return objects, is_truncated, next_token

    def list(self, prefix: str = "") -> list[ObjectInfo]:
        """List objects under ``prefix`` using ListObjectsV2 with pagination guards."""

        full_prefix = _join_list_prefix(self.config.prefix, prefix)
        target_label = f"s3://{self.config.bucket}"
        objects: list[ObjectInfo] = []
        token: str | None = None
        seen_tokens: set[str] = set()
        pages = 0
        while True:
            pages += 1
            query: list[tuple[str, str]] = [("list-type", "2")]
            if full_prefix:
                query.append(("prefix", full_prefix))
            if token is not None:
                query.append(("continuation-token", token))
            response = self._request(
                "GET",
                full_key=None,
                target_label=target_label,
                query=query,
            )
            page_objects, is_truncated, next_token = self._parse_list_response(response)
            objects.extend(page_objects)
            if not is_truncated:
                break
            status = getattr(response, "status_code", None)
            if not next_token:
                raise ObjectStoreError(
                    "S3 ListObjectsV2 response is truncated without a NextContinuationToken",
                    status_code=status,
                )
            if next_token == token or next_token in seen_tokens:
                raise ObjectStoreError(
                    "S3 ListObjectsV2 pagination returned a repeated "
                    f"continuation token {next_token!r}",
                    status_code=status,
                )
            if pages >= self._max_pages:
                raise ObjectStoreError(
                    f"S3 ListObjectsV2 pagination exceeded maximum of {self._max_pages} pages",
                    status_code=status,
                )
            seen_tokens.add(next_token)
            token = next_token
        return objects


__all__ = [
    "EMPTY_SHA256",
    "S3Config",
    "S3ObjectStore",
    "canonical_query_string",
    "sigv4_headers",
    "uri_encode",
]
