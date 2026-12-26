"""Secret redaction for logs, events and ledger metadata."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_KEYS = (
    "api_key",
    "apikey",
    "authorization",
    "password",
    "passwd",
    "secret",
    "token",
    "private_key",
    "access_key",
    "credential",
)

_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+")
_URL_CRED_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@")
_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|passwd|authorization)\s*([=:])\s*([^\s,;\"']+)"
)
_HEADER_RE = re.compile(r"(?i)\b(authorization)\s*:\s*(?!bearer\b)([^\s,;]+(?:\s+[^\s,;]+)?)")


def _is_secret_key(key: object) -> bool:
    text = str(key).lower().replace("-", "_")
    return any(token in text for token in _SECRET_KEYS)


def redact_text(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask known secret values, bearer tokens, URL credentials and key/value pairs."""

    out = str(text)
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        out = out.replace(secret, REDACTED)
    out = _URL_CRED_RE.sub(lambda m: f"{m.group(1)}{REDACTED}@", out)
    out = _BEARER_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", out)
    out = _HEADER_RE.sub(lambda m: f"{m.group(1)}: {REDACTED}", out)
    out = _KV_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    return out


def redact_value(
    value: Any,
    secrets: Iterable[str] = (),
    *,
    secret_keys: Sequence[str] = (),
) -> Any:
    """Recursively redact secret-named mapping keys, strings and known values."""

    secret_list = tuple(secrets)
    extra_keys = tuple(str(k).lower().replace("-", "_") for k in secret_keys)

    def _walk(item: Any) -> Any:
        if isinstance(item, Mapping):
            result: dict[str, Any] = {}
            for key, child in item.items():
                normalized = str(key).lower().replace("-", "_")
                if _is_secret_key(key) or normalized in extra_keys:
                    result[str(key)] = REDACTED
                else:
                    result[str(key)] = _walk(child)
            return result
        if isinstance(item, list):
            return [_walk(child) for child in item]
        if isinstance(item, tuple):
            return [_walk(child) for child in item]
        if isinstance(item, str):
            return redact_text(item, secret_list)
        return item

    return _walk(value)
