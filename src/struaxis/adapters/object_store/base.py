"""Shared types, errors and protocol for object storage adapters."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from struaxis.core.errors import StruaxisError
from struaxis.redaction import redact_text


@dataclass(frozen=True)
class ObjectInfo:
    """Metadata for one stored object.

    ``etag`` has surrounding double quotes removed; ``last_modified`` is kept as
    the store returned it (for example an HTTP date or ISO-8601 timestamp).
    """

    key: str
    size: int
    etag: str | None = None
    last_modified: str | None = None


class ObjectStoreError(StruaxisError):
    """Base error for object store failures with optional HTTP status and code."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        self.status_code = status_code
        self.code = None if code is None else redact_text(str(code), secrets)
        self.message = redact_text(str(message), secrets)
        super().__init__(self.message)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(status_code={self.status_code!r}, "
            f"code={self.code!r}, message={self.message!r})"
        )


class ObjectStoreConfigError(ObjectStoreError):
    """Object store configuration or credentials are missing or invalid."""


class ObjectNotFoundError(ObjectStoreError):
    """An object or bucket was not found (HTTP 404)."""

    def __init__(
        self,
        message: str,
        status_code: int | None = 404,
        code: str | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(message, status_code, code, secrets=secrets)


class ObjectAuthError(ObjectStoreError):
    """Object store authentication or authorization was rejected (HTTP 403)."""

    def __init__(
        self,
        message: str,
        status_code: int | None = 403,
        code: str | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(message, status_code, code, secrets=secrets)


class ObjectStoreTimeoutError(ObjectStoreError):
    """An object store request timed out or its transport timed out."""


@runtime_checkable
class ObjectStore(Protocol):
    """Common interface for object storage adapters."""

    def put_bytes(self, key: str, data: bytes, content_type: str | None = None) -> None: ...

    def put_file(self, key: str, path: str | os.PathLike[str]) -> None: ...

    def get_bytes(self, key: str) -> bytes: ...

    def get_file(self, key: str, path: str | os.PathLike[str]) -> None: ...

    def head(self, key: str) -> ObjectInfo: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def list(self, prefix: str = "") -> list[ObjectInfo]: ...

    def close(self) -> None: ...


__all__ = [
    "ObjectAuthError",
    "ObjectInfo",
    "ObjectNotFoundError",
    "ObjectStore",
    "ObjectStoreConfigError",
    "ObjectStoreError",
    "ObjectStoreTimeoutError",
]
