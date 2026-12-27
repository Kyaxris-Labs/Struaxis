"""Object storage adapters with an optional S3-compatible backend."""

from __future__ import annotations

from struaxis.adapters.object_store.base import (
    ObjectAuthError,
    ObjectInfo,
    ObjectNotFoundError,
    ObjectStore,
    ObjectStoreConfigError,
    ObjectStoreError,
    ObjectStoreTimeoutError,
)
from struaxis.adapters.object_store.s3 import (
    EMPTY_SHA256,
    S3Config,
    S3ObjectStore,
    canonical_query_string,
    sigv4_headers,
    uri_encode,
)

__all__ = [
    "EMPTY_SHA256",
    "ObjectAuthError",
    "ObjectInfo",
    "ObjectNotFoundError",
    "ObjectStore",
    "ObjectStoreConfigError",
    "ObjectStoreError",
    "ObjectStoreTimeoutError",
    "S3Config",
    "S3ObjectStore",
    "canonical_query_string",
    "sigv4_headers",
    "uri_encode",
]
