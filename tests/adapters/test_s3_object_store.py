"""Tests for the optional S3-compatible object store adapter and SigV4 signing."""

from __future__ import annotations

import hashlib
import hmac
import os
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest

httpx = pytest.importorskip("httpx")

from struaxis.adapters.object_store import (  # noqa: E402
    EMPTY_SHA256,
    ObjectAuthError,
    ObjectInfo,
    ObjectNotFoundError,
    ObjectStore,
    ObjectStoreConfigError,
    ObjectStoreError,
    ObjectStoreTimeoutError,
    S3Config,
    S3ObjectStore,
    canonical_query_string,
    sigv4_headers,
    uri_encode,
)
from struaxis.adapters.object_store import s3 as s3_module  # noqa: E402
from struaxis.core.errors import StruaxisError  # noqa: E402
from struaxis.redaction import REDACTED  # noqa: E402

ACCESS_KEY = "test-access-key-marker"
SECRET_KEY = "test-secret-key-marker-abcdef"
SESSION_TOKEN = "test-session-token-marker-xyz"
FIXED_NOW = datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC)
NOT_FOUND_XML = (
    "<Error><Code>NoSuchKey</Code>"
    "<Message>The specified key does not exist.</Message></Error>"
)
EMPTY_LIST_XML = (
    '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
    "<Name>test-bucket</Name><KeyCount>0</KeyCount><IsTruncated>false</IsTruncated>"
    "</ListBucketResult>"
)


def make_config(**overrides: Any) -> S3Config:
    data: dict[str, Any] = {
        "bucket": "test-bucket",
        "endpoint_url": "https://s3.example.test",
        "region": "us-east-1",
        "access_key_env": "TEST_AWS_ACCESS_KEY_ID",
        "secret_key_env": "TEST_AWS_SECRET_ACCESS_KEY",
        "session_token_env": "TEST_AWS_SESSION_TOKEN",
        "now": lambda: FIXED_NOW,
    }
    data.update(overrides)
    return S3Config(**data)


def default_env(**overrides: str) -> dict[str, str]:
    env = {
        "TEST_AWS_ACCESS_KEY_ID": ACCESS_KEY,
        "TEST_AWS_SECRET_ACCESS_KEY": SECRET_KEY,
    }
    env.update(overrides)
    return env


def make_store(
    handler: Any,
    *,
    config: S3Config | None = None,
    env: dict[str, str] | None = None,
    client: Any = None,
    **kwargs: Any,
) -> tuple[S3ObjectStore, Any]:
    http_client = client if client is not None else httpx.Client(transport=httpx.MockTransport(handler))
    environ = default_env() if env is None else env
    store = S3ObjectStore(config if config is not None else make_config(), client=http_client, environ=environ, **kwargs)
    return store, http_client


@contextmanager
def open_store(handler: Any, **kwargs: Any):
    store, client = make_store(handler, **kwargs)
    try:
        yield store
    finally:
        client.close()


def raw_path(request: Any) -> str:
    return request.url.raw_path.split(b"?", 1)[0].decode("ascii")


def raw_query(request: Any) -> str:
    return request.url.query.decode("ascii")


class MemoryS3:
    """Small in-memory S3 handler covering PUT/GET/HEAD/DELETE."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, Any]] = {}
        self.requests: list[Any] = []
        self.prefix = "/test-bucket/"

    def key_for(self, request: Any) -> str:
        path = raw_path(request)
        assert path.startswith(self.prefix), path
        return unquote(path[len(self.prefix):])

    def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        key = self.key_for(request)
        if request.method == "PUT":
            etag = f"etag-{len(self.objects) + 1}"
            self.objects[key] = {
                "data": request.content,
                "etag": etag,
                "content_type": request.headers.get("content-type"),
            }
            return httpx.Response(200, headers={"etag": f'"{etag}"'})
        if request.method == "GET":
            obj = self.objects.get(key)
            if obj is None:
                return httpx.Response(404, text=NOT_FOUND_XML)
            return httpx.Response(200, content=obj["data"], headers={"etag": f'"{obj["etag"]}"'})
        if request.method == "HEAD":
            obj = self.objects.get(key)
            if obj is None:
                return httpx.Response(404)
            return httpx.Response(
                200,
                headers={
                    "content-length": str(len(obj["data"])),
                    "etag": f'"{obj["etag"]}"',
                    "last-modified": "Wed, 01 Jan 2025 00:00:00 GMT",
                },
            )
        if request.method == "DELETE":
            self.objects.pop(key, None)
            return httpx.Response(204)
        raise AssertionError(f"unexpected method {request.method}")


def verify_sigv4_request(
    request: Any,
    *,
    access_key: str = ACCESS_KEY,
    secret_key: str = SECRET_KEY,
    region: str = "us-east-1",
    session_token: str | None = None,
) -> dict[str, str]:
    """Independently verify the request signature against the wire request."""

    authorization = request.headers["authorization"]
    prefix = "AWS4-HMAC-SHA256 "
    assert authorization.startswith(prefix)
    parts = dict(item.split("=", 1) for item in authorization[len(prefix):].split(","))
    credential_parts = parts["Credential"].split("/")
    assert len(credential_parts) == 5
    credential_access, date_stamp, credential_region, service, terminator = credential_parts
    assert credential_access == access_key
    assert credential_region == region
    assert service == "s3"
    assert terminator == "aws4_request"
    signed_headers = parts["SignedHeaders"].split(";")
    assert signed_headers == sorted(signed_headers)
    amz_date = request.headers["x-amz-date"]
    assert amz_date.startswith(date_stamp)
    payload_hash = request.headers["x-amz-content-sha256"]
    assert payload_hash == hashlib.sha256(request.content).hexdigest()

    canonical_headers = ""
    for name in signed_headers:
        value = request.headers[name]
        canonical_headers += f"{name}:{' '.join(value.strip().split())}\n"
    canonical_request = "\n".join(
        [
            request.method,
            raw_path(request),
            raw_query(request),
            canonical_headers,
            ";".join(signed_headers),
            payload_hash,
        ]
    )
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    def _hmac(key: bytes, message: str) -> bytes:
        return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()

    signing_key = ("AWS4" + secret_key).encode("utf-8")
    for part in (date_stamp, region, "s3", "aws4_request"):
        signing_key = _hmac(signing_key, part)
    expected_signature = hmac.new(
        signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert parts["Signature"] == expected_signature
    assert request.headers["host"]
    assert "host" in signed_headers
    assert "x-amz-content-sha256" in signed_headers
    assert "x-amz-date" in signed_headers
    if session_token is not None:
        assert "x-amz-security-token" in signed_headers
        assert request.headers["x-amz-security-token"] == session_token
    else:
        assert "x-amz-security-token" not in signed_headers
        assert "x-amz-security-token" not in request.headers
    return parts


# ---------------------------------------------------------------------------
# Public API surface, config and errors
# ---------------------------------------------------------------------------


def test_public_exports_and_error_hierarchy():
    import struaxis.adapters.object_store as object_store_pkg

    expected = {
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
    }
    assert expected <= set(object_store_pkg.__all__)
    for name in expected:
        assert hasattr(object_store_pkg, name)

    assert issubclass(ObjectStoreError, StruaxisError)
    assert issubclass(ObjectStoreConfigError, ObjectStoreError)
    assert issubclass(ObjectNotFoundError, ObjectStoreError)
    assert issubclass(ObjectAuthError, ObjectStoreError)
    assert issubclass(ObjectStoreTimeoutError, ObjectStoreError)
    assert not issubclass(ObjectAuthError, ObjectNotFoundError)
    assert not issubclass(ObjectNotFoundError, ObjectAuthError)


def test_object_info_is_frozen_and_has_expected_fields():
    info = ObjectInfo(key="a/b.txt", size=3, etag="abc", last_modified="Wed, 01 Jan 2025 00:00:00 GMT")
    assert info.key == "a/b.txt"
    assert info.size == 3
    assert info.etag == "abc"
    assert info.last_modified == "Wed, 01 Jan 2025 00:00:00 GMT"
    with pytest.raises(FrozenInstanceError):
        info.key = "other"  # type: ignore[misc]
    defaults = ObjectInfo(key="k", size=0)
    assert defaults.etag is None
    assert defaults.last_modified is None


def test_object_store_error_constructor_redacts_and_exposes_status_and_code():
    err = ObjectStoreError(
        "request failed with Bearer abc.def.ghi and token=xyz999",
        status_code=500,
        code="InternalError",
    )
    assert "abc.def.ghi" not in str(err)
    assert "xyz999" not in str(err)
    assert REDACTED in str(err)
    assert "abc.def.ghi" not in repr(err)
    assert err.status_code == 500
    assert err.code == "InternalError"
    assert "500" in repr(err)
    assert "InternalError" in repr(err)

    explicit = ObjectStoreError("leaked marker-secret-value", secrets=("marker-secret-value",))
    assert "marker-secret-value" not in str(explicit)
    assert REDACTED in str(explicit)
    assert explicit.status_code is None
    assert explicit.code is None

    not_found = ObjectNotFoundError("missing")
    assert not_found.status_code == 404
    assert not_found.code is None
    auth = ObjectAuthError("denied")
    assert auth.status_code == 403
    assert auth.code is None
    timeout = ObjectStoreTimeoutError("timed out")
    assert timeout.status_code is None
    assert timeout.code is None


def test_s3_config_defaults_and_endpoint_derivation():
    config = S3Config(bucket="  my-bucket  ")
    assert config.bucket == "my-bucket"
    assert config.region == "us-east-1"
    assert config.endpoint_url == "https://s3.us-east-1.amazonaws.com"
    assert config.access_key_env == "AWS_ACCESS_KEY_ID"
    assert config.secret_key_env == "AWS_SECRET_ACCESS_KEY"
    assert config.session_token_env == "AWS_SESSION_TOKEN"
    assert config.prefix == ""
    assert config.path_style is True
    assert config.timeout == 60.0
    assert config.now is None

    assert S3Config(bucket="b", region="eu-west-1").endpoint_url == "https://s3.eu-west-1.amazonaws.com"
    assert S3Config(bucket="b", endpoint_url="http://localhost:9000/").endpoint_url == "http://localhost:9000"
    assert S3Config(bucket="b", prefix="/team/").prefix == "team"
    assert S3Config(bucket="b", prefix="///").prefix == ""
    assert S3Config(bucket="b", path_style=False).path_style is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"bucket": ""},
        {"bucket": "   "},
        {"bucket": 123},
        {"bucket": "bad/bucket"},
        {"bucket": "bad bucket"},
        {"bucket": "bad\nbucket"},
        {"region": ""},
        {"region": "   "},
        {"region": 123},
        {"region": "us east 1"},
        {"endpoint_url": ""},
        {"endpoint_url": "   "},
        {"endpoint_url": "ftp://example.test"},
        {"endpoint_url": "https://"},
        {"endpoint_url": "https://user:pass@example.test"},
        {"endpoint_url": "https://example.test?x=1"},
        {"endpoint_url": "https://example.test#fragment"},
        {"endpoint_url": "not-a-url"},
        {"endpoint_url": 123},
        {"access_key_env": ""},
        {"access_key_env": "   "},
        {"access_key_env": 123},
        {"secret_key_env": ""},
        {"secret_key_env": "   "},
        {"secret_key_env": 123},
        {"session_token_env": ""},
        {"session_token_env": "   "},
        {"session_token_env": 123},
        {"prefix": 123},
        {"prefix": "team/../other"},
        {"path_style": "yes"},
        {"path_style": 1},
        {"path_style": None},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("inf")},
        {"timeout": float("nan")},
        {"timeout": True},
        {"timeout": "60"},
        {"now": "not-callable"},
        {"now": 123},
    ],
)
def test_s3_config_rejects_invalid_values(overrides: dict[str, Any]):
    data: dict[str, Any] = {"bucket": "test-bucket"}
    data.update(overrides)
    with pytest.raises(ValueError):
        S3Config(**data)


def test_s3_config_and_store_repr_are_safe():
    env = default_env(TEST_AWS_SESSION_TOKEN=SESSION_TOKEN)
    config = make_config(prefix="team", timeout=12.5)
    config_text = repr(config)
    assert config.endpoint_url == "https://s3.example.test"
    config_endpoint = urlsplit(config.endpoint_url)
    assert config_endpoint.scheme == "https"
    assert config_endpoint.hostname == "s3.example.test"
    assert "S3Config" in config_text
    assert "test-bucket" in config_text
    assert f"endpoint_url={config.endpoint_url!r}" in config_text
    assert "TEST_AWS_ACCESS_KEY_ID" in config_text
    assert "TEST_AWS_SECRET_ACCESS_KEY" in config_text
    assert "TEST_AWS_SESSION_TOKEN" in config_text
    assert "team" in config_text
    for secret in (ACCESS_KEY, SECRET_KEY, SESSION_TOKEN):
        assert secret not in config_text

    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"")))
    store = S3ObjectStore(config, client=client, environ=env)
    store_text = repr(store)
    store_endpoint = urlsplit(store.config.endpoint_url)
    assert store_endpoint.scheme == "https"
    assert store_endpoint.hostname == "s3.example.test"
    assert "S3ObjectStore" in store_text
    assert "test-bucket" in store_text
    assert f"endpoint_url={store.config.endpoint_url!r}" in store_text
    assert "TEST_AWS_ACCESS_KEY_ID" in store_text
    for secret in (ACCESS_KEY, SECRET_KEY, SESSION_TOKEN):
        assert secret not in store_text
    client.close()


def test_store_constructor_validation():
    with pytest.raises(ValueError):
        S3ObjectStore("not-a-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        S3ObjectStore(make_config(), client=object())
    with pytest.raises(ValueError):
        S3ObjectStore(make_config(), environ=["NOT", "A", "MAPPING"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        S3ObjectStore(make_config(), sleep="not-callable")  # type: ignore[arg-type]
    for bad_pages in (0, -1, True, 1.5, "10"):
        with pytest.raises(ValueError):
            S3ObjectStore(make_config(), max_pages=bad_pages)  # type: ignore[arg-type]
    for bad_retries in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            S3ObjectStore(make_config(), max_retries=bad_retries)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# AWS SigV4 official vectors and helpers
# ---------------------------------------------------------------------------


def test_sigv4_official_aws_get_object_vector():
    headers = sigv4_headers(
        method="GET",
        path="/test.txt",
        host="examplebucket.s3.amazonaws.com",
        query={},
        headers={"range": "bytes=0-9"},
        payload_hash=EMPTY_SHA256,
        region="us-east-1",
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        now=datetime(2013, 5, 24, tzinfo=UTC),
    )
    assert headers["authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,"
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )
    assert headers["x-amz-date"] == "20130524T000000Z"
    assert headers["x-amz-content-sha256"] == EMPTY_SHA256
    assert headers["host"] == "examplebucket.s3.amazonaws.com"
    assert headers["range"] == "bytes=0-9"


def test_sigv4_official_aws_put_object_vector_encodes_dollar_path():
    payload = b"Welcome to Amazon S3."
    payload_hash = hashlib.sha256(payload).hexdigest()
    assert payload_hash == "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
    headers = sigv4_headers(
        method="PUT",
        path="/test$file.text",
        host="examplebucket.s3.amazonaws.com",
        headers={
            "Date": "Fri, 24 May 2013 00:00:00 GMT",
            "X-Amz-Storage-Class": "REDUCED_REDUNDANCY",
        },
        payload_hash=payload_hash,
        region="us-east-1",
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        now=datetime(2013, 5, 24, tzinfo=UTC),
    )
    assert headers["authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
        "SignedHeaders=date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class,"
        "Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
    )
    assert headers["date"] == "Fri, 24 May 2013 00:00:00 GMT"
    assert headers["x-amz-storage-class"] == "REDUCED_REDUNDANCY"


def test_sigv4_official_aws_query_vectors():
    common = {
        "method": "GET",
        "path": "/",
        "host": "examplebucket.s3.amazonaws.com",
        "payload_hash": EMPTY_SHA256,
        "region": "us-east-1",
        "access_key": "AKIAIOSFODNN7EXAMPLE",
        "secret_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "now": datetime(2013, 5, 24, tzinfo=UTC),
    }
    lifecycle = sigv4_headers(query={"lifecycle": ""}, **common)
    assert lifecycle["authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
        "SignedHeaders=host;x-amz-content-sha256;x-amz-date,"
        "Signature=fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
    )

    listing = sigv4_headers(query={"prefix": "J", "max-keys": "2"}, **common)
    assert listing["authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
        "SignedHeaders=host;x-amz-content-sha256;x-amz-date,"
        "Signature=34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
    )


def test_sigv4_time_zone_normalization_and_session_token():
    base: dict[str, Any] = {
        "method": "GET",
        "path": "/test.txt",
        "host": "examplebucket.s3.amazonaws.com",
        "headers": {"range": "bytes=0-9"},
        "payload_hash": EMPTY_SHA256,
        "region": "us-east-1",
        "access_key": "AKIAIOSFODNN7EXAMPLE",
        "secret_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    }
    naive = sigv4_headers(now=datetime(2013, 5, 24, 0, 0, 0), **base)
    assert naive["x-amz-date"] == "20130524T000000Z"
    offset = timezone(timedelta(hours=5, minutes=30))
    aware = sigv4_headers(now=datetime(2013, 5, 24, 5, 30, 0, tzinfo=offset), **base)
    assert aware["x-amz-date"] == "20130524T000000Z"
    assert aware["authorization"] == naive["authorization"]

    with_token = sigv4_headers(
        now=datetime(2013, 5, 24, tzinfo=UTC), session_token="session-token-value", **base
    )
    assert with_token["x-amz-security-token"] == "session-token-value"
    assert "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date;x-amz-security-token," in with_token[
        "authorization"
    ]
    assert with_token["authorization"] != naive["authorization"]


def test_sigv4_helpers_encode_uri_and_sort_query_parameters():
    assert uri_encode("/a b/c+d$%25~_.-") == "%2Fa%20b%2Fc%2Bd%24%2525~_.-"
    assert uri_encode("/a b/c+d$%25~_.-", encode_slash=False) == "/a%20b/c%2Bd%24%2525~_.-"
    assert uri_encode("a/b", encode_slash=True) == "a%2Fb"
    assert uri_encode("a/b", encode_slash=False) == "a/b"
    assert uri_encode("café") == "caf%C3%A9"

    query = canonical_query_string(
        [("prefix", "a b/c+"), ("list-type", "2"), ("continuation-token", "t+/= page")]
    )
    assert query == (
        "continuation-token=t%2B%2F%3D%20page&list-type=2&prefix=a%20b%2Fc%2B"
    )
    assert canonical_query_string({}) == ""
    assert canonical_query_string({"lifecycle": ""}) == "lifecycle="


# ---------------------------------------------------------------------------
# Store request signing, credentials and URLs
# ---------------------------------------------------------------------------


def test_store_requests_are_sigv4_signed_with_fixed_now_and_session_token():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"payload")

    env = default_env(TEST_AWS_SESSION_TOKEN=SESSION_TOKEN)
    with open_store(handler, env=env) as store:
        assert isinstance(store, ObjectStore)
        assert store.get_bytes("dir/file.txt") == b"payload"
        assert store.get_bytes("dir/file.txt") == b"payload"

    assert len(seen) == 2
    for request in seen:
        parts = verify_sigv4_request(request, session_token=SESSION_TOKEN)
        assert request.method == "GET"
        assert str(request.url) == "https://s3.example.test/test-bucket/dir/file.txt"
        assert request.headers["host"] == "s3.example.test"
        assert request.headers["x-amz-date"] == "20240102T030405Z"
        assert request.headers["x-amz-content-sha256"] == EMPTY_SHA256
        assert parts["Credential"] == f"{ACCESS_KEY}/20240102/us-east-1/s3/aws4_request"
        assert parts["SignedHeaders"] == "host;x-amz-content-sha256;x-amz-date;x-amz-security-token"
    assert seen[0].headers["authorization"] == seen[1].headers["authorization"]


def test_store_signs_without_session_token_when_absent():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    with open_store(handler) as store:
        assert store.get_bytes("key") == b"ok"
    parts = verify_sigv4_request(seen[0])
    assert parts["SignedHeaders"] == "host;x-amz-content-sha256;x-amz-date"
    assert "x-amz-security-token" not in seen[0].headers


def test_store_uses_now_callable_for_each_request():
    seen: list[Any] = []
    moments = iter([FIXED_NOW, FIXED_NOW + timedelta(minutes=5)])

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    config = make_config(now=lambda: next(moments))
    with open_store(handler, config=config) as store:
        assert store.get_bytes("key") == b"ok"
        assert store.get_bytes("key") == b"ok"

    assert [request.headers["x-amz-date"] for request in seen] == [
        "20240102T030405Z",
        "20240102T030905Z",
    ]
    assert seen[0].headers["authorization"] != seen[1].headers["authorization"]
    for request in seen:
        verify_sigv4_request(request)


def test_store_reads_credentials_from_injected_environ_at_request_time():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    env = default_env()
    with open_store(handler, env=env) as store:
        assert store.get_bytes("key") == b"ok"
        env["TEST_AWS_ACCESS_KEY_ID"] = "ROTATED-ACCESS"
        env["TEST_AWS_SECRET_ACCESS_KEY"] = "rotated-secret-value"
        assert store.get_bytes("key") == b"ok"

    assert seen[0].headers["authorization"].startswith(
        f"AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/20240102/us-east-1/s3/aws4_request,"
    )
    assert seen[1].headers["authorization"].startswith(
        "AWS4-HMAC-SHA256 Credential=ROTATED-ACCESS/20240102/us-east-1/s3/aws4_request,"
    )
    assert seen[0].headers["authorization"] != seen[1].headers["authorization"]
    verify_sigv4_request(seen[0])
    verify_sigv4_request(seen[1], access_key="ROTATED-ACCESS", secret_key="rotated-secret-value")


def test_store_reads_default_credentials_from_os_environ_at_request_time(monkeypatch: pytest.MonkeyPatch):
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    config = S3Config(
        bucket="test-bucket",
        endpoint_url="https://s3.example.test",
        now=lambda: FIXED_NOW,
    )
    store = S3ObjectStore(config, client=client)
    try:
        with pytest.raises(ObjectStoreConfigError, match="AWS_ACCESS_KEY_ID"):
            store.get_bytes("key")
        assert seen == []

        monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
        assert store.get_bytes("key") == b"ok"
        verify_sigv4_request(seen[0])

        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "OS-ROTATED-ACCESS")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "os-rotated-secret")
        assert store.get_bytes("key") == b"ok"
        verify_sigv4_request(seen[1], access_key="OS-ROTATED-ACCESS", secret_key="os-rotated-secret")
        assert "OS-ROTATED-ACCESS" not in repr(store)
    finally:
        client.close()


def test_store_missing_credentials_name_env_vars_only():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    with open_store(handler, env={}) as store, pytest.raises(ObjectStoreConfigError) as excinfo:
        store.get_bytes("key")
    message = str(excinfo.value)
    assert "TEST_AWS_ACCESS_KEY_ID" in message
    assert "TEST_AWS_SECRET_ACCESS_KEY" not in message
    assert seen == []

    with (
        open_store(handler, env={"TEST_AWS_ACCESS_KEY_ID": ACCESS_KEY}) as store,
        pytest.raises(ObjectStoreConfigError) as excinfo,
    ):
        store.head("key")
    message = str(excinfo.value)
    assert "TEST_AWS_SECRET_ACCESS_KEY" in message
    assert ACCESS_KEY not in message
    assert seen == []

    with open_store(
        handler, env={"TEST_AWS_ACCESS_KEY_ID": "   ", "TEST_AWS_SECRET_ACCESS_KEY": SECRET_KEY}
    ) as store, pytest.raises(ObjectStoreConfigError) as excinfo:
        store.list()
    message = str(excinfo.value)
    assert "TEST_AWS_ACCESS_KEY_ID" in message
    assert SECRET_KEY not in message
    assert seen == []

    with open_store(
        handler, env={"TEST_AWS_ACCESS_KEY_ID": ACCESS_KEY, "TEST_AWS_SECRET_ACCESS_KEY": ""}
    ) as store, pytest.raises(ObjectStoreConfigError) as excinfo:
        store.delete("key")
    message = str(excinfo.value)
    assert "TEST_AWS_SECRET_ACCESS_KEY" in message
    assert ACCESS_KEY not in message
    assert seen == []


def test_store_path_style_and_virtual_host_urls_and_host_headers():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, content=b"ok")

    path_config = make_config(endpoint_url="http://localhost:9000", bucket="my-bucket")
    with open_store(handler, config=path_config) as store:
        assert store.get_bytes("a/b c.txt") == b"ok"
    verify_sigv4_request(seen[-1])
    assert str(seen[-1].url) == "http://localhost:9000/my-bucket/a/b%20c.txt"
    assert seen[-1].headers["host"] == "localhost:9000"

    virtual_config = make_config(
        endpoint_url="https://s3.us-east-1.amazonaws.com",
        bucket="my-bucket",
        path_style=False,
    )
    with open_store(handler, config=virtual_config) as store:
        assert store.get_bytes("a/b c.txt") == b"ok"
    verify_sigv4_request(seen[-1])
    assert str(seen[-1].url) == "https://my-bucket.s3.us-east-1.amazonaws.com/a/b%20c.txt"
    assert seen[-1].headers["host"] == "my-bucket.s3.us-east-1.amazonaws.com"

    virtual_port = make_config(endpoint_url="http://localhost:9000", bucket="my-bucket", path_style=False)
    with open_store(handler, config=virtual_port) as store:
        assert store.get_bytes("a.txt") == b"ok"
    verify_sigv4_request(seen[-1])
    assert str(seen[-1].url) == "http://my-bucket.localhost:9000/a.txt"
    assert seen[-1].headers["host"] == "my-bucket.localhost:9000"


# ---------------------------------------------------------------------------
# Put, get, head, exists, delete, files
# ---------------------------------------------------------------------------


def test_put_get_head_exists_delete_and_content_type():
    handler = MemoryS3()
    with open_store(handler) as store:
        assert (
            store.put_bytes(
                "dir/hello.txt",
                b"hello world",
                content_type="text/plain; charset=utf-8",
            )
            is None
        )
        assert len(handler.requests) == 1
        put_request = handler.requests[0]
        assert put_request.method == "PUT"
        assert str(put_request.url) == "https://s3.example.test/test-bucket/dir/hello.txt"
        assert put_request.headers["content-type"] == "text/plain; charset=utf-8"
        assert put_request.headers["x-amz-content-sha256"] == hashlib.sha256(b"hello world").hexdigest()
        assert put_request.content == b"hello world"
        verify_sigv4_request(put_request)

        assert store.get_bytes("dir/hello.txt") == b"hello world"
        get_request = handler.requests[-1]
        assert get_request.method == "GET"
        assert get_request.headers["x-amz-content-sha256"] == EMPTY_SHA256
        verify_sigv4_request(get_request)

        info = store.head("dir/hello.txt")
        assert info == ObjectInfo(
            key="dir/hello.txt",
            size=11,
            etag="etag-1",
            last_modified="Wed, 01 Jan 2025 00:00:00 GMT",
        )
        head_request = handler.requests[-1]
        assert head_request.method == "HEAD"
        assert head_request.content == b""
        verify_sigv4_request(head_request)

        assert store.exists("dir/hello.txt") is True
        assert store.exists("dir/missing.txt") is False
        assert handler.requests[-1].method == "HEAD"

        assert store.delete("dir/hello.txt") is None
        delete_request = handler.requests[-1]
        assert delete_request.method == "DELETE"
        assert delete_request.headers["x-amz-content-sha256"] == EMPTY_SHA256
        verify_sigv4_request(delete_request)

        assert store.exists("dir/hello.txt") is False
        with pytest.raises(ObjectNotFoundError) as excinfo:
            store.get_bytes("dir/hello.txt")
        assert excinfo.value.status_code == 404
        assert excinfo.value.code == "NoSuchKey"
        assert "NoSuchKey" in str(excinfo.value)


def test_put_file_and_get_file_round_trip(tmp_path: Path):
    handler = MemoryS3()
    source = tmp_path / "source.bin"
    data = bytes(range(256))
    source.write_bytes(data)
    with open_store(handler) as store:
        assert store.put_file("files/blob.bin", source) is None
        assert handler.objects["files/blob.bin"]["data"] == data
        verify_sigv4_request(handler.requests[-1])

        destination = tmp_path / "nested" / "output.bin"
        assert store.get_file("files/blob.bin", destination) is None
        assert destination.read_bytes() == data
        verify_sigv4_request(handler.requests[-1])

        missing_destination = tmp_path / "nested" / "missing.bin"
        with pytest.raises(ObjectNotFoundError):
            store.get_file("files/absent.bin", missing_destination)
        assert not missing_destination.exists()


def test_put_bytes_validation_and_key_handling():
    handler = MemoryS3()
    with open_store(handler) as store:
        for bad_data in ("text", 123, None):
            with pytest.raises(TypeError):
                store.put_bytes("key", bad_data)  # type: ignore[arg-type]
        for bad_content_type in ("", "   ", 123, "text/plain\r\nX-Bad: 1"):
            with pytest.raises(ValueError):
                store.put_bytes("key", b"data", content_type=bad_content_type)  # type: ignore[arg-type]
        assert handler.requests == []

        store.put_bytes("key", bytearray(b"abc"), content_type="application/octet-stream")
        assert store.get_bytes("key") == b"abc"
        store.put_bytes("key2", memoryview(b"def"))
        assert store.get_bytes("key2") == b"def"

        store.put_bytes("/leading/slash.txt", b"x")
        assert raw_path(handler.requests[-1]) == "/test-bucket/leading/slash.txt"
        assert handler.objects["leading/slash.txt"]["data"] == b"x"


@pytest.mark.parametrize("bad_key", ["", "/", "   ", 123, None, "a/../b", "../x", "a/./b", "."])
def test_object_keys_reject_invalid_values_without_requests(bad_key: Any):
    handler = MemoryS3()
    with open_store(handler) as store:
        for operation in (store.get_bytes, store.head, store.delete, store.exists):
            with pytest.raises(ValueError):
                operation(bad_key)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            store.put_bytes(bad_key, b"x")  # type: ignore[arg-type]
    assert handler.requests == []
    with open_store(handler) as store:
        for bad_prefix in (123, None):
            with pytest.raises(ValueError):
                store.list(prefix=bad_prefix)  # type: ignore[arg-type]
    assert handler.requests == []


def test_object_keys_are_percent_encoded_in_path_and_signature():
    handler = MemoryS3()
    key = "folder/a b+c%?d#e&f=g~h_ü.txt"
    expected_path = (
        "/test-bucket/folder/a%20b%2Bc%25%3Fd%23e%26f%3Dg~h_%C3%BC.txt"
    )
    with open_store(handler) as store:
        store.put_bytes(key, b"encoded-data")
        assert raw_path(handler.requests[-1]) == expected_path
        verify_sigv4_request(handler.requests[-1])
        assert handler.key_for(handler.requests[-1]) == key

        assert store.get_bytes(key) == b"encoded-data"
        assert raw_path(handler.requests[-1]) == expected_path
        verify_sigv4_request(handler.requests[-1])

        info = store.head(key)
        assert info.key == key
        assert raw_path(handler.requests[-1]) == expected_path
        verify_sigv4_request(handler.requests[-1])
        assert raw_path(handler.requests[-1]) == expected_path


def test_configured_prefix_joins_keys_and_list_prefixes():
    handler = MemoryS3()
    config = make_config(prefix="/team/")
    assert config.prefix == "team"
    with open_store(handler, config=config) as store:
        store.put_bytes("run 1/data+file.txt", b"payload")
        assert raw_path(handler.requests[-1]) == "/test-bucket/team/run%201/data%2Bfile.txt"
        verify_sigv4_request(handler.requests[-1])
        assert handler.objects["team/run 1/data+file.txt"]["data"] == b"payload"

        assert store.get_bytes("run 1/data+file.txt") == b"payload"
        assert raw_path(handler.requests[-1]) == "/test-bucket/team/run%201/data%2Bfile.txt"
        info = store.head("run 1/data+file.txt")
        assert info.key == "team/run 1/data+file.txt"
        assert store.exists("run 1/data+file.txt") is True
        assert store.exists("missing.txt") is False
        store.delete("run 1/data+file.txt")
        assert store.exists("run 1/data+file.txt") is False

    list_requests: list[Any] = []

    def list_handler(request: Any) -> Any:
        list_requests.append(request)
        return httpx.Response(200, text=EMPTY_LIST_XML)

    with open_store(list_handler, config=config) as store:
        assert store.list() == []
        assert store.list("run 1/") == []
        assert store.list("/sub") == []
    assert [dict(request.url.params) for request in list_requests] == [
        {"list-type": "2", "prefix": "team/"},
        {"list-type": "2", "prefix": "team/run 1/"},
        {"list-type": "2", "prefix": "team/sub"},
    ]
    for request in list_requests:
        verify_sigv4_request(request)

    plain_requests: list[Any] = []

    def plain_handler(request: Any) -> Any:
        plain_requests.append(request)
        return httpx.Response(200, text=EMPTY_LIST_XML)

    with open_store(plain_handler, config=make_config()) as store:
        assert store.list() == []
        assert store.list("docs/") == []
    assert dict(plain_requests[0].url.params) == {"list-type": "2"}
    assert dict(plain_requests[1].url.params) == {"list-type": "2", "prefix": "docs/"}


# ---------------------------------------------------------------------------
# ListObjectsV2 pagination and XML parsing
# ---------------------------------------------------------------------------


PAGE_ONE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>test-bucket</Name>
  <Prefix>team/dir/</Prefix>
  <KeyCount>2</KeyCount>
  <MaxKeys>1000</MaxKeys>
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>tok+/= page1</NextContinuationToken>
  <Contents>
    <Key>team/dir/a.txt</Key>
    <LastModified>2024-01-02T03:04:05.000Z</LastModified>
    <ETag>&quot;aaa111&quot;</ETag>
    <Size>5</Size>
  </Contents>
  <Contents>
    <Key>team/dir/b.txt</Key>
    <LastModified>2024-01-02T03:04:06.000Z</LastModified>
    <ETag>&quot;bbb222&quot;</ETag>
    <Size>0</Size>
  </Contents>
</ListBucketResult>
"""

PAGE_TWO_XML = """<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>false</IsTruncated>
  <NextContinuationToken>ignored-when-not-truncated</NextContinuationToken>
  <Contents>
    <Key>team/dir/c.txt</Key>
    <LastModified>2024-01-02T03:04:07.000Z</LastModified>
    <ETag>ccc333</ETag>
    <Size>12</Size>
  </Contents>
</ListBucketResult>
"""


def test_list_paginates_with_continuation_token_and_parses_objects():
    requests_seen: list[Any] = []
    pages = iter([PAGE_ONE_XML, PAGE_TWO_XML])

    def handler(request: Any) -> Any:
        requests_seen.append(request)
        return httpx.Response(200, text=next(pages), headers={"content-type": "application/xml"})

    with open_store(handler, config=make_config(prefix="team")) as store:
        objects = store.list("dir/")

    assert objects == [
        ObjectInfo(
            key="team/dir/a.txt",
            size=5,
            etag="aaa111",
            last_modified="2024-01-02T03:04:05.000Z",
        ),
        ObjectInfo(
            key="team/dir/b.txt",
            size=0,
            etag="bbb222",
            last_modified="2024-01-02T03:04:06.000Z",
        ),
        ObjectInfo(
            key="team/dir/c.txt",
            size=12,
            etag="ccc333",
            last_modified="2024-01-02T03:04:07.000Z",
        ),
    ]
    assert len(requests_seen) == 2
    first_query = dict(requests_seen[0].url.params)
    second_query = dict(requests_seen[1].url.params)
    assert first_query == {"list-type": "2", "prefix": "team/dir/"}
    assert "continuation-token" not in first_query
    assert second_query == {
        "list-type": "2",
        "prefix": "team/dir/",
        "continuation-token": "tok+/= page1",
    }
    assert "continuation-token=tok%2B%2F%3D%20page1" in raw_query(requests_seen[1])
    for request in requests_seen:
        verify_sigv4_request(request)


def test_list_parses_optional_etag_and_last_modified_fields():
    xml = (
        "<ListBucketResult><IsTruncated>false</IsTruncated>"
        "<Contents><Key>only.txt</Key><Size>3</Size></Contents></ListBucketResult>"
    )
    with open_store(lambda request: httpx.Response(200, text=xml)) as store:
        objects = store.list()
    assert objects == [ObjectInfo(key="only.txt", size=3, etag=None, last_modified=None)]


def test_list_truncated_without_next_token_raises():
    xml = (
        "<ListBucketResult><IsTruncated>true</IsTruncated>"
        "<Contents><Key>a.txt</Key><Size>1</Size></Contents></ListBucketResult>"
    )
    calls: list[Any] = []

    def handler(request: Any) -> Any:
        calls.append(request)
        return httpx.Response(200, text=xml)

    with open_store(handler) as store, pytest.raises(ObjectStoreError) as excinfo:
        store.list()
    assert "NextContinuationToken" in str(excinfo.value)
    assert excinfo.value.status_code == 200
    assert excinfo.value.code is None
    assert len(calls) == 1

    blank_token = xml.replace(
        "<IsTruncated>true</IsTruncated>",
        "<IsTruncated>true</IsTruncated><NextContinuationToken>   </NextContinuationToken>",
    )
    with (
        open_store(lambda request: httpx.Response(200, text=blank_token)) as store,
        pytest.raises(ObjectStoreError, match="NextContinuationToken"),
    ):
        store.list()


def test_list_repeated_continuation_token_guard():
    calls: list[Any] = []

    def handler(request: Any) -> Any:
        calls.append(request)
        return httpx.Response(
            200,
            text=(
                "<ListBucketResult><IsTruncated>true</IsTruncated>"
                "<NextContinuationToken>same-token</NextContinuationToken>"
                "</ListBucketResult>"
            ),
        )

    with open_store(handler) as store, pytest.raises(ObjectStoreError) as excinfo:
        store.list()
    assert "repeated" in str(excinfo.value).lower()
    assert "same-token" in str(excinfo.value)
    assert len(calls) == 2
    assert dict(calls[0].url.params).get("continuation-token") is None
    assert dict(calls[1].url.params).get("continuation-token") == "same-token"


def test_list_max_pages_guard():
    calls: list[Any] = []

    def handler(request: Any) -> Any:
        calls.append(request)
        token = f"tok-{len(calls)}"
        return httpx.Response(
            200,
            text=(
                "<ListBucketResult><IsTruncated>true</IsTruncated>"
                f"<NextContinuationToken>{token}</NextContinuationToken>"
                "</ListBucketResult>"
            ),
        )

    with open_store(handler, max_pages=2) as store, pytest.raises(ObjectStoreError) as excinfo:
        store.list()
    message = str(excinfo.value)
    assert "maximum" in message.lower() or "exceeded" in message.lower()
    assert "2" in message
    assert len(calls) == 2
    assert dict(calls[0].url.params).get("continuation-token") is None
    assert dict(calls[1].url.params).get("continuation-token") == "tok-1"


def test_list_malformed_xml_and_malformed_contents_raise_safe_errors():
    marker = "xml-secret-marker-12345"
    malformed_bodies = [
        f"not xml {marker}",
        f"<WrongRoot><Contents><Key>{marker}</Key></Contents></WrongRoot>",
        f"<ListBucketResult><Contents><Size>1</Size><Other>{marker}</Other></Contents></ListBucketResult>",
        f"<ListBucketResult><Contents><Key>k-{marker}</Key><Size>abc</Size></Contents></ListBucketResult>",
        f"<ListBucketResult><Contents><Key>k-{marker}</Key><Size>1</Size></Contents>",
    ]
    for body in malformed_bodies:
        with (
            open_store(lambda request, body=body: httpx.Response(200, text=body)) as store,
            pytest.raises(ObjectStoreError) as excinfo,
        ):
            store.list()
        err = excinfo.value
        assert err.status_code == 200
        assert err.code is None
        assert marker not in str(err)
        assert marker not in repr(err)
        assert marker not in traceback.format_exc()
        assert err.__cause__ is None
        assert err.__context__ is None


# ---------------------------------------------------------------------------
# HTTP error mapping and redaction
# ---------------------------------------------------------------------------


def test_404_xml_maps_to_object_not_found_error():
    body = (
        "<Error><Code>NoSuchKey</Code>"
        "<Message>The specified key does not exist.</Message>"
        "<Key>missing/key.txt</Key></Error>"
    )
    with (
        open_store(lambda request: httpx.Response(404, text=body)) as store,
        pytest.raises(ObjectNotFoundError) as excinfo,
    ):
        store.get_bytes("missing/key.txt")
    err = excinfo.value
    assert isinstance(err, ObjectStoreError)
    assert not isinstance(err, ObjectAuthError)
    assert err.status_code == 404
    assert err.code == "NoSuchKey"
    message = str(err)
    assert "404" in message
    assert "NoSuchKey" in message
    assert "The specified key does not exist." in message


def test_403_xml_maps_to_object_auth_error_and_exists_propagates():
    body = "<Error><Code>AccessDenied</Code><Message>Access Denied</Message></Error>"
    with (
        open_store(lambda request: httpx.Response(403, text=body)) as store,
        pytest.raises(ObjectAuthError) as excinfo,
    ):
        store.exists("protected.txt")
    err = excinfo.value
    assert isinstance(err, ObjectStoreError)
    assert not isinstance(err, ObjectNotFoundError)
    assert err.status_code == 403
    assert err.code == "AccessDenied"
    message = str(err)
    assert "403" in message
    assert "AccessDenied" in message
    assert "Access Denied" in message


def test_500_xml_error_redacts_credentials_signature_and_echoed_authorization():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        authorization = request.headers["authorization"]
        return httpx.Response(
            500,
            text=(
                "<Error><Code>InternalError</Code>"
                f"<Message>auth {authorization} key {SECRET_KEY} token {SESSION_TOKEN} "
                f"access {ACCESS_KEY}</Message></Error>"
            ),
        )

    env = default_env(TEST_AWS_SESSION_TOKEN=SESSION_TOKEN)
    with open_store(handler, env=env) as store, pytest.raises(ObjectStoreError) as excinfo:
        store.put_bytes("dir/object.txt", b"body")
    err = excinfo.value
    assert type(err) is ObjectStoreError
    assert err.status_code == 500
    assert err.code == "InternalError"
    message = str(err)
    assert "500" in message
    assert "InternalError" in message
    assert REDACTED in message

    signature = seen[0].headers["authorization"].split("Signature=", 1)[1]
    for forbidden in (ACCESS_KEY, SECRET_KEY, SESSION_TOKEN, signature):
        assert forbidden not in message
        assert forbidden not in repr(err)
        assert forbidden not in traceback.format_exc()
    assert "Signature=" not in message or REDACTED in message
    assert "Credential=" not in message or REDACTED in message


def test_plain_text_errors_are_redacted_and_truncated():
    body = f"upstream unavailable token={SECRET_KEY}\n  second line {ACCESS_KEY}"
    with (
        open_store(lambda request: httpx.Response(503, text=body)) as store,
        pytest.raises(ObjectStoreError) as excinfo,
    ):
        store.get_bytes("key.txt")
    err = excinfo.value
    assert type(err) is ObjectStoreError
    assert err.status_code == 503
    assert err.code is None
    message = str(err)
    assert "503" in message
    assert "upstream unavailable" in message
    assert "second line" in message
    assert ACCESS_KEY not in message
    assert SECRET_KEY not in message
    assert REDACTED in message

    long_body = "x" * 2000
    with (
        open_store(lambda request: httpx.Response(500, text=long_body)) as store,
        pytest.raises(ObjectStoreError) as excinfo,
    ):
        store.get_bytes("key.txt")
    assert len(str(excinfo.value)) < 1000
    assert "..." in str(excinfo.value)


def test_plain_text_404_and_403_map_to_specific_errors_without_code():
    with (
        open_store(lambda request: httpx.Response(404, text="not found")) as store,
        pytest.raises(ObjectNotFoundError) as excinfo,
    ):
        store.head("missing")
    assert excinfo.value.status_code == 404
    assert excinfo.value.code is None
    assert "not found" in str(excinfo.value)

    with (
        open_store(lambda request: httpx.Response(403, text="forbidden")) as store,
        pytest.raises(ObjectAuthError) as excinfo,
    ):
        store.delete("protected")
    assert excinfo.value.status_code == 403
    assert excinfo.value.code is None
    assert "forbidden" in str(excinfo.value)


def test_malformed_xml_error_body_falls_back_to_redacted_plain_text():
    body = f"<Error><Code>Broken</Code><Message>oops {SECRET_KEY}"
    with (
        open_store(lambda request: httpx.Response(500, text=body)) as store,
        pytest.raises(ObjectStoreError) as excinfo,
    ):
        store.get_bytes("key.txt")
    err = excinfo.value
    assert type(err) is ObjectStoreError
    assert err.status_code == 500
    assert err.code is None
    message = str(err)
    assert "Broken" in message
    assert "oops" in message
    assert SECRET_KEY not in message
    assert REDACTED in message


def test_transport_errors_map_to_typed_redacted_errors():
    def timeout_handler(request: Any) -> Any:
        raise httpx.ReadTimeout(f"timed out with key {SECRET_KEY}")

    with open_store(timeout_handler) as store, pytest.raises(ObjectStoreTimeoutError) as excinfo:
        store.get_bytes("key.txt")
    err = excinfo.value
    assert isinstance(err, ObjectStoreError)
    assert err.status_code is None
    assert err.code is None
    assert "timed out" in str(err).lower()
    assert SECRET_KEY not in str(err)
    assert SECRET_KEY not in repr(err)
    assert SECRET_KEY not in traceback.format_exc()

    def connect_handler(request: Any) -> Any:
        raise httpx.ConnectError(f"cannot connect with key {SECRET_KEY}")

    with open_store(connect_handler) as store, pytest.raises(ObjectStoreError) as excinfo:
        store.get_bytes("key.txt")
    err = excinfo.value
    assert type(err) is ObjectStoreError
    assert err.status_code is None
    assert "ConnectError" in str(err)
    assert SECRET_KEY not in str(err)
    assert SECRET_KEY not in repr(err)
    assert REDACTED in str(err)


def test_transient_status_retries_with_injected_sleep_then_raises():
    calls: list[Any] = []
    responses = [
        httpx.Response(503, text="<Error><Code>SlowDown</Code><Message>retry</Message></Error>"),
        httpx.Response(200, content=b"recovered"),
    ]

    def handler(request: Any) -> Any:
        calls.append(request)
        return responses.pop(0)

    sleeps: list[float] = []
    with open_store(handler, sleep=sleeps.append, max_retries=1) as store:
        assert store.get_bytes("key.txt") == b"recovered"
    assert len(calls) == 2
    assert sleeps == [0.5]
    for request in calls:
        verify_sigv4_request(request)

    calls.clear()
    sleeps.clear()

    def always_busy(request: Any) -> Any:
        calls.append(request)
        return httpx.Response(503, text="<Error><Code>SlowDown</Code><Message>busy</Message></Error>")

    with (
        open_store(always_busy, sleep=sleeps.append, max_retries=2) as store,
        pytest.raises(ObjectStoreError) as excinfo,
    ):
        store.get_bytes("key.txt")
    assert excinfo.value.status_code == 503
    assert excinfo.value.code == "SlowDown"
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


# ---------------------------------------------------------------------------
# Client ownership, close semantics and missing optional dependency
# ---------------------------------------------------------------------------


def test_injected_client_is_never_closed_by_store_and_context_manager():
    handler = MemoryS3()
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        store = S3ObjectStore(make_config(), client=client, environ=default_env())
        store.put_bytes("key.txt", b"data")
        assert store.get_bytes("key.txt") == b"data"
        store.close()
        store.close()
        assert client.is_closed is False
        assert store.get_bytes("key.txt") == b"data"

        with S3ObjectStore(make_config(), client=client, environ=default_env()) as active:
            active.put_bytes("other.txt", b"other")
            assert active.get_bytes("other.txt") == b"other"
        assert client.is_closed is False
        assert store.get_bytes("other.txt") == b"other"
    finally:
        client.close()


def test_owned_client_is_created_lazily_closed_and_recreated(monkeypatch: pytest.MonkeyPatch):
    handler = MemoryS3()
    created: list[Any] = []

    class RecordingClient(httpx.Client):
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = dict(kwargs)
            self.close_calls = 0
            kwargs.setdefault("transport", httpx.MockTransport(handler))
            super().__init__(**kwargs)

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    def factory(**kwargs: Any) -> Any:
        client = RecordingClient(**kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(s3_module, "_load_httpx", lambda: SimpleNamespace(Client=factory))
    store = S3ObjectStore(make_config(timeout=12.5), environ=default_env())
    assert created == []
    store.close()
    assert created == []

    store.put_bytes("key.txt", b"data")
    assert len(created) == 1
    first = created[0]
    assert not first.is_closed
    assert first.init_kwargs.get("timeout") == 12.5
    store.close()
    assert first.is_closed
    assert first.close_calls == 1
    store.close()
    assert first.close_calls == 1

    assert store.get_bytes("key.txt") == b"data"
    assert len(created) == 2
    second = created[1]
    assert not second.is_closed
    with store as active:
        assert active is store
        assert active.get_bytes("key.txt") == b"data"
    assert second.is_closed
    assert second.close_calls == 1
    assert len(created) == 2


def test_missing_httpx_raises_adapter_unavailable_with_install_hint():
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "src"
    code = "\n".join(
        [
            "import sys",
            "sys.modules['httpx'] = None",
            "from struaxis.adapters.object_store import S3Config, S3ObjectStore",
            "from struaxis.core.errors import AdapterUnavailableError",
            "store = S3ObjectStore(S3Config(bucket='test-bucket'))",
            "try:",
            "    store.get_bytes('key.txt')",
            "except AdapterUnavailableError as exc:",
            "    assert \"pip install 'struaxis[http]'\" in str(exc), str(exc)",
            "else:",
            "    raise AssertionError('expected AdapterUnavailableError')",
        ]
    )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(src) + (os.pathsep + existing if existing else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_missing_httpx_error_is_not_raised_when_client_is_injected():
    env = default_env()
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"ok")))
    try:
        store = S3ObjectStore(make_config(), client=client, environ=env)
        assert store.get_bytes("key.txt") == b"ok"
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Multipart uploads, streaming downloads and byte ranges
# ---------------------------------------------------------------------------


class MultipartS3:
    """In-memory S3 handler supporting Create/UploadPart/Complete/Abort multipart."""

    def __init__(self) -> None:
        self.objects: dict[str, dict[str, Any]] = {}
        self.requests: list[Any] = []
        self.uploads: dict[str, dict[str, Any]] = {}
        self.aborted: list[str] = []
        self.fail_part: int | None = None
        self.fail_complete = False
        self.next_upload = 1
        self.prefix = "/test-bucket/"

    def key_for(self, request: Any) -> str:
        path = raw_path(request)
        assert path.startswith(self.prefix), path
        return unquote(path[len(self.prefix):])

    def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        key = self.key_for(request)
        params = dict(request.url.params)
        if request.method == "POST" and "uploads" in params:
            upload_id = f"upload-{self.next_upload}"
            self.next_upload += 1
            self.uploads[upload_id] = {
                "key": key,
                "parts": {},
                "content_type": request.headers.get("content-type"),
            }
            body = (
                '<InitiateMultipartUploadResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<Bucket>test-bucket</Bucket><Key>{key}</Key>"
                f"<UploadId>{upload_id}</UploadId>"
                "</InitiateMultipartUploadResult>"
            )
            return httpx.Response(200, text=body)
        if request.method == "PUT" and "uploadId" in params:
            upload_id = params["uploadId"]
            part_number = int(params["partNumber"])
            if self.fail_part == part_number:
                return httpx.Response(
                    500,
                    text="<Error><Code>InternalError</Code><Message>part failed</Message></Error>",
                )
            upload = self.uploads[upload_id]
            upload["parts"][part_number] = request.content
            return httpx.Response(200, headers={"etag": f'"part-{part_number}-etag"'})
        if request.method == "POST" and "uploadId" in params:
            upload_id = params["uploadId"]
            if self.fail_complete:
                return httpx.Response(
                    500,
                    text="<Error><Code>InternalError</Code><Message>complete failed</Message></Error>",
                )
            upload = self.uploads.pop(upload_id)
            data = b"".join(upload["parts"][n] for n in sorted(upload["parts"]))
            self.objects[key] = {
                "data": data,
                "etag": "multipart-etag",
                "content_type": upload["content_type"],
            }
            return httpx.Response(200, text="<CompleteMultipartUploadResult/>")
        if request.method == "DELETE" and "uploadId" in params:
            upload_id = params["uploadId"]
            self.aborted.append(upload_id)
            self.uploads.pop(upload_id, None)
            return httpx.Response(204)
        if request.method == "GET":
            obj = self.objects.get(key)
            if obj is None:
                return httpx.Response(404, text=NOT_FOUND_XML)
            return httpx.Response(200, content=obj["data"])
        raise AssertionError(f"unexpected request {request.method} {request.url}")


class _StreamingResponse:
    status_code = 200
    headers: dict[str, str] = {}

    @property
    def content(self) -> bytes:
        raise AssertionError("get_file must stream via iter_bytes()")

    def iter_bytes(self) -> Any:
        yield b"chunk-one"
        yield b"chunk-two"
        yield b"chunk-three"


class _RaisingStreamingResponse:
    status_code = 200
    headers: dict[str, str] = {}

    def iter_bytes(self) -> Any:
        yield b"partial"
        raise httpx.ReadTimeout(f"timed out with key {SECRET_KEY}")


class _StreamingContext:
    def __init__(self, response: Any) -> None:
        self.response = response

    def __enter__(self) -> Any:
        return self.response

    def __exit__(self, *args: Any) -> bool:
        return False


class _StreamingClient:
    def __init__(self, response: Any = None) -> None:
        self.response = response if response is not None else _StreamingResponse()
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        raise AssertionError("get_file should use stream() when available")

    def stream(self, method: str, url: str, **kwargs: Any) -> _StreamingContext:
        self.calls.append((method, url, kwargs))
        return _StreamingContext(self.response)


class _WholeBytesClient:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append((method, url, kwargs))
        return self.response


def test_multipart_configuration_defaults_and_validation():
    with open_store(MemoryS3()) as store:
        assert store.multipart_threshold == 8 * 1024 * 1024
        assert store.part_size == 8 * 1024 * 1024

    valid = S3ObjectStore(
        make_config(),
        multipart_threshold=1,
        part_size=5 * 1024 * 1024,
    )
    assert valid.part_size == 5 * 1024 * 1024
    assert "part_size" in repr(valid)
    assert "multipart_threshold" in repr(valid)

    config = make_config(multipart_threshold=7, part_size=5 * 1024 * 1024)
    assert config.multipart_threshold == 7
    assert config.part_size == 5 * 1024 * 1024
    configured = S3ObjectStore(config)
    assert configured.multipart_threshold == 7
    assert configured.part_size == 5 * 1024 * 1024
    for config_overrides in (
        {"part_size": 5 * 1024 * 1024 - 1},
        {"multipart_threshold": 0},
    ):
        with pytest.raises(ValueError):
            make_config(**config_overrides)

    for kwargs in (
        {"part_size": 5 * 1024 * 1024 - 1},
        {"part_size": 0},
        {"part_size": True},
        {"part_size": "8388608"},
        {"multipart_threshold": 0},
        {"multipart_threshold": -1},
        {"multipart_threshold": True},
        {"multipart_threshold": "8388608"},
    ):
        with pytest.raises(ValueError):
            S3ObjectStore(make_config(), **kwargs)


def test_put_file_uses_single_put_below_threshold_and_single_part_multipart_at_threshold(
    tmp_path: Path,
):
    source = tmp_path / "small.bin"
    source.write_bytes(b"12345")
    handler = MemoryS3()
    with open_store(handler, multipart_threshold=6) as store:
        store.put_file("small.bin", source)
    assert [request.method for request in handler.requests] == ["PUT"]
    assert handler.objects["small.bin"]["data"] == b"12345"

    multipart_handler = MultipartS3()
    with open_store(
        multipart_handler, multipart_threshold=5, part_size=5 * 1024 * 1024
    ) as store:
        store.put_file("small.bin", source)
    assert [request.method for request in multipart_handler.requests] == [
        "POST",
        "PUT",
        "POST",
    ]
    complete = multipart_handler.requests[-1]
    root = ET.fromstring(complete.content)
    part_rows = list(root.findall("Part"))
    assert len(part_rows) == 1
    assert part_rows[0].findtext("PartNumber") == "1"
    assert part_rows[0].findtext("ETag") == '"part-1-etag"'
    assert multipart_handler.objects["small.bin"]["data"] == b"12345"


def test_put_file_multipart_uploads_parts_headers_xml_and_round_trips(tmp_path: Path):
    part_size = 5 * 1024 * 1024
    tail = b"tail-bytes"
    data = (b"a" * part_size) + tail
    source = tmp_path / "large.bin"
    source.write_bytes(data)
    handler = MultipartS3()
    with open_store(
        handler, multipart_threshold=part_size, part_size=part_size
    ) as store:
        store.put_file("big/blob.bin", source, content_type="application/octet-stream")

    assert [request.method for request in handler.requests] == [
        "POST",
        "PUT",
        "PUT",
        "POST",
    ]
    create, put1, put2, complete = handler.requests
    assert raw_query(create) == "uploads="
    assert create.headers["content-type"] == "application/octet-stream"
    assert dict(put1.url.params) == {"partNumber": "1", "uploadId": "upload-1"}
    assert dict(put2.url.params) == {"partNumber": "2", "uploadId": "upload-1"}
    assert put1.headers["content-length"] == str(part_size)
    assert put1.content == data[:part_size]
    assert put2.headers["content-length"] == str(len(tail))
    assert put2.content == tail
    assert dict(complete.url.params) == {"uploadId": "upload-1"}
    assert complete.headers["content-type"] == "application/xml"
    root = ET.fromstring(complete.content)
    assert root.tag == "CompleteMultipartUpload"
    parts = [
        (part.findtext("PartNumber"), part.findtext("ETag")) for part in root.findall("Part")
    ]
    assert parts == [("1", '"part-1-etag"'), ("2", '"part-2-etag"')]
    assert handler.objects["big/blob.bin"]["data"] == data
    assert handler.objects["big/blob.bin"]["content_type"] == "application/octet-stream"
    assert handler.aborted == []
    for request in handler.requests:
        verify_sigv4_request(request)


def test_put_file_multipart_aborts_on_part_and_complete_failure(tmp_path: Path):
    part_size = 5 * 1024 * 1024
    source = tmp_path / "large.bin"
    source.write_bytes((b"a" * part_size) + b"z" * 10)

    handler = MultipartS3()
    handler.fail_part = 2
    with (
        open_store(handler, multipart_threshold=1, part_size=part_size) as store,
        pytest.raises(ObjectStoreError) as excinfo,
    ):
        store.put_file("big/fail.bin", source)
    assert excinfo.value.status_code == 500
    assert handler.aborted == ["upload-1"]
    assert [request.method for request in handler.requests] == [
        "POST",
        "PUT",
        "PUT",
        "DELETE",
    ]
    assert dict(handler.requests[-1].url.params) == {"uploadId": "upload-1"}
    assert "big/fail.bin" not in handler.objects
    for request in handler.requests:
        verify_sigv4_request(request)

    complete_handler = MultipartS3()
    complete_handler.fail_complete = True
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"tiny")
    with (
        open_store(complete_handler, multipart_threshold=1, part_size=part_size) as store,
        pytest.raises(ObjectStoreError) as excinfo2,
    ):
        store.put_file("big/complete-fail.bin", tiny)
    assert excinfo2.value.status_code == 500
    assert complete_handler.aborted == ["upload-1"]
    assert [request.method for request in complete_handler.requests] == [
        "POST",
        "PUT",
        "POST",
        "DELETE",
    ]
    assert complete_handler.uploads == {}
    assert "big/complete-fail.bin" not in complete_handler.objects


def test_get_file_streams_chunks_atomically(tmp_path: Path):
    client = _StreamingClient()
    store = S3ObjectStore(make_config(), client=client, environ=default_env())
    destination = tmp_path / "out" / "blob.bin"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old-content")

    store.get_file("dir/stream.bin", destination)

    assert destination.read_bytes() == b"chunk-onechunk-twochunk-three"
    assert sorted(path.name for path in destination.parent.iterdir()) == ["blob.bin"]
    assert len(client.calls) == 1
    method, url, kwargs = client.calls[0]
    assert method == "GET"
    assert url == "https://s3.example.test/test-bucket/dir/stream.bin"
    assert "authorization" in kwargs["headers"]
    assert kwargs["headers"]["x-amz-content-sha256"] == EMPTY_SHA256


def test_get_file_stream_failure_is_atomic_and_redacts_transport_errors(tmp_path: Path):
    client = _StreamingClient(_RaisingStreamingResponse())
    store = S3ObjectStore(make_config(), client=client, environ=default_env())
    destination = tmp_path / "out.bin"
    destination.write_bytes(b"keep-me")

    with pytest.raises(ObjectStoreTimeoutError) as excinfo:
        store.get_file("dir/fail.bin", destination)

    assert destination.read_bytes() == b"keep-me"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.bin"]
    message = str(excinfo.value)
    assert SECRET_KEY not in message
    assert REDACTED in message


def test_get_file_falls_back_to_whole_bytes_client(tmp_path: Path):
    response = SimpleNamespace(status_code=200, content=b"whole-bytes-body", headers={})
    client = _WholeBytesClient(response)
    store = S3ObjectStore(make_config(), client=client, environ=default_env())
    target = tmp_path / "nested" / "file.bin"
    store.get_file("dir/file.bin", target)

    assert target.read_bytes() == b"whole-bytes-body"
    assert len(client.calls) == 1
    assert client.calls[0][0] == "GET"

    missing = SimpleNamespace(
        status_code=404, content=NOT_FOUND_XML.encode("utf-8"), headers={}
    )
    store2 = S3ObjectStore(
        make_config(), client=_WholeBytesClient(missing), environ=default_env()
    )
    absent = tmp_path / "nested" / "absent.bin"
    with pytest.raises(ObjectNotFoundError):
        store2.get_file("dir/absent.bin", absent)
    assert not absent.exists()


def test_get_range_sends_signed_range_header_and_validates_content_range():
    seen: list[Any] = []

    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(
            206,
            content=b"cdef",
            headers={"Content-Range": "bytes 2-5/10"},
        )

    with open_store(handler) as store:
        assert store.get_range("dir/file.bin", 2, 5) == b"cdef"

    assert len(seen) == 1
    request = seen[0]
    assert request.headers["range"] == "bytes=2-5"
    verify_sigv4_request(request)
    assert str(request.url) == "https://s3.example.test/test-bucket/dir/file.bin"


def test_get_range_validates_arguments_and_rejects_bad_responses():
    calls: list[Any] = []

    def handler(request: Any) -> Any:
        calls.append(request)
        return httpx.Response(
            200,
            content=b"abc",
            headers={"Content-Range": "bytes 0-2/3"},
        )

    with open_store(handler) as store:
        for args in (
            ("k", -1, 0),
            ("k", 0, -1),
            ("k", True, 1),
            ("k", 0, True),
            ("k", 1.5, 2),
            ("k", 5, 4),
            ("k", "0", 1),
        ):
            with pytest.raises(ValueError):
                store.get_range(*args)  # type: ignore[arg-type]
        assert calls == []
        with pytest.raises(ObjectStoreError) as excinfo:
            store.get_range("k", 0, 2)
        assert "206" in str(excinfo.value)

    def missing_range(request: Any) -> Any:
        return httpx.Response(206, content=b"ab")

    with (
        open_store(missing_range) as store,
        pytest.raises(ObjectStoreError, match="Content-Range"),
    ):
        store.get_range("k", 0, 1)

    def wrong_range(request: Any) -> Any:
        return httpx.Response(
            206, content=b"ab", headers={"Content-Range": "bytes 3-4/10"}
        )

    with open_store(wrong_range) as store, pytest.raises(ObjectStoreError):
        store.get_range("k", 0, 1)

    def short_range(request: Any) -> Any:
        return httpx.Response(
            206, content=b"a", headers={"Content-Range": "bytes 0-1/10"}
        )

    with open_store(short_range) as store, pytest.raises(ObjectStoreError):
        store.get_range("k", 0, 1)

    def leaky_range(request: Any) -> Any:
        return httpx.Response(
            206, content=b"a", headers={"Content-Range": f"bytes {SECRET_KEY}"}
        )

    with open_store(leaky_range) as store, pytest.raises(ObjectStoreError) as excinfo3:
        store.get_range("k", 0, 0)
    assert SECRET_KEY not in str(excinfo3.value)
    assert SECRET_KEY not in repr(excinfo3.value)


def test_retry_after_header_overrides_backoff_for_retryable_response():
    sleeps: list[float] = []
    responses = [
        httpx.Response(429, headers={"Retry-After": "3"}, text="slow down"),
        httpx.Response(200, content=b"ok"),
    ]

    def handler(request: Any) -> Any:
        return responses.pop(0)

    with open_store(handler, sleep=sleeps.append, max_retries=1) as store:
        assert store.get_bytes("key") == b"ok"
    assert sleeps == [3.0]
