"""Tests for the generic webhook notifier using httpx.MockTransport fakes."""

from __future__ import annotations

import builtins
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from struaxis.adapters.notify import (  # noqa: E402
    NotificationResult,
    WebhookConfig,
    WebhookConfigError,
    WebhookDeliveryError,
    WebhookError,
    WebhookNotifier,
)
from struaxis.adapters.notify import webhook as webhook_module  # noqa: E402
from struaxis.core.errors import AdapterUnavailableError, StruaxisError  # noqa: E402
from struaxis.redaction import REDACTED  # noqa: E402

SECRET = "webhook-secret-token-98765"
URL = f"https://hooks.example.test/services/T00000000/B00000000/{SECRET}"
HEADER_SECRET = "header-secret-value"


@contextmanager
def make_notifier(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    environ: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    **config_kwargs: Any,
) -> Iterator[tuple[WebhookNotifier, list[httpx.Request], list[float]]]:
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    with httpx.Client(transport=httpx.MockTransport(wrapped)) as http:
        config = WebhookConfig(**config_kwargs)
        sleeps: list[float] = []
        notifier = WebhookNotifier(
            config,
            client=http,
            sleep=sleeps.append,
            headers=headers,
            environ={} if environ is None else environ,
        )
        yield notifier, requests, sleeps


def _payload(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content.decode("utf-8"))


# ---------------------------------------------------------------------------
# Configuration validation and safe reprs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"url_env": ""},
        {"url_env": "   "},
        {"url": "file:///etc/passwd"},
        {"url": "not-a-url"},
        {"url": "https://"},
        {"url": "   "},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"max_attempts": 0},
        {"max_attempts": -2},
        {"max_attempts": 1.5},
        {"max_attempts": True},
        {"backoff_base": -0.1},
        {"backoff_base": float("nan")},
        {"backoff_max": -1.0},
        {"backoff_max": float("inf")},
        {"format": "teams"},
        {"headers": {"X-Test": 5}},
        {"headers": "not-a-mapping"},
        {"headers": {"": "value"}},
    ],
)
def test_webhook_config_validation(kwargs: dict[str, Any]):
    with pytest.raises(WebhookConfigError) as excinfo:
        WebhookConfig(**kwargs)
    assert isinstance(excinfo.value, StruaxisError)
    assert URL not in str(excinfo.value)


def test_webhook_config_defaults_and_headers_copy():
    config = WebhookConfig()
    assert config.url_env == "STRUAXIS_WEBHOOK_URL"
    assert config.url is None
    assert config.timeout == 10.0
    assert config.max_attempts == 3
    assert config.backoff_base == 0.5
    assert config.backoff_max == 8.0
    assert config.format == "generic"
    assert config.headers is None

    headers = {"X-One": "value"}
    config_with_headers = WebhookConfig(url=URL, headers=headers)
    headers["X-One"] = "changed"
    headers["X-Two"] = "added"
    assert dict(config_with_headers.headers or {}) == {"X-One": "value"}


def test_config_and_notifier_reprs_hide_url_and_header_values():
    headers = {"Authorization": f"Bearer {SECRET}", "X-Api-Key": HEADER_SECRET}
    config = WebhookConfig(url=URL, headers=headers)
    notifier = WebhookNotifier(config, headers={"X-Extra": "extra-secret-value"})
    for text in (repr(config), repr(notifier)):
        assert URL not in text
        assert SECRET not in text
        assert HEADER_SECRET not in text
        assert "extra-secret-value" not in text
        assert REDACTED in text
    assert notifier.config is config


def test_missing_webhook_url_env_raises_config_error_naming_only_env_var():
    config = WebhookConfig(url_env="CUSTOM_WEBHOOK_URL")
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as http:
        notifier = WebhookNotifier(config, client=http, environ={})
        with pytest.raises(WebhookConfigError) as excinfo:
            notifier.notify("evt")
    message = str(excinfo.value)
    assert "CUSTOM_WEBHOOK_URL" in message
    assert "https://" not in message
    assert "http://" not in message


def test_explicit_url_takes_precedence_over_environment():
    env = {"STRUAXIS_WEBHOOK_URL": "https://env.example.test/env-hook"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(handler, url=URL, environ=env) as (notifier, requests, sleeps):
        updates = requests
        result = notifier.notify("evt")
    assert result.delivered is True
    assert len(updates) == 1
    assert str(updates[0].url) == URL


def test_env_webhook_url_is_read_at_call_time(monkeypatch):
    monkeypatch.setenv("STRUAXIS_WEBHOOK_URL", "https://first.example.test/hook-one")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        notifier = WebhookNotifier(WebhookConfig(), client=http, sleep=lambda delay: None)
        try:
            assert notifier.notify("a").delivered is True
            assert "first.example.test" not in repr(notifier)
            monkeypatch.setenv("STRUAXIS_WEBHOOK_URL", "https://second.example.test/hook-two")
            assert notifier.notify("b").delivered is True
        finally:
            notifier.close()
    assert [str(request.url) for request in requests] == [
        "https://first.example.test/hook-one",
        "https://second.example.test/hook-two",
    ]
    assert "second.example.test" not in repr(notifier)


# ---------------------------------------------------------------------------
# Payload formats and redaction
# ---------------------------------------------------------------------------


def test_notify_generic_payload_shape_and_headers():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="ok")

    with make_notifier(handler, url=URL, format="generic") as (notifier, requests, sleeps):
        result = notifier.notify(
            "run.finished",
            run_id="run-1",
            status="succeeded",
            message="all good",
            metadata={"epochs": 3, "nested": {"labels": ["a"]}},
        )
    assert result == NotificationResult(delivered=True, status_code=200, attempts=1, error=None)
    assert sleeps == []
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == URL
    assert request.headers["content-type"] == "application/json"
    payload = _payload(request)
    assert payload["event"] == "run.finished"
    assert payload["run_id"] == "run-1"
    assert payload["status"] == "succeeded"
    assert payload["message"] == "all good"
    assert payload["metadata"] == {"epochs": 3, "nested": {"labels": ["a"]}}
    assert "fields" not in payload
    parsed = datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00"))
    assert parsed.tzinfo is not None


def test_notify_generic_defaults_empty_metadata_and_includes_fields():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(handler, url=URL) as (notifier, requests, sleeps):
        result = notifier.notify("evt", fields={"gpu": "A100"})
    assert result.delivered is True
    payload = _payload(requests[0])
    assert payload["metadata"] == {}
    assert payload["run_id"] is None
    assert payload["status"] is None
    assert payload["message"] is None
    assert payload["fields"] == {"gpu": "A100"}


def test_notify_slack_payload_is_text_summary():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(handler, url=URL, format="slack") as (notifier, requests, sleeps):
        result = notifier.notify(
            "training.done",
            run_id="run-7",
            status="succeeded",
            message="loss converged",
            metadata={"token": "secret-meta"},
        )
    assert result.delivered is True
    payload = _payload(requests[0])
    assert set(payload) == {"text"}
    text = payload["text"]
    assert "training.done" in text
    assert "run-7" in text
    assert "succeeded" in text
    assert "loss converged" in text
    assert "secret-meta" not in text


def test_notify_slack_text_redacts_message_and_url():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    message = f"failed posting to {URL} using {SECRET} token=inline-secret"
    with make_notifier(handler, url=URL, format="slack") as (notifier, requests, sleeps):
        result = notifier.notify("run.failed", message=message)
    assert result.delivered is True
    text = _payload(requests[0])["text"]
    assert URL not in text
    assert SECRET not in text
    assert "inline-secret" not in text
    assert REDACTED in text


def test_notify_discord_payload_is_content_summary_and_truncates():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    with make_notifier(handler, url=URL, format="discord") as (notifier, requests, sleeps):
        result = notifier.notify("eval.done", run_id="run-9", status="succeeded", message="m" * 3000)
    assert result.delivered is True
    assert result.status_code == 204
    payload = _payload(requests[0])
    assert set(payload) == {"content"}
    content = payload["content"]
    assert "eval.done" in content
    assert len(content) <= 2000
    assert content.endswith("...")


def test_notify_redacts_nested_metadata_message_fields_and_headers():
    secret_headers = {"X-Signature": HEADER_SECRET}
    metadata = {
        "token": "plain-token-value",
        "nested": {
            "api_key": "nested-api-key",
            "items": [
                {"password": "pw-value"},
                f"leaked {SECRET}",
                f"header {HEADER_SECRET}",
            ],
            "safe": "visible",
        },
        "authorization": "Bearer abc.def",
    }
    fields = {
        "secret": "field-secret",
        "gpu": "A100",
        "deep": {"private_key": "pk-value"},
    }
    message = f"delivery failed for {URL} using {SECRET} token=inline-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(
        handler, url=URL, format="generic", headers=secret_headers
    ) as (notifier, requests, sleeps):
        result = notifier.notify(
            "run.failed", message=message, metadata=metadata, fields=fields
        )
    assert result.delivered is True
    assert requests[0].headers["x-signature"] == HEADER_SECRET
    payload = _payload(requests[0])
    serialized = json.dumps(payload)
    for leaked in (
        URL,
        SECRET,
        "plain-token-value",
        "nested-api-key",
        "pw-value",
        "field-secret",
        "pk-value",
        "inline-secret",
        "abc.def",
        HEADER_SECRET,
    ):
        assert leaked not in serialized
    assert payload["metadata"]["token"] == REDACTED
    assert payload["metadata"]["nested"]["api_key"] == REDACTED
    assert payload["metadata"]["nested"]["items"][0]["password"] == REDACTED
    assert payload["metadata"]["nested"]["items"][1] == f"leaked {REDACTED}"
    assert payload["metadata"]["nested"]["items"][2] == f"header {REDACTED}"
    assert payload["metadata"]["nested"]["safe"] == "visible"
    assert payload["metadata"]["authorization"] == REDACTED
    assert payload["fields"]["secret"] == REDACTED
    assert payload["fields"]["gpu"] == "A100"
    assert payload["fields"]["deep"]["private_key"] == REDACTED
    assert REDACTED in payload["message"]
    assert "token=[REDACTED]" in payload["message"]


def test_notifier_headers_merge_and_override_config_headers():
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.headers))
        return httpx.Response(200)

    config = WebhookConfig(
        url=URL,
        headers={"X-One": "config-one", "X-Two": "config-two"},
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        notifier = WebhookNotifier(
            config,
            client=http,
            sleep=lambda delay: None,
            headers={"X-Two": "notifier-two", "X-Three": "notifier-three"},
            environ={},
        )
        try:
            assert notifier.notify("evt").delivered is True
        finally:
            notifier.close()
    headers = seen[0]
    assert headers["x-one"] == "config-one"
    assert headers["x-two"] == "notifier-two"
    assert headers["x-three"] == "notifier-three"
    assert headers["content-type"] == "application/json"


def test_notify_run_sends_run_status_event():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(handler, url=URL, format="generic") as (notifier, requests, sleeps):
        result = notifier.notify_run(
            "run-42",
            "failed",
            message="oops",
            metadata={"token": "secret", "attempt": 2},
        )
    assert result.delivered is True
    payload = _payload(requests[0])
    assert payload["event"] == "run.status"
    assert payload["run_id"] == "run-42"
    assert payload["status"] == "failed"
    assert payload["message"] == "oops"
    assert payload["metadata"] == {"token": REDACTED, "attempt": 2}


def test_notify_validates_arguments_before_request():
    called: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(200)

    with make_notifier(handler, url=URL) as (notifier, requests, sleeps):
        with pytest.raises(WebhookConfigError):
            notifier.notify("")
        with pytest.raises(WebhookConfigError):
            notifier.notify("evt", metadata=["not", "mapping"])
        with pytest.raises(WebhookConfigError):
            notifier.notify("evt", metadata={"bad": object()})
    assert called == []
    assert requests == []


# ---------------------------------------------------------------------------
# Retries, backoff, and failure results
# ---------------------------------------------------------------------------


def test_notify_retries_500_then_succeeds_with_exponential_backoff():
    responses = [httpx.Response(500, text="boom"), httpx.Response(200, text="ok")]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_notifier(
        handler, url=URL, max_attempts=3, backoff_base=0.5, backoff_max=8.0
    ) as (notifier, requests, sleeps):
        result = notifier.notify("evt")
    assert result == NotificationResult(delivered=True, status_code=200, attempts=2, error=None)
    assert len(requests) == 2
    assert sleeps == [0.5]


def test_notify_retries_429_and_honors_numeric_retry_after():
    responses = [
        httpx.Response(429, headers={"Retry-After": "1.25"}),
        httpx.Response(200),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_notifier(handler, url=URL, max_attempts=3, backoff_base=0.5) as (
        notifier,
        requests,
        sleeps,
    ):
        result = notifier.notify("evt")
    assert result.delivered is True
    assert result.attempts == 2
    assert len(requests) == 2
    assert sleeps == [1.25]


def test_notify_ignores_non_numeric_retry_after():
    responses = [
        httpx.Response(503, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
        httpx.Response(200),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_notifier(handler, url=URL, max_attempts=3, backoff_base=0.5) as (
        notifier,
        requests,
        sleeps,
    ):
        result = notifier.notify("evt")
    assert result.delivered is True
    assert result.attempts == 2
    assert sleeps == [0.5]


def test_notify_exhausts_retries_with_backoff_cap_and_returns_failure_result():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    with make_notifier(
        handler, url=URL, max_attempts=3, backoff_base=0.5, backoff_max=0.75
    ) as (notifier, requests, sleeps):
        result = notifier.notify("evt")
    assert result.delivered is False
    assert result.status_code == 503
    assert result.attempts == 3
    assert result.error is not None
    assert "503" in result.error
    assert len(requests) == 3
    assert sleeps == [0.5, 0.75]
    assert URL not in repr(result)
    assert SECRET not in repr(result)


def test_notify_retries_transport_errors_then_succeeds():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(202, text="accepted")

    with make_notifier(handler, url=URL, max_attempts=3, backoff_base=0.25) as (
        notifier,
        requests,
        sleeps,
    ):
        result = notifier.notify("evt")
    assert result.delivered is True
    assert result.status_code == 202
    assert result.attempts == 2
    assert calls["count"] == 2
    assert sleeps == [0.25]


def test_notify_transport_error_exhaustion_redacts_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed {URL} header {SECRET}", request=request)

    with make_notifier(handler, url=URL, max_attempts=2, backoff_base=0.1) as (
        notifier,
        requests,
        sleeps,
    ):
        result = notifier.notify("evt")
    assert result.delivered is False
    assert result.status_code is None
    assert result.attempts == 2
    assert result.error is not None
    assert URL not in result.error
    assert SECRET not in result.error
    assert "hooks.example.test" not in result.error
    assert sleeps == [0.1]
    assert len(requests) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_notify_does_not_retry_non_retryable_4xx(status: int):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="nope")

    with make_notifier(handler, url=URL, max_attempts=3) as (notifier, requests, sleeps):
        result = notifier.notify("evt")
    assert result.delivered is False
    assert result.status_code == status
    assert result.attempts == 1
    assert result.error is not None
    assert str(status) in result.error
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [408, 425])
def test_notify_retries_408_and_425(status: int):
    responses = [httpx.Response(status), httpx.Response(200)]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_notifier(handler, url=URL, max_attempts=3, backoff_base=0.2) as (
        notifier,
        requests,
        sleeps,
    ):
        result = notifier.notify("evt")
    assert result.delivered is True
    assert result.attempts == 2
    assert len(requests) == 2
    assert sleeps == [0.2]


def test_notify_or_raise_returns_result_or_raises_redacted_error():
    def ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with make_notifier(ok, url=URL) as (notifier, requests, sleeps):
        result = notifier.notify_or_raise("evt", run_id="r1", status="ok")
    assert result.delivered is True

    def bad(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text=f"bad {URL} {SECRET}")

    with (
        make_notifier(bad, url=URL, max_attempts=3) as (notifier, requests, sleeps),
        pytest.raises(WebhookDeliveryError) as excinfo,
    ):
        notifier.notify_or_raise("evt", message=f"failed {SECRET}")
    error = excinfo.value
    assert isinstance(error, WebhookError)
    assert isinstance(error, StruaxisError)
    message = str(error)
    assert "400" in message
    assert URL not in message
    assert SECRET not in message
    assert URL not in repr(error)
    assert SECRET not in repr(error)
    assert error.status_code == 400
    assert error.attempts == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# Client ownership and lazy httpx import
# ---------------------------------------------------------------------------


def test_injected_client_is_not_closed():
    class FakeResponse:
        status_code = 200
        headers: dict[str, str] = {}
        text = "ok"

    class FakeClient:
        def __init__(self) -> None:
            self.close_calls = 0
            self.posts: list[dict[str, Any]] = []

        def post(self, url: str, *, json: Any = None, headers: Any = None) -> FakeResponse:
            self.posts.append({"url": url, "json": json, "headers": headers})
            return FakeResponse()

        def close(self) -> None:
            self.close_calls += 1

    client = FakeClient()
    notifier = WebhookNotifier(
        WebhookConfig(url=URL), client=client, sleep=lambda delay: None, environ={}
    )
    try:
        assert notifier.notify("evt").delivered is True
        assert client.posts[0]["url"] == URL
        notifier.close()
        notifier.close()
    finally:
        notifier.close()
    assert client.close_calls == 0


def test_injected_client_works_when_httpx_import_is_blocked(monkeypatch):
    def blocked() -> Any:
        raise AssertionError("_load_httpx must not be called for an injected client")

    monkeypatch.setattr(webhook_module, "_load_httpx", blocked)

    class FakeResponse:
        status_code = 200
        headers: dict[str, str] = {}
        text = "ok"

    class FakeClient:
        def post(self, url: str, *, json: Any = None, headers: Any = None) -> FakeResponse:
            return FakeResponse()

    notifier = WebhookNotifier(
        WebhookConfig(url=URL), client=FakeClient(), sleep=lambda delay: None, environ={}
    )
    assert notifier.notify("evt").delivered is True


def test_owned_httpx_client_is_lazy_and_closed_on_close_and_context_exit(monkeypatch):
    created: list[Any] = []

    class FakeResponse:
        status_code = 200
        headers: dict[str, str] = {}
        text = "ok"

    class FakeHTTPClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout
            self.closed = 0
            self.requests: list[dict[str, Any]] = []
            created.append(self)

        def post(self, url: str, *, json: Any = None, headers: Any = None) -> FakeResponse:
            self.requests.append({"url": url, "json": json, "headers": headers})
            return FakeResponse()

        def close(self) -> None:
            self.closed += 1

    class FakeHttpx:
        Client = FakeHTTPClient

    monkeypatch.setattr(webhook_module, "_load_httpx", lambda: FakeHttpx)
    notifier = WebhookNotifier(
        WebhookConfig(url=URL, timeout=7.5), sleep=lambda delay: None, environ={}
    )
    assert created == []
    assert SECRET not in repr(notifier)
    assert URL not in repr(notifier)

    result = notifier.notify("evt")
    assert result.delivered is True
    assert len(created) == 1
    assert created[0].timeout == 7.5
    assert created[0].requests[0]["url"] == URL
    assert created[0].requests[0]["json"]["event"] == "evt"

    notifier.close()
    assert created[0].closed == 1
    notifier.close()
    assert created[0].closed == 1

    with notifier:
        assert notifier.notify("evt2").delivered is True
        assert len(created) == 2
        assert created[1].closed == 0
    assert created[1].closed == 1


def test_httpx_is_optional_and_imported_lazily(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "httpx":
            raise ImportError("httpx is unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    notifier = WebhookNotifier(WebhookConfig(url=URL), environ={})
    with pytest.raises(AdapterUnavailableError) as excinfo:
        notifier.notify("evt")
    message = str(excinfo.value)
    assert "httpx" in message
    assert "struaxis[http]" in message
    assert "pip install" in message
    assert URL not in message
    assert SECRET not in message
