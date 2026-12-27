"""Tests for the optional Vast.ai lifecycle adapter and budget guardrails."""

from __future__ import annotations

import builtins
import json
import logging
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from struaxis.adapters.vast import (
    BudgetPolicy,
    GuardDecision,
    VastAccount,
    VastAPIError,
    VastClient,
    VastConfigError,
    VastCreditError,
    VastCreditGuard,
    VastGuardError,
    VastInstance,
    VastNotFoundError,
    VastTimeoutError,
)
from struaxis.adapters.vast import client as vast_client_module
from struaxis.core.errors import AdapterUnavailableError, StruaxisError

httpx = pytest.importorskip("httpx")

SECRET = "vast-secret-token-12345"


class RecordingLedger:
    """Minimal duck-typed ledger that records lease lifecycle calls."""

    def __init__(self) -> None:
        self.upserts: list[tuple[str, dict[str, Any]]] = []
        self.releases: list[tuple[str, dict[str, Any]]] = []

    def upsert_lease(self, lease_key: str, **kwargs: Any) -> None:
        self.upserts.append((lease_key, kwargs))

    def release_lease(self, lease_key: str, **kwargs: Any) -> None:
        self.releases.append((lease_key, kwargs))


def _make_client(
    handler: Any,
    *,
    environ: dict[str, str] | None = None,
    ledger: Any = None,
    **kwargs: Any,
) -> tuple[VastClient, httpx.Client]:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    env = {"VAST_API_KEY": SECRET} if environ is None else environ
    return VastClient(client=http, environ=env, ledger=ledger, **kwargs), http


def _record(request: httpx.Request) -> dict[str, Any]:
    return {
        "method": request.method,
        "url": str(request.url),
        "headers": dict(request.headers),
        "body": request.content.decode("utf-8") if request.content else "",
    }


def test_vast_instance_from_api_maps_fields_and_fallbacks():
    payload = {
        "id": 123,
        "actual_status": "running",
        "cur_state": "stopped",
        "gpu_name": "RTX 4090",
        "dph_total": "0.25",
        "ssh_host": "ssh.example.test",
        "public_ipaddr": "203.0.113.5",
        "ssh_port": "2222",
        "extra": "kept-in-raw-only",
    }
    instance = VastInstance.from_api(payload)

    assert instance.id == 123
    assert instance.status == "running"
    assert instance.gpu_name == "RTX 4090"
    assert instance.hourly_cost == 0.25
    assert instance.ssh_host == "ssh.example.test"
    assert instance.ssh_port == 2222
    assert instance.raw == payload
    assert "kept-in-raw-only" not in repr(instance)

    fallback = VastInstance.from_api(
        {"id": 7, "cur_state": "loading", "public_ipaddr": "198.51.100.8", "dph_total": None}
    )
    assert fallback.status == "loading"
    assert fallback.hourly_cost is None
    assert fallback.gpu_name is None
    assert fallback.ssh_host == "198.51.100.8"
    assert fallback.ssh_port is None

    status_only = VastInstance.from_api({"id": 8, "status": "exited"})
    assert status_only.status == "exited"

    with pytest.raises(VastAPIError):
        VastInstance.from_api({"actual_status": "running"})

    with pytest.raises(VastAPIError):
        VastInstance.from_api("not-a-dict")


def test_account_and_get_credit_parse_response_and_request():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if len(requests) == 1:
            return httpx.Response(200, json={"credit": "12.5", "balance": 3.25, "email": "a@b.test"})
        return httpx.Response(200, json={"credit": 7})

    client, _ = _make_client(handler)

    account = client.account()
    assert isinstance(account, VastAccount)
    assert account.credit == 12.5
    assert account.balance == 3.25
    assert account.raw["email"] == "a@b.test"
    assert "a@b.test" not in repr(account)

    assert client.get_credit() == 7.0

    assert len(requests) == 2
    first = requests[0]
    assert first["method"] == "GET"
    assert first["url"] == "https://console.vast.ai/api/v0/users/current/"
    assert first["headers"].get("authorization") == f"Bearer {SECRET}"
    assert first["body"] == ""


def test_account_handles_user_envelope_and_missing_balance():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"user": {"credit": 4.5}})

    client, _ = _make_client(handler)
    account = client.account()
    assert account.credit == 4.5
    assert account.balance is None


def test_account_missing_or_invalid_credit_raises_api_error():
    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"balance": 1.0})

    client, _ = _make_client(missing)
    with pytest.raises(VastAPIError, match="credit"):
        client.account()

    def invalid(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"credit": "not-a-number"})

    client, _ = _make_client(invalid)
    with pytest.raises(VastAPIError, match="credit"):
        client.account()


def test_list_instances_handles_wrapped_and_raw_lists():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "instances": [
                        {"id": 1, "actual_status": "running", "dph_total": 0.2, "gpu_name": "A"},
                        {"id": 2, "cur_state": "loading", "dph_total": 0.3},
                    ]
                },
            )
        return httpx.Response(200, json=[{"id": 3, "status": "exited"}])

    requests: list[dict[str, Any]] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return handler(request)

    client, _ = _make_client(recording_handler)

    first = client.list_instances()
    assert [inst.id for inst in first] == [1, 2]
    assert first[0].status == "running"
    assert first[0].hourly_cost == 0.2
    assert first[1].status == "loading"

    second = client.list_instances()
    assert [inst.id for inst in second] == [3]
    assert second[0].status == "exited"

    assert all(req["method"] == "GET" for req in requests)
    assert all(req["url"] == "https://console.vast.ai/api/v0/instances/" for req in requests)


def test_list_instances_invalid_shape_raises_api_error():
    client, _ = _make_client(lambda request: httpx.Response(200, json={"unexpected": []}))
    with pytest.raises(VastAPIError, match="instances"):
        client.list_instances()


def test_get_instance_found_and_missing():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "instances": [
                    {"id": 1, "actual_status": "running", "dph_total": 0.4},
                    {"id": 2, "actual_status": "loading", "dph_total": 0.5},
                ]
            },
        )

    client, _ = _make_client(handler)
    instance = client.get_instance(2)
    assert instance.id == 2
    assert instance.status == "loading"
    assert instance.hourly_cost == 0.5

    with pytest.raises(VastNotFoundError) as excinfo:
        client.get_instance(99)
    assert excinfo.value.status_code == 404
    assert "99" in str(excinfo.value)


def test_start_instance_put_body_and_ledger():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json={"success": True, "instance_id": 42})

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)

    result = client.start_instance(42)

    assert result == {"success": True, "instance_id": 42}
    assert len(requests) == 1
    req = requests[0]
    assert req["method"] == "PUT"
    assert req["url"] == "https://console.vast.ai/api/v0/instances/42/"
    assert req["headers"].get("authorization") == f"Bearer {SECRET}"
    assert req["headers"].get("content-type", "").startswith("application/json")
    assert json.loads(req["body"]) == {"state": "running"}
    assert SECRET not in req["body"]
    assert ledger.upserts == [
        ("vast:42", {"provider": "vast", "instance_id": "42", "status": "starting"})
    ]
    assert ledger.releases == []


def test_stop_instance_put_body_and_ledger():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json={"success": True})

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)

    result = client.stop_instance(42)

    assert result == {"success": True}
    req = requests[0]
    assert req["method"] == "PUT"
    assert req["url"] == "https://console.vast.ai/api/v0/instances/42/"
    assert req["headers"].get("authorization") == f"Bearer {SECRET}"
    assert json.loads(req["body"]) == {"state": "stopped"}
    assert ledger.upserts == []
    assert ledger.releases == [("vast:42", {"status": "stopped"})]


def test_start_and_stop_work_without_ledger():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True})

    client, _ = _make_client(handler)
    assert client.start_instance(5) == {"success": True}
    assert client.stop_instance(5) == {"success": True}


def test_missing_api_key_raises_config_error_at_request_time():
    called = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(200, json={"credit": 10.0})

    client, _ = _make_client(handler, environ={})
    with pytest.raises(VastConfigError, match="VAST_API_KEY"):
        client.account()
    assert called["count"] == 0

    whitespace, _ = _make_client(handler, environ={"VAST_API_KEY": "   "})
    with pytest.raises(VastConfigError):
        whitespace.get_credit()

    custom, _ = _make_client(handler, environ={"VAST_API_KEY": SECRET}, api_key_env="CUSTOM_VAST_KEY")
    with pytest.raises(VastConfigError, match="CUSTOM_VAST_KEY"):
        custom.account()
    assert called["count"] == 0


def test_api_key_read_at_request_time_and_never_in_repr():
    env: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {SECRET}"
        return httpx.Response(200, json={"credit": 10.0})

    client, _ = _make_client(handler, environ=env)
    assert SECRET not in repr(client)
    assert "VAST_API_KEY" in repr(client)

    with pytest.raises(VastConfigError):
        client.get_credit()

    env["VAST_API_KEY"] = SECRET
    assert client.get_credit() == 10.0


def test_api_key_reads_os_environ_at_request_time(monkeypatch):
    monkeypatch.delenv("VAST_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {SECRET}"
        return httpx.Response(200, json={"credit": 10.0})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = VastClient(client=http)
    with pytest.raises(VastConfigError, match="VAST_API_KEY"):
        client.get_credit()
    monkeypatch.setenv("VAST_API_KEY", SECRET)
    assert client.get_credit() == 10.0


def test_custom_api_key_env_name_is_used():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer custom-secret"
        return httpx.Response(200, json={"credit": 10.0})

    client, _ = _make_client(
        handler,
        environ={"CUSTOM_VAST_KEY": "custom-secret"},
        api_key_env="CUSTOM_VAST_KEY",
    )
    assert client.get_credit() == 10.0


def test_http_401_error_redacts_secret_and_includes_status():
    body = {"error": "unauthorized", "echo": f"Bearer {SECRET}", "raw_key": SECRET}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json=body)

    client, _ = _make_client(handler)
    with pytest.raises(VastAPIError) as excinfo:
        client.account()

    err = excinfo.value
    assert not isinstance(err, VastNotFoundError)
    assert err.status_code == 401
    message = str(err)
    assert "401" in message
    assert SECRET not in message
    assert "[REDACTED]" in message


def test_http_error_json_body_redacts_secret_named_fields():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"api_key": "other-secret-value", "error": "denied"})

    client, _ = _make_client(handler)
    with pytest.raises(VastAPIError) as excinfo:
        client.account()

    err = excinfo.value
    assert err.status_code == 403
    assert "other-secret-value" not in str(err)
    assert "denied" in str(err)
    assert "[REDACTED]" in str(err)


def test_http_404_error_raises_not_found_and_redacts_secret():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text=f"missing instance; api_key={SECRET}")

    client, _ = _make_client(handler)
    with pytest.raises(VastNotFoundError) as excinfo:
        client.stop_instance(123)

    err = excinfo.value
    assert isinstance(err, VastAPIError)
    assert err.status_code == 404
    assert "404" in str(err)
    assert SECRET not in str(err)
    assert "[REDACTED]" in str(err)


def test_api_error_constructor_redacts_common_secret_patterns():
    err = VastAPIError("request failed with Bearer abc123.def456 and token=xyz999", status_code=500)
    assert err.status_code == 500
    text = str(err)
    assert "abc123" not in text
    assert "xyz999" not in text
    assert "[REDACTED]" in text


def test_http_timeout_and_connection_errors_are_mapped():
    class RaisingTransport(httpx.BaseTransport):
        def __init__(self, factory: Any) -> None:
            self.factory = factory
            self.calls = 0

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            self.calls += 1
            raise self.factory(request)

    http = httpx.Client(
        transport=RaisingTransport(lambda request: httpx.ReadTimeout("timed out", request=request))
    )
    client = VastClient(client=http, environ={"VAST_API_KEY": SECRET})
    with pytest.raises(VastTimeoutError) as excinfo:
        client.get_credit()
    assert isinstance(excinfo.value, VastAPIError)
    assert excinfo.value.status_code is None
    assert SECRET not in str(excinfo.value)

    http2 = httpx.Client(
        transport=RaisingTransport(
            lambda request: httpx.ConnectError(f"refused Bearer {SECRET}", request=request)
        )
    )
    client2 = VastClient(client=http2, environ={"VAST_API_KEY": SECRET})
    with pytest.raises(VastAPIError) as excinfo2:
        client2.get_credit()
    assert not isinstance(excinfo2.value, VastTimeoutError)
    assert SECRET not in str(excinfo2.value)
    assert "[REDACTED]" in str(excinfo2.value)


def test_wait_ready_polls_until_running_without_starting(monkeypatch):
    requests: list[dict[str, Any]] = []
    statuses = ["loading", "loading", "running"]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        status = statuses[min(len(requests) - 1, len(statuses) - 1)]
        return httpx.Response(
            200,
            json={
                "instances": [
                    {
                        "id": 5,
                        "actual_status": status,
                        "dph_total": 0.4,
                        "ssh_host": "gpu.example.test",
                        "ssh_port": 22,
                    }
                ]
            },
        )

    clock = {"now": 100.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(vast_client_module.time, "monotonic", fake_monotonic)

    client, _ = _make_client(handler, sleep=fake_sleep)
    instance = client.wait_ready(5, timeout=60.0, poll_interval=5.0)

    assert instance.id == 5
    assert instance.status == "running"
    assert instance.ssh_host == "gpu.example.test"
    assert instance.ssh_port == 22
    assert sleeps == [5.0, 5.0]
    assert len(requests) == 3
    assert all(req["method"] == "GET" for req in requests)
    assert all(req["url"].endswith("/instances/") for req in requests)


def test_wait_ready_method_sleep_overrides_constructor(monkeypatch):
    responses = iter(["created", "running"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"instances": [{"id": 9, "actual_status": next(responses)}]})

    clock = {"now": 0.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(vast_client_module.time, "monotonic", fake_monotonic)

    def unexpected_constructor_sleep(seconds: float) -> None:
        raise AssertionError(f"constructor sleep should not be used: {seconds}")

    client, _ = _make_client(handler, sleep=unexpected_constructor_sleep)
    instance = client.wait_ready(9, timeout=30.0, poll_interval=2.5, sleep=fake_sleep)
    assert instance.status == "running"
    assert sleeps == [2.5]


def test_wait_ready_timeout_raises_vast_timeout_error(monkeypatch):
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json={"instances": [{"id": 5, "actual_status": "loading"}]})

    clock = {"now": 0.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(vast_client_module.time, "monotonic", fake_monotonic)

    client, _ = _make_client(handler)
    with pytest.raises(VastTimeoutError) as excinfo:
        client.wait_ready(5, timeout=10.0, poll_interval=4.0, sleep=fake_sleep)

    assert SECRET not in str(excinfo.value)
    assert "5" in str(excinfo.value)
    assert sleeps == [4.0, 4.0, 2.0]
    assert len(requests) == 4
    assert all(req["method"] == "GET" for req in requests)


def test_wait_ready_zero_timeout_polls_once_and_does_not_sleep(monkeypatch):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json={"instances": [{"id": 5, "actual_status": "loading"}]})

    monkeypatch.setattr(vast_client_module.time, "monotonic", lambda: 50.0)
    client, _ = _make_client(handler)
    sleeps: list[float] = []
    with pytest.raises(VastTimeoutError):
        client.wait_ready(5, timeout=0.0, poll_interval=5.0, sleep=sleeps.append)
    assert calls["count"] == 1
    assert sleeps == []


def test_httpx_is_optional_and_imported_lazily(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "httpx":
            raise ImportError("httpx is unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    client = VastClient(environ={"VAST_API_KEY": SECRET})

    with pytest.raises(AdapterUnavailableError) as excinfo:
        client.get_credit()

    message = str(excinfo.value)
    assert "struaxis[http]" in message
    assert "pip install" in message
    assert SECRET not in message


def test_owned_client_is_lazily_created_with_base_url_and_timeout(monkeypatch):
    created: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200
        text = '{"credit": 10.0}'

        def json(self) -> dict[str, Any]:
            return {"credit": 10.0}

    class FakeHTTPClient:
        def __init__(self, *, base_url: str, timeout: float) -> None:
            self.base_url = base_url
            self.timeout = timeout
            self.closed = 0
            created.append({"base_url": base_url, "timeout": timeout, "instance": self})

        def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            requests.append({"method": method, "url": url, "kwargs": kwargs})
            return FakeResponse()

        def close(self) -> None:
            self.closed += 1

    class FakeHttpx:
        Client = FakeHTTPClient

    monkeypatch.setattr(vast_client_module, "_load_httpx", lambda: FakeHttpx)

    client = VastClient(
        base_url="https://example.test/api/v0/",
        timeout=12.5,
        environ={"VAST_API_KEY": SECRET},
    )
    assert created == []
    assert SECRET not in repr(client)

    assert client.get_credit() == 10.0
    assert len(created) == 1
    assert created[0]["base_url"] == "https://example.test/api/v0"
    assert created[0]["timeout"] == 12.5
    assert requests[0]["url"] == "https://example.test/api/v0/users/current/"
    assert requests[0]["kwargs"]["headers"]["Authorization"] == f"Bearer {SECRET}"

    assert client.get_credit() == 10.0
    assert len(created) == 1

    client.close()
    assert created[0]["instance"].closed == 1
    client.close()
    assert created[0]["instance"].closed == 1


def test_owned_client_context_manager_closes_but_injected_client_is_not_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeResponse:
        status_code = 200
        text = '{"credit": 10.0}'

        def json(self) -> dict[str, Any]:
            return {"credit": 10.0}

    class FakeHTTPClient:
        instances: list[FakeHTTPClient] = []

        def __init__(self, *, base_url: str, timeout: float) -> None:
            self.closed = 0
            FakeHTTPClient.instances.append(self)

        def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            return FakeResponse()

        def close(self) -> None:
            self.closed += 1

    class FakeHttpx:
        Client = FakeHTTPClient

    # Injected real httpx client configured with MockTransport is never closed by VastClient.
    class TrackingClient(httpx.Client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    injected = TrackingClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"credit": 10.0}))
    )
    injected_vast = VastClient(client=injected, environ={"VAST_API_KEY": SECRET})
    injected_vast.close()
    assert injected.close_calls == 0
    with injected_vast as entered:
        assert entered is injected_vast
        assert entered.get_credit() == 10.0
    assert injected.close_calls == 0
    injected.close()

    # Owned clients are closed on close() and __exit__.
    monkeypatch.setattr(vast_client_module, "_load_httpx", lambda: FakeHttpx)
    FakeHTTPClient.instances.clear()
    owned = VastClient(base_url="https://console.vast.ai/api/v0/", environ={"VAST_API_KEY": SECRET})
    with owned:
        assert owned.get_credit() == 10.0
    assert len(FakeHTTPClient.instances) == 1
    assert FakeHTTPClient.instances[0].closed == 1


def test_adapter_import_does_not_import_httpx_eagerly():
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("VAST_API_KEY", None)
    code = "import sys; import struaxis.adapters.vast; assert 'httpx' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


class FakeVastClient:
    """Strict fake client for guard unit tests."""

    def __init__(
        self,
        *,
        credit: float = 10.0,
        instances: dict[int, VastInstance] | None = None,
        credit_error: Exception | None = None,
    ) -> None:
        self.credit = credit
        self.instances = dict(instances or {})
        self.credit_error = credit_error
        self.credit_calls = 0
        self.instance_calls: list[int] = []
        self.starts: list[int] = []
        self.stops: list[int] = []

    def get_credit(self) -> float:
        self.credit_calls += 1
        if self.credit_error is not None:
            raise self.credit_error
        return self.credit

    def get_instance(self, instance_id: int) -> VastInstance:
        self.instance_calls.append(instance_id)
        if instance_id not in self.instances:
            raise VastNotFoundError(
                f"Vast.ai instance {instance_id} was not found", status_code=404
            )
        return self.instances[instance_id]

    def start_instance(self, instance_id: int) -> dict[str, Any]:
        self.starts.append(instance_id)
        return {"success": True}

    def stop_instance(self, instance_id: int) -> dict[str, Any]:
        self.stops.append(instance_id)
        return {"success": True}


class ExplodingVastClient:
    """Any client attribute access during local-only checks fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"client method {name!r} should not be called")


def test_budget_policy_defaults_frozen_and_validates_non_negative():
    policy = BudgetPolicy()
    assert policy.min_credit_usd == 5.0
    assert policy.max_hourly_usd == 2.0
    assert policy.max_runtime_hours == 6.0
    assert policy.max_total_usd is None

    with pytest.raises(FrozenInstanceError):
        policy.min_credit_usd = 1.0  # type: ignore[misc]

    zero = BudgetPolicy(min_credit_usd=0, max_hourly_usd=0, max_runtime_hours=0, max_total_usd=0)
    assert zero.max_total_usd == 0

    for field_name in ("min_credit_usd", "max_hourly_usd", "max_runtime_hours", "max_total_usd"):
        with pytest.raises(ValueError, match=field_name):
            BudgetPolicy(**{field_name: -0.01})  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        BudgetPolicy(max_hourly_usd=float("nan"))
    with pytest.raises(ValueError):
        BudgetPolicy(max_total_usd=float("inf"))


def test_preflight_credit_only_allows_and_reports_credit():
    fake = FakeVastClient(credit=10.0)
    guard = VastCreditGuard(fake)

    decision = guard.preflight()
    assert isinstance(decision, GuardDecision)
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.credit_usd == 10.0
    assert decision.hourly_cost_usd is None
    assert decision.estimated_max_cost_usd is None
    assert fake.credit_calls == 1
    assert fake.instance_calls == []
    assert fake.starts == []
    assert fake.stops == []

    with_cost = guard.preflight(hourly_cost=1.0)
    assert with_cost.allowed is True
    assert with_cost.hourly_cost_usd == 1.0
    assert with_cost.estimated_max_cost_usd == 6.0
    assert fake.instance_calls == []


def test_preflight_can_fetch_credit_via_account_fallback():
    class AccountOnlyClient:
        def __init__(self) -> None:
            self.calls = 0

        def account(self) -> VastAccount:
            self.calls += 1
            return VastAccount(credit=9.5)

    fake = AccountOnlyClient()
    guard = VastCreditGuard(fake)

    decision = guard.preflight(hourly_cost=1.0)
    assert decision.allowed is True
    assert decision.credit_usd == 9.5
    assert fake.calls == 1


def test_preflight_rejects_low_credit_and_require_preflight_raises():
    fake = FakeVastClient(credit=4.99)
    guard = VastCreditGuard(fake, BudgetPolicy(min_credit_usd=5.0))

    decision = guard.preflight(instance_id=1, hourly_cost=0.5)
    assert decision.allowed is False
    assert decision.credit_usd == 4.99
    assert decision.reasons
    assert any("credit" in reason.lower() for reason in decision.reasons)
    assert decision.hourly_cost_usd == 0.5
    assert decision.estimated_max_cost_usd == 3.0

    with pytest.raises(VastCreditError) as excinfo:
        guard.require_preflight(instance_id=1, hourly_cost=0.5)
    err = excinfo.value
    assert isinstance(err, VastGuardError)
    assert isinstance(err, StruaxisError)
    assert "credit" in str(err).lower()
    assert err.decision == decision
    assert fake.starts == []
    assert fake.stops == []


def test_require_preflight_returns_allowed_decision():
    fake = FakeVastClient(credit=10.0)
    guard = VastCreditGuard(fake)

    decision = guard.require_preflight(hourly_cost=1.0)
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.estimated_max_cost_usd == 6.0


def test_preflight_uses_instance_hourly_cost_without_mutating_instance():
    fake = FakeVastClient(
        credit=10.0,
        instances={1: VastInstance(id=1, status="stopped", hourly_cost=1.5)},
    )
    guard = VastCreditGuard(fake, BudgetPolicy(max_hourly_usd=2.0, max_runtime_hours=6.0))

    decision = guard.preflight(instance_id=1)
    assert decision.allowed is True
    assert decision.hourly_cost_usd == 1.5
    assert decision.estimated_max_cost_usd == 9.0
    assert fake.instance_calls == [1]
    assert fake.starts == []
    assert fake.stops == []


def test_preflight_rejects_unknown_high_and_negative_hourly_cost():
    fake = FakeVastClient(
        credit=10.0,
        instances={1: VastInstance(id=1, status="stopped", hourly_cost=None)},
    )
    guard = VastCreditGuard(fake)

    unknown = guard.preflight(instance_id=1)
    assert unknown.allowed is False
    assert unknown.hourly_cost_usd is None
    assert unknown.estimated_max_cost_usd is None
    assert any("hourly" in reason.lower() for reason in unknown.reasons)

    high = guard.preflight(hourly_cost=2.5)
    assert high.allowed is False
    assert high.hourly_cost_usd == 2.5
    assert any("hourly" in reason.lower() for reason in high.reasons)

    negative = guard.preflight(hourly_cost=-1.0)
    assert negative.allowed is False
    assert any("non-negative" in reason.lower() for reason in negative.reasons)

    explicit = guard.preflight(instance_id=1, hourly_cost=1.0)
    assert explicit.allowed is True
    assert fake.instance_calls == [1]


def test_preflight_enforces_estimated_max_total_budget():
    fake = FakeVastClient(credit=10.0)
    policy = BudgetPolicy(max_hourly_usd=5.0, max_runtime_hours=6.0, max_total_usd=5.0)
    guard = VastCreditGuard(fake, policy)

    denied = guard.preflight(hourly_cost=1.0)
    assert denied.allowed is False
    assert denied.estimated_max_cost_usd == 6.0
    assert any("total" in reason.lower() for reason in denied.reasons)

    boundary_policy = BudgetPolicy(max_hourly_usd=5.0, max_runtime_hours=6.0, max_total_usd=6.0)
    boundary = VastCreditGuard(fake, boundary_policy).preflight(hourly_cost=1.0)
    assert boundary.allowed is True

    credit_only = guard.preflight()
    assert credit_only.allowed is True
    assert fake.starts == []
    assert fake.stops == []


def test_preflight_propagates_client_api_errors_and_safe_start_never_starts():
    boom = VastAPIError("upstream failed", status_code=500)
    fake = FakeVastClient(credit_error=boom)
    guard = VastCreditGuard(fake)

    with pytest.raises(VastAPIError) as excinfo:
        guard.preflight(hourly_cost=1.0)
    assert excinfo.value is boom

    with pytest.raises(VastAPIError):
        guard.safe_start(7, hourly_cost=1.0)
    assert fake.starts == []
    assert fake.stops == []


def test_guard_propagates_config_error_from_real_client_without_requests():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"credit": 10.0})

    client, _ = _make_client(handler, environ={})
    guard = VastCreditGuard(client)

    with pytest.raises(VastConfigError, match="VAST_API_KEY"):
        guard.safe_start(1, hourly_cost=1.0)
    assert seen == []


def test_safe_start_denied_never_calls_start_or_touches_ledger():
    fake = FakeVastClient(credit=1.0)
    ledger = RecordingLedger()
    guard = VastCreditGuard(fake, ledger=ledger)

    decision = guard.safe_start(7, hourly_cost=1.0)
    assert decision.allowed is False
    assert decision.reasons
    assert fake.starts == []
    assert fake.stops == []
    assert ledger.upserts == []
    assert ledger.releases == []


def test_safe_start_allowed_calls_start_once_and_records_lease(caplog):
    fake = FakeVastClient(credit=10.0)
    ledger = RecordingLedger()
    guard = VastCreditGuard(fake, ledger=ledger)

    with caplog.at_level(logging.INFO, logger="struaxis.adapters.vast.guard"):
        decision = guard.safe_start(7, hourly_cost=1.0)

    assert decision.allowed is True
    assert fake.starts == [7]
    assert fake.stops == []
    assert ledger.upserts == [
        ("vast:7", {"provider": "vast", "instance_id": "7", "status": "active"})
    ]
    assert ledger.releases == []
    assert "7" in caplog.text
    assert "vast" in caplog.text.lower()
    assert SECRET not in caplog.text


def test_safe_start_without_explicit_cost_uses_instance_cost():
    fake = FakeVastClient(
        credit=10.0,
        instances={7: VastInstance(id=7, status="stopped", hourly_cost=1.0)},
    )
    guard = VastCreditGuard(fake)

    decision = guard.safe_start(7)
    assert decision.allowed is True
    assert decision.hourly_cost_usd == 1.0
    assert fake.instance_calls == [7]
    assert fake.starts == [7]


def test_runtime_check_allows_within_limits_without_client_calls():
    guard = VastCreditGuard(ExplodingVastClient())

    decision = guard.runtime_check(elapsed_hours=1.0, hourly_cost=1.0, max_spend_usd=5.0)
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.credit_usd is None
    assert decision.hourly_cost_usd == 1.0
    assert decision.estimated_max_cost_usd == 1.0


def test_runtime_check_boundaries_are_inclusive():
    guard = VastCreditGuard(
        ExplodingVastClient(), BudgetPolicy(max_runtime_hours=6.0, max_total_usd=6.0)
    )

    at_runtime = guard.runtime_check(elapsed_hours=6.0, hourly_cost=0.5)
    assert at_runtime.allowed is True
    at_total = guard.runtime_check(elapsed_hours=6.0, hourly_cost=1.0)
    assert at_total.allowed is True
    at_spend = guard.runtime_check(elapsed_hours=1.0, hourly_cost=2.0, max_spend_usd=2.0)
    assert at_spend.allowed is True


@pytest.mark.parametrize(
    ("kwargs", "policy", "needle"),
    [
        ({"elapsed_hours": 6.5, "hourly_cost": 0.1}, BudgetPolicy(), "runtime"),
        ({"elapsed_hours": 2.0, "hourly_cost": 3.0}, BudgetPolicy(max_total_usd=5.0), "total"),
        (
            {"elapsed_hours": 1.0, "hourly_cost": 2.0, "max_spend_usd": 1.5},
            BudgetPolicy(),
            "spend",
        ),
        (
            {"elapsed_hours": 1.0, "hourly_cost": 2.0, "max_spend_usd": 0.0},
            BudgetPolicy(),
            "spend",
        ),
        ({"elapsed_hours": -0.1, "hourly_cost": 1.0}, BudgetPolicy(), "negative"),
        ({"elapsed_hours": 1.0, "hourly_cost": -1.0}, BudgetPolicy(), "negative"),
    ],
)
def test_runtime_check_rejects_violations_without_side_effects(kwargs, policy, needle):
    guard = VastCreditGuard(ExplodingVastClient(), policy)

    decision = guard.runtime_check(**kwargs)
    assert decision.allowed is False
    assert any(needle in reason.lower() for reason in decision.reasons), decision.reasons


@pytest.mark.parametrize(
    "kwargs",
    [
        {"elapsed_hours": float("nan"), "hourly_cost": 1.0},
        {"elapsed_hours": 1.0, "hourly_cost": float("inf")},
        {"elapsed_hours": 1.0, "hourly_cost": float("-inf")},
    ],
)
def test_runtime_check_rejects_non_finite_values(kwargs):
    guard = VastCreditGuard(ExplodingVastClient())

    decision = guard.runtime_check(**kwargs)
    assert decision.allowed is False
    assert decision.reasons


def test_enforce_runtime_violation_stops_once_and_releases_lease(caplog):
    fake = FakeVastClient(credit=1.0)
    ledger = RecordingLedger()
    guard = VastCreditGuard(fake, ledger=ledger)

    with caplog.at_level(logging.WARNING, logger="struaxis.adapters.vast.guard"):
        decision = guard.enforce_runtime(9, elapsed_hours=10.0, hourly_cost=1.0)

    assert decision.allowed is False
    assert fake.credit_calls == 0
    assert fake.starts == []
    assert fake.stops == [9]
    assert ledger.upserts == []
    assert ledger.releases == [("vast:9", {"status": "stopped"})]
    assert "9" in caplog.text
    assert "runtime" in caplog.text.lower()


def test_enforce_runtime_spend_violation_stops_exactly_once():
    fake = FakeVastClient(credit=10.0)
    guard = VastCreditGuard(fake)

    decision = guard.enforce_runtime(
        4, elapsed_hours=1.0, hourly_cost=2.0, max_spend_usd=1.0
    )
    assert decision.allowed is False
    assert fake.stops == [4]
    assert fake.starts == []


def test_enforce_runtime_within_budget_does_not_stop():
    fake = FakeVastClient(credit=10.0)
    ledger = RecordingLedger()
    guard = VastCreditGuard(fake, ledger=ledger)

    decision = guard.enforce_runtime(9, elapsed_hours=1.0, hourly_cost=1.0)
    assert decision.allowed is True
    assert fake.stops == []
    assert ledger.releases == []


def test_safe_stop_stops_and_releases_lease():
    fake = FakeVastClient()
    ledger = RecordingLedger()
    guard = VastCreditGuard(fake, ledger=ledger)

    result = guard.safe_stop(5)
    assert result == {"success": True}
    assert fake.stops == [5]
    assert fake.starts == []
    assert ledger.releases == [("vast:5", {"status": "stopped"})]
    assert ledger.upserts == []

    plain = VastCreditGuard(FakeVastClient())
    assert plain.safe_stop(6) == {"success": True}


def test_guard_with_real_client_denied_never_sends_start_put():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/api/v0/users/current/":
            return httpx.Response(200, json={"credit": 1.0})
        if request.url.path == "/api/v0/instances/":
            return httpx.Response(
                200,
                json={
                    "instances": [
                        {"id": 3, "actual_status": "stopped", "dph_total": 0.5}
                    ]
                },
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    client, _ = _make_client(handler)
    guard = VastCreditGuard(client)

    decision = guard.safe_start(3)
    assert decision.allowed is False
    assert [(req["method"], req["url"]) for req in requests] == [
        ("GET", "https://console.vast.ai/api/v0/users/current/"),
        ("GET", "https://console.vast.ai/api/v0/instances/"),
    ]


def test_guard_with_real_client_allowed_sends_one_start_put_and_no_stop():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/api/v0/users/current/":
            return httpx.Response(200, json={"credit": 10.0})
        if request.url.path == "/api/v0/instances/3/" and request.method == "PUT":
            return httpx.Response(200, json={"success": True})
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)
    guard = VastCreditGuard(client, ledger=ledger)

    decision = guard.safe_start(3, hourly_cost=1.0)
    assert decision.allowed is True
    assert [(req["method"], req["url"]) for req in requests] == [
        ("GET", "https://console.vast.ai/api/v0/users/current/"),
        ("PUT", "https://console.vast.ai/api/v0/instances/3/"),
    ]
    assert json.loads(requests[1]["body"]) == {"state": "running"}
    assert [entry[1]["status"] for entry in ledger.upserts] == ["starting", "active"]
    assert ledger.releases == []


def test_guard_managed_start_stops_and_releases_lease_on_success_and_error(tmp_path):
    from struaxis.ledger import Ledger

    ledger = Ledger(tmp_path / "ledger.sqlite3")
    try:
        fake = FakeVastClient(credit=10.0)
        guard = VastCreditGuard(fake, ledger=ledger)

        with guard.managed_start(7, hourly_cost=1.0, ttl_seconds=60) as lease:
            assert lease.lease_id == "vast:7"
            assert fake.starts == [7]
            assert fake.stops == []

        assert fake.stops == [7]
        row = ledger.get_lease("vast:7")
        assert row["status"] == "released"
        assert row["metadata"]["reason"] == "finished"
        assert row["metadata"]["stopped"] is True

        with (
            pytest.raises(RuntimeError, match="boom"),
            guard.managed_start(8, hourly_cost=1.0, ttl_seconds=60),
        ):
            raise RuntimeError("boom")

        assert fake.starts == [7, 8]
        assert fake.stops == [7, 8]
        row = ledger.get_lease("vast:8")
        assert row["status"] == "released"
        assert row["metadata"]["reason"] == "error"

        denied = VastCreditGuard(fake, BudgetPolicy(min_credit_usd=50.0), ledger=ledger)
        with pytest.raises(VastCreditError), denied.managed_start(9, hourly_cost=1.0):
            pass  # pragma: no cover - preflight must raise
        assert fake.starts == [7, 8]
        assert ledger.get_lease("vast:9") is None
    finally:
        ledger.close()


def test_guard_error_hierarchy_and_public_exports():
    import struaxis.adapters.vast as vast_pkg

    assert issubclass(VastGuardError, StruaxisError)
    assert issubclass(VastCreditError, VastGuardError)
    for name in (
        "VastClient",
        "VastInstance",
        "VastAccount",
        "VastAPIError",
        "VastNotFoundError",
        "VastTimeoutError",
        "VastConfigError",
        "BudgetPolicy",
        "GuardDecision",
        "VastCreditGuard",
        "VastGuardError",
        "VastCreditError",
    ):
        assert hasattr(vast_pkg, name), name
