"""Tests for the optional Runpod v2 REST adapter and balance/budget guardrails."""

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
from urllib.parse import urlsplit

import pytest

from struaxis.adapters.runpod import (
    ALLOWED_ACTIONS,
    FAILED_STATUSES,
    READY_STATUSES,
    RunpodAccount,
    RunpodAPIError,
    RunpodBalanceGuard,
    RunpodClient,
    RunpodConfigError,
    RunpodGuardDecision,
    RunpodGuardError,
    RunpodGuardPolicy,
    RunpodNotFoundError,
    RunpodPod,
    RunpodTimeoutError,
)
from struaxis.adapters.runpod import client as runpod_client_module
from struaxis.core.errors import AdapterUnavailableError, StruaxisError

httpx = pytest.importorskip("httpx")

SECRET = "runpod-secret-token-12345"
POD_ID = "pod-123"
OTHER_SECRET = "other-secret-value"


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
) -> tuple[RunpodClient, httpx.Client]:
    http = httpx.Client(transport=httpx.MockTransport(handler))
    env = {"RUNPOD_API_KEY": SECRET} if environ is None else environ
    return RunpodClient(client=http, environ=env, ledger=ledger, **kwargs), http


def _record(request: httpx.Request) -> dict[str, Any]:
    return {
        "method": request.method,
        "url": str(request.url),
        "path": request.url.path,
        "params": dict(request.url.params),
        "headers": dict(request.headers),
        "body": request.content.decode("utf-8") if request.content else "",
    }


def _pod_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": POD_ID,
        "name": "training-pod",
        "status": "RUNNING",
        "actions": ["stop", "restart", "terminate"],
        "cost": 0.44,
        "dataCenterId": "US-KS-2",
        "ssh": {
            "proxy": {
                "host": "ssh.runpod.io",
                "port": 22,
                "username": "pod-123-routing",
                "command": "ssh pod-123-routing@ssh.runpod.io",
            },
            "direct": {
                "host": "203.0.113.10",
                "port": 34446,
                "username": "root",
                "command": "ssh root@203.0.113.10 -p 34446",
            },
        },
        "extra": "kept-in-raw-only",
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Client payload parsing and REST behavior
# ---------------------------------------------------------------------------


def test_runpod_pod_from_api_maps_fields_and_ssh_preferences():
    payload = _pod_payload(cost="0.44", actions=["start", "terminate"])
    pod = RunpodPod.from_api(payload)

    assert pod.id == POD_ID
    assert pod.name == "training-pod"
    assert pod.status == "RUNNING"
    assert pod.actions == ("start", "terminate")
    assert pod.hourly_cost == 0.44
    assert pod.data_center_id == "US-KS-2"
    assert pod.ssh_host == "ssh.runpod.io"
    assert pod.ssh_port == 22
    assert pod.ssh_username == "pod-123-routing"
    assert pod.raw == payload
    assert "kept-in-raw-only" not in repr(pod)

    direct_only = RunpodPod.from_api(
        {
            "id": "pod-direct",
            "name": "direct",
            "status": "STARTING",
            "cost": None,
            "dataCenterId": None,
            "actions": None,
            "ssh": {
                "proxy": None,
                "direct": {
                    "host": "203.0.113.10",
                    "port": "34446",
                    "username": "root",
                },
            },
        }
    )
    assert direct_only.actions == ()
    assert direct_only.hourly_cost is None
    assert direct_only.data_center_id is None
    assert direct_only.ssh_host == "203.0.113.10"
    assert direct_only.ssh_port == 34446
    assert direct_only.ssh_username == "root"

    no_ssh = RunpodPod.from_api(
        {"id": "pod-none", "name": "none", "status": "EXITED", "ssh": {"proxy": None, "direct": None}}
    )
    assert no_ssh.ssh_host is None
    assert no_ssh.ssh_port is None
    assert no_ssh.ssh_username is None
    assert no_ssh.hourly_cost is None

    minimal = RunpodPod.from_api({"id": "pod-min"})
    assert minimal.name == ""
    assert minimal.status == "unknown"
    assert minimal.actions == ()
    assert minimal.hourly_cost is None

    with pytest.raises(RunpodAPIError):
        RunpodPod.from_api({"name": "missing-id"})
    with pytest.raises(RunpodAPIError):
        RunpodPod.from_api({"id": "   "})
    with pytest.raises(RunpodAPIError):
        RunpodPod.from_api({"id": True})
    with pytest.raises(RunpodAPIError):
        RunpodPod.from_api("not-a-dict")


def test_account_and_get_balance_request_and_parsing():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={"balanceAmount": "12.5", "billingMode": "PREPAID", "email": "user@example.test"},
            )
        if len(requests) == 2:
            return httpx.Response(200, json={"balanceAmount": 3.25, "billingMode": "POSTPAID"})
        return httpx.Response(200, json={"balanceAmount": 1.0})

    client, _ = _make_client(handler)

    account = client.account()
    assert isinstance(account, RunpodAccount)
    assert account.balance == 12.5
    assert account.billing_mode == "PREPAID"
    assert account.raw["email"] == "user@example.test"
    assert "user@example.test" not in repr(account)

    assert client.get_balance() == 3.25
    third = client.account()
    assert third.balance == 1.0
    assert third.billing_mode is None

    assert len(requests) == 3
    for req in requests:
        assert req["method"] == "GET"
        assert req["url"] == "https://api.runpod.io/v2/billing/balance"
        assert req["headers"].get("authorization") == f"Bearer {SECRET}"
        assert req["headers"].get("accept") == "application/json"
        assert req["body"] == ""


def test_account_missing_or_invalid_balance_raises_api_error():
    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"billingMode": "PREPAID"})

    client, _ = _make_client(missing)
    with pytest.raises(RunpodAPIError, match="balanceAmount"):
        client.account()

    def invalid(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"balanceAmount": "not-a-number"})

    client, _ = _make_client(invalid)
    with pytest.raises(RunpodAPIError, match="balanceAmount"):
        client.get_balance()

    def non_finite(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"balanceAmount": "nan"})

    client, _ = _make_client(non_finite)
    with pytest.raises(RunpodAPIError, match="balanceAmount"):
        client.account()

    client, _ = _make_client(lambda request: httpx.Response(200, json=[1, 2]))
    with pytest.raises(RunpodAPIError):
        client.account()


def test_list_pods_paginates_with_cursor_and_optional_limit():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "pods": [
                        _pod_payload(id="pod-a", name="first", status="RUNNING", cost=0.2),
                        _pod_payload(
                            id="pod-b",
                            name="second",
                            status="EXITED",
                            cost=None,
                            ssh={"proxy": None, "direct": None},
                            dataCenterId=None,
                        ),
                    ],
                    "pagination": {"nextCursor": "cursor-2", "hasNextPage": True},
                },
            )
        return httpx.Response(
            200,
            json={
                "pods": [_pod_payload(id="pod-c", name="third", status="STARTING", cost=0.5)],
                "pagination": {"nextCursor": None, "hasNextPage": False},
            },
        )

    client, _ = _make_client(handler)
    pods = client.list_pods(limit=2)

    assert [pod.id for pod in pods] == ["pod-a", "pod-b", "pod-c"]
    assert [pod.name for pod in pods] == ["first", "second", "third"]
    assert pods[0].hourly_cost == 0.2
    assert pods[1].status == "EXITED"
    assert pods[1].ssh_host is None
    assert pods[2].status == "STARTING"

    assert len(requests) == 2
    assert requests[0]["method"] == "GET"
    assert requests[0]["url"] == "https://api.runpod.io/v2/pods?limit=2"
    assert requests[0]["path"] == "/v2/pods"
    assert requests[0]["params"] == {"limit": "2"}
    assert requests[0]["headers"].get("authorization") == f"Bearer {SECRET}"
    assert requests[1]["params"] == {"limit": "2", "cursor": "cursor-2"}
    assert requests[1]["path"] == "/v2/pods"


def test_list_pods_without_limit_sends_no_limit_query():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(
            200,
            json={"pods": [], "pagination": {"nextCursor": None, "hasNextPage": False}},
        )

    client, _ = _make_client(handler)
    assert client.list_pods() == []
    assert len(requests) == 1
    assert requests[0]["url"] == "https://api.runpod.io/v2/pods"
    assert requests[0]["params"] == {}


def test_list_pods_invalid_shapes_raise_api_error():
    client, _ = _make_client(lambda request: httpx.Response(200, json={"unexpected": []}))
    with pytest.raises(RunpodAPIError, match="pods"):
        client.list_pods()

    client, _ = _make_client(
        lambda request: httpx.Response(
            200, json={"pods": ["not-a-pod"], "pagination": {"hasNextPage": False}}
        )
    )
    with pytest.raises(RunpodAPIError):
        client.list_pods()

    client, _ = _make_client(lambda request: httpx.Response(200, json={"pods": "bad"}))
    with pytest.raises(RunpodAPIError, match="pods"):
        client.list_pods()


def test_list_pods_pagination_guards_missing_repeated_and_excess_pages():
    def missing_cursor(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "pods": [_pod_payload()],
                "pagination": {"nextCursor": None, "hasNextPage": True},
            },
        )

    client, _ = _make_client(missing_cursor)
    with pytest.raises(RunpodAPIError, match="(?i)cursor"):
        client.list_pods()

    def repeated_cursor(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "pods": [],
                "pagination": {"nextCursor": "same", "hasNextPage": True},
            },
        )

    client, _ = _make_client(repeated_cursor)
    with pytest.raises(RunpodAPIError, match="cursor"):
        client.list_pods()

    calls = {"n": 0}

    def endless(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "pods": [],
                "pagination": {"nextCursor": f"cursor-{calls['n']}", "hasNextPage": True},
            },
        )

    client, _ = _make_client(endless, max_pages=2)
    with pytest.raises(RunpodAPIError, match="pagination|pages"):
        client.list_pods()
    assert calls["n"] == 2


def test_list_pods_missing_pagination_treats_single_page():
    client, _ = _make_client(
        lambda request: httpx.Response(200, json={"pods": [_pod_payload(id="only")]})
    )
    pods = client.list_pods()
    assert [pod.id for pod in pods] == ["only"]


def test_get_pod_request_validation_and_not_found():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/v2/pods/pod-404":
            return httpx.Response(404, json={"detail": "pod not found", "api_key": SECRET})
        return httpx.Response(200, json=_pod_payload(id="pod-found", status="RUNNING"))

    client, _ = _make_client(handler)
    pod = client.get_pod("pod-found")
    assert pod.id == "pod-found"
    assert pod.status == "RUNNING"
    assert pod.ssh_host == "ssh.runpod.io"
    assert len(requests) == 1
    req = requests[0]
    assert req["method"] == "GET"
    assert req["url"] == "https://api.runpod.io/v2/pods/pod-found"
    assert req["headers"].get("authorization") == f"Bearer {SECRET}"

    with pytest.raises(RunpodNotFoundError) as excinfo:
        client.get_pod("pod-404")
    err = excinfo.value
    assert isinstance(err, RunpodAPIError)
    assert err.status_code == 404
    assert "404" in str(err)
    assert "pod-404" in str(err)
    assert SECRET not in str(err)
    assert "[REDACTED]" in str(err)

    for bad in ("", "   ", None, 123):
        with pytest.raises(ValueError):
            client.get_pod(bad)  # type: ignore[arg-type]
    assert len(requests) == 2


def test_start_pod_posts_action_with_stop_at_and_ledger_lease():
    requests: list[dict[str, Any]] = []
    stop_at = "2026-11-16T21:00:00Z"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(
            200,
            json=_pod_payload(
                id="pod-123",
                status="STARTING",
                actions=["stop", "terminate"],
                stopAt=stop_at,
            ),
        )

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)
    pod = client.start_pod("pod-123", stop_at=stop_at)

    assert isinstance(pod, RunpodPod)
    assert pod.status == "STARTING"
    assert pod.raw["stopAt"] == stop_at
    assert len(requests) == 1
    req = requests[0]
    assert req["method"] == "POST"
    assert req["url"] == "https://api.runpod.io/v2/pods/pod-123/action"
    assert req["headers"].get("authorization") == f"Bearer {SECRET}"
    assert req["headers"].get("content-type", "").startswith("application/json")
    assert json.loads(req["body"]) == {"action": "start", "stopAt": stop_at}
    assert SECRET not in req["body"]
    assert ledger.upserts == [
        ("runpod:pod-123", {"provider": "runpod", "instance_id": "pod-123", "status": "starting"})
    ]
    assert ledger.releases == []


def test_pod_action_stop_restart_terminate_and_response_shapes():
    requests: list[dict[str, Any]] = []
    responses = iter(
        [
            httpx.Response(200, json=_pod_payload(status="EXITED", actions=["start", "terminate"])),
            httpx.Response(200, json=_pod_payload(status="RUNNING", actions=["stop"])),
            httpx.Response(204),
            httpx.Response(200, json={"ok": True}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return next(responses)

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)

    stopped = client.stop_pod("pod-123")
    assert isinstance(stopped, RunpodPod)
    assert stopped.status == "EXITED"
    restarted = client.restart_pod("pod-123")
    assert isinstance(restarted, RunpodPod)
    assert restarted.status == "RUNNING"
    terminated = client.pod_action("pod-123", "terminate")
    assert terminated == {}
    dict_result = client.pod_action("pod-123", "stop")
    assert dict_result == {"ok": True}

    assert [json.loads(req["body"]) for req in requests] == [
        {"action": "stop"},
        {"action": "restart"},
        {"action": "terminate"},
        {"action": "stop"},
    ]
    assert [req["method"] for req in requests] == ["POST", "POST", "POST", "POST"]
    assert all(req["path"] == "/v2/pods/pod-123/action" for req in requests)
    assert ledger.upserts == []
    assert ledger.releases == [
        ("runpod:pod-123", {"status": "stopped"}),
        ("runpod:pod-123", {"status": "terminated"}),
        ("runpod:pod-123", {"status": "stopped"}),
    ]


def test_pod_action_validation_never_sends_requests():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json=_pod_payload())

    client, _ = _make_client(handler)
    assert frozenset({"start", "stop", "restart", "terminate"}) == ALLOWED_ACTIONS

    with pytest.raises(ValueError):
        client.pod_action("pod-123", "pause")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "")
    with pytest.raises(ValueError):
        client.pod_action("", "start")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "stop", stop_at="2026-11-16T21:00:00Z")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "restart", stop_at="2026-11-16T21:00:00Z")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "start", stop_at="not-a-date")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "start", stop_at="2026-11-16T21:00:00")
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "start", stop_at=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        client.pod_action("pod-123", "start", stop_at="")
    assert requests == []


def test_terminate_pod_deletes_and_releases_lease():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/v2/pods/pod-404":
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(204)

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)
    assert client.terminate_pod("pod-123") is None
    assert len(requests) == 1
    req = requests[0]
    assert req["method"] == "DELETE"
    assert req["url"] == "https://api.runpod.io/v2/pods/pod-123"
    assert req["headers"].get("authorization") == f"Bearer {SECRET}"
    assert req["body"] == ""
    assert ledger.releases == [("runpod:pod-123", {"status": "terminated"})]

    with pytest.raises(RunpodNotFoundError):
        client.terminate_pod("pod-404")
    assert len(ledger.releases) == 1

    with pytest.raises(ValueError):
        client.terminate_pod("")
    assert len(requests) == 2


def test_missing_api_key_raises_config_error_at_request_time():
    called = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"})

    client, _ = _make_client(handler, environ={})
    with pytest.raises(RunpodConfigError, match="RUNPOD_API_KEY"):
        client.account()
    assert called["count"] == 0

    whitespace, _ = _make_client(handler, environ={"RUNPOD_API_KEY": "   "})
    with pytest.raises(RunpodConfigError, match="RUNPOD_API_KEY"):
        whitespace.get_balance()

    custom, _ = _make_client(handler, environ={"RUNPOD_API_KEY": SECRET}, api_key_env="CUSTOM_RUNPOD_KEY")
    with pytest.raises(RunpodConfigError, match="CUSTOM_RUNPOD_KEY") as excinfo:
        custom.account()
    assert SECRET not in str(excinfo.value)
    assert called["count"] == 0


def test_api_key_read_at_request_time_and_never_in_repr(monkeypatch):
    env: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {SECRET}"
        return httpx.Response(200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"})

    client, _ = _make_client(handler, environ=env)
    client_repr = repr(client)
    assert SECRET not in client_repr
    assert "RUNPOD_API_KEY" in client_repr
    parsed_base_url = urlsplit(client.base_url)
    assert parsed_base_url.scheme == "https"
    assert parsed_base_url.hostname == "api.runpod.io"
    assert f"base_url={client.base_url!r}" in client_repr

    with pytest.raises(RunpodConfigError):
        client.get_balance()

    env["RUNPOD_API_KEY"] = SECRET
    assert client.get_balance() == 10.0

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    os_client = RunpodClient(client=http)
    with pytest.raises(RunpodConfigError, match="RUNPOD_API_KEY"):
        os_client.get_balance()
    monkeypatch.setenv("RUNPOD_API_KEY", SECRET)
    assert os_client.get_balance() == 10.0


def test_custom_api_key_env_name_is_used():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer custom-secret"
        return httpx.Response(200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"})

    client, _ = _make_client(
        handler,
        environ={"CUSTOM_RUNPOD_KEY": "custom-secret"},
        api_key_env="CUSTOM_RUNPOD_KEY",
    )
    assert client.get_balance() == 10.0


def test_http_error_statuses_raise_safe_redacted_errors():
    body = {"detail": "unauthorized", "echo": f"Bearer {SECRET}", "raw_key": SECRET}

    client, _ = _make_client(lambda request: httpx.Response(401, json=body))
    with pytest.raises(RunpodAPIError) as excinfo:
        client.account()
    err = excinfo.value
    assert not isinstance(err, RunpodNotFoundError)
    assert err.status_code == 401
    message = str(err)
    assert "401" in message
    assert SECRET not in message
    assert "[REDACTED]" in message

    client, _ = _make_client(
        lambda request: httpx.Response(403, json={"api_key": OTHER_SECRET, "detail": "denied"})
    )
    with pytest.raises(RunpodAPIError) as excinfo:
        client.list_pods()
    err = excinfo.value
    assert err.status_code == 403
    assert OTHER_SECRET not in str(err)
    assert "denied" in str(err)
    assert "[REDACTED]" in str(err)

    client, _ = _make_client(lambda request: httpx.Response(429, json={"detail": "slow down"}))
    with pytest.raises(RunpodAPIError) as excinfo:
        client.get_pod("pod-123")
    assert excinfo.value.status_code == 429
    assert not isinstance(excinfo.value, RunpodNotFoundError)

    client, _ = _make_client(
        lambda request: httpx.Response(503, text=f"upstream unavailable; api_key={SECRET}")
    )
    with pytest.raises(RunpodAPIError) as excinfo:
        client.pod_action("pod-123", "stop")
    err = excinfo.value
    assert err.status_code == 503
    assert SECRET not in str(err)
    assert "[REDACTED]" in str(err)

    client, _ = _make_client(
        lambda request: httpx.Response(404, text=f"missing pod; api_key={SECRET}")
    )
    with pytest.raises(RunpodNotFoundError) as excinfo:
        client.stop_pod("pod-123")
    err = excinfo.value
    assert isinstance(err, RunpodAPIError)
    assert err.status_code == 404
    assert "404" in str(err)
    assert SECRET not in str(err)
    assert "[REDACTED]" in str(err)

    client, _ = _make_client(lambda request: httpx.Response(200, text="not-json"))
    with pytest.raises(RunpodAPIError, match="invalid JSON"):
        client.account()


def test_api_error_constructor_redacts_common_secret_patterns():
    err = RunpodAPIError("request failed with Bearer abc123.def456 and token=xyz999", status_code=500)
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
    client = RunpodClient(client=http, environ={"RUNPOD_API_KEY": SECRET})
    with pytest.raises(RunpodTimeoutError) as excinfo:
        client.get_balance()
    assert isinstance(excinfo.value, RunpodAPIError)
    assert excinfo.value.status_code is None
    assert SECRET not in str(excinfo.value)

    http2 = httpx.Client(
        transport=RaisingTransport(
            lambda request: httpx.ConnectError(f"refused Bearer {SECRET}", request=request)
        )
    )
    client2 = RunpodClient(client=http2, environ={"RUNPOD_API_KEY": SECRET})
    with pytest.raises(RunpodAPIError) as excinfo2:
        client2.get_balance()
    assert not isinstance(excinfo2.value, RunpodTimeoutError)
    assert SECRET not in str(excinfo2.value)
    assert "[REDACTED]" in str(excinfo2.value)


def test_wait_ready_polls_until_running_without_starting(monkeypatch):
    requests: list[dict[str, Any]] = []
    statuses = ["PROVISIONING", "STARTING", "RUNNING"]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        status = statuses[min(len(requests) - 1, len(statuses) - 1)]
        return httpx.Response(
            200,
            json=_pod_payload(
                id="pod-5",
                status=status,
                cost=0.4,
                ssh={
                    "proxy": None,
                    "direct": {
                        "host": "gpu.example.test",
                        "port": 2222,
                        "username": "root",
                    },
                },
            ),
        )

    clock = {"now": 100.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(runpod_client_module.time, "monotonic", fake_monotonic)

    client, _ = _make_client(handler, sleep=fake_sleep)
    pod = client.wait_ready("pod-5", timeout=60.0, poll_interval=5.0)

    assert pod.id == "pod-5"
    assert pod.status == "RUNNING"
    assert pod.ssh_host == "gpu.example.test"
    assert pod.ssh_port == 2222
    assert pod.ssh_username == "root"
    assert sleeps == [5.0, 5.0]
    assert len(requests) == 3
    assert all(req["method"] == "GET" for req in requests)
    assert all(req["url"] == "https://api.runpod.io/v2/pods/pod-5" for req in requests)
    assert all(req["body"] == "" for req in requests)


def test_wait_ready_uses_constructor_poll_interval_and_method_sleep_override(monkeypatch):
    responses = iter(["PROVISIONING", "RUNNING"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_pod_payload(id="pod-9", status=next(responses)))

    clock = {"now": 0.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(runpod_client_module.time, "monotonic", fake_monotonic)

    def unexpected_constructor_sleep(seconds: float) -> None:
        raise AssertionError(f"constructor sleep should not be used: {seconds}")

    client, _ = _make_client(
        handler,
        sleep=unexpected_constructor_sleep,
        poll_interval=2.5,
    )
    pod = client.wait_ready("pod-9", timeout=30.0, sleep=fake_sleep)
    assert pod.status == "RUNNING"
    assert sleeps == [2.5]

    clock["now"] = 0.0
    sleeps.clear()
    responses = iter(["PROVISIONING", "RUNNING"])
    client_default, _ = _make_client(handler, poll_interval=3.0)
    pod2 = client_default.wait_ready("pod-9", timeout=30.0, sleep=fake_sleep)
    assert pod2.status == "RUNNING"
    assert sleeps == [3.0]


def test_wait_ready_timeout_raises_runpod_timeout_error(monkeypatch):
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json=_pod_payload(id="pod-5", status="STARTING"))

    clock = {"now": 0.0}
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(runpod_client_module.time, "monotonic", fake_monotonic)

    client, _ = _make_client(handler)
    with pytest.raises(RunpodTimeoutError) as excinfo:
        client.wait_ready("pod-5", timeout=10.0, poll_interval=4.0, sleep=fake_sleep)

    assert SECRET not in str(excinfo.value)
    assert "pod-5" in str(excinfo.value)
    assert "STARTING" in str(excinfo.value)
    assert sleeps == [4.0, 4.0, 2.0]
    assert len(requests) == 4
    assert all(req["method"] == "GET" for req in requests)


@pytest.mark.parametrize("status", ["EXITED", "ERROR", "TERMINATED"])
def test_wait_ready_terminal_failure_states_raise_api_error(monkeypatch, status):
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        return httpx.Response(200, json=_pod_payload(id="pod-5", status=status))

    monkeypatch.setattr(runpod_client_module.time, "monotonic", lambda: 50.0)
    sleeps: list[float] = []
    client, _ = _make_client(handler)
    with pytest.raises(RunpodAPIError) as excinfo:
        client.wait_ready("pod-5", timeout=30.0, poll_interval=5.0, sleep=sleeps.append)
    err = excinfo.value
    assert not isinstance(err, RunpodTimeoutError)
    assert "pod-5" in str(err)
    assert status in str(err)
    assert len(requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0.0, "poll_interval": 1.0},
        {"timeout": -1.0, "poll_interval": 1.0},
        {"timeout": float("nan"), "poll_interval": 1.0},
        {"timeout": 10.0, "poll_interval": 0.0},
        {"timeout": 10.0, "poll_interval": -2.0},
        {"timeout": 10.0, "poll_interval": float("inf")},
    ],
)
def test_wait_ready_validates_timeout_and_poll_interval(kwargs):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json=_pod_payload())

    client, _ = _make_client(handler)
    with pytest.raises(ValueError):
        client.wait_ready("pod-123", **kwargs)
    assert calls["count"] == 0


def test_wait_ready_validates_constructor_poll_interval():
    client, _ = _make_client(
        lambda request: httpx.Response(200, json=_pod_payload()), poll_interval=0.0
    )
    with pytest.raises(ValueError):
        client.wait_ready("pod-123", timeout=10.0)


def test_status_constants():
    assert frozenset({"running"}) == READY_STATUSES
    assert frozenset({"exited", "error", "terminated"}) == FAILED_STATUSES


# ---------------------------------------------------------------------------
# Optional dependency and HTTP client ownership
# ---------------------------------------------------------------------------


def test_httpx_is_optional_and_imported_lazily(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "httpx":
            raise ImportError("httpx is unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    client = RunpodClient(environ={"RUNPOD_API_KEY": SECRET})

    with pytest.raises(AdapterUnavailableError) as excinfo:
        client.get_balance()

    message = str(excinfo.value)
    assert "struaxis[http]" in message
    assert "pip install" in message
    assert SECRET not in message


def test_adapter_import_does_not_import_httpx_eagerly():
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("RUNPOD_API_KEY", None)
    code = "import sys; import struaxis.adapters.runpod; assert 'httpx' not in sys.modules"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_owned_client_is_lazily_created_with_base_url_and_timeout(monkeypatch):
    created: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200
        text = '{"balanceAmount": 10.0, "billingMode": "PREPAID"}'

        def json(self) -> dict[str, Any]:
            return {"balanceAmount": 10.0, "billingMode": "PREPAID"}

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

    monkeypatch.setattr(runpod_client_module, "_load_httpx", lambda: FakeHttpx)

    client = RunpodClient(
        base_url="https://example.test/",
        timeout=12.5,
        environ={"RUNPOD_API_KEY": SECRET},
    )
    assert created == []
    assert SECRET not in repr(client)

    assert client.get_balance() == 10.0
    assert len(created) == 1
    assert created[0]["base_url"] == "https://example.test"
    assert created[0]["timeout"] == 12.5
    assert requests[0]["url"] == "https://example.test/v2/billing/balance"
    assert requests[0]["kwargs"]["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert requests[0]["kwargs"]["headers"]["Accept"] == "application/json"

    assert client.get_balance() == 10.0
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
        text = '{"balanceAmount": 10.0, "billingMode": "PREPAID"}'

        def json(self) -> dict[str, Any]:
            return {"balanceAmount": 10.0, "billingMode": "PREPAID"}

    class FakeHTTPClient:
        instances: list[Any] = []

        def __init__(self, *, base_url: str, timeout: float) -> None:
            self.closed = 0
            FakeHTTPClient.instances.append(self)

        def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            return FakeResponse()

        def close(self) -> None:
            self.closed += 1

    class FakeHttpx:
        Client = FakeHTTPClient

    class TrackingClient(httpx.Client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    injected = TrackingClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"}
            )
        )
    )
    injected_runpod = RunpodClient(client=injected, environ={"RUNPOD_API_KEY": SECRET})
    injected_runpod.close()
    assert injected.close_calls == 0
    with injected_runpod as entered:
        assert entered is injected_runpod
        assert entered.get_balance() == 10.0
    assert injected.close_calls == 0
    injected.close()

    monkeypatch.setattr(runpod_client_module, "_load_httpx", lambda: FakeHttpx)
    FakeHTTPClient.instances.clear()
    owned = RunpodClient(
        base_url="https://api.runpod.io", environ={"RUNPOD_API_KEY": SECRET}
    )
    with owned:
        assert owned.get_balance() == 10.0
    assert len(FakeHTTPClient.instances) == 1
    assert FakeHTTPClient.instances[0].closed == 1


def test_client_defaults():
    client = RunpodClient()
    assert client.api_key_env == "RUNPOD_API_KEY"
    assert client.base_url == "https://api.runpod.io"
    assert client.timeout == 30.0
    assert client.poll_interval == 5.0


# ---------------------------------------------------------------------------
# Balance and budget guardrails
# ---------------------------------------------------------------------------


class FakeRunpodClient:
    """Strict fake client for guard unit tests."""

    def __init__(
        self,
        *,
        balance: Any = 10.0,
        billing_mode: Any = "PREPAID",
        pods: dict[str, RunpodPod] | None = None,
        account_error: Exception | None = None,
    ) -> None:
        self.balance = balance
        self.billing_mode = billing_mode
        self.pods = dict(pods or {})
        self.account_error = account_error
        self.account_calls = 0
        self.pod_calls: list[str] = []
        self.starts: list[str] = []
        self.stops: list[str] = []

    def account(self) -> RunpodAccount:
        self.account_calls += 1
        if self.account_error is not None:
            raise self.account_error
        return RunpodAccount(balance=self.balance, billing_mode=self.billing_mode)

    def get_pod(self, pod_id: str) -> RunpodPod:
        self.pod_calls.append(pod_id)
        if pod_id not in self.pods:
            raise RunpodNotFoundError(f"Runpod pod {pod_id} was not found", status_code=404)
        return self.pods[pod_id]

    def start_pod(self, pod_id: str, *, stop_at: str | None = None) -> dict[str, Any]:
        self.starts.append(pod_id)
        return {"id": pod_id, "status": "STARTING"}

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        self.stops.append(pod_id)
        return {"id": pod_id, "status": "EXITED"}


class ExplodingRunpodClient:
    """Any client attribute access during local-only checks fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"client method {name!r} should not be called")


def test_guard_policy_defaults_frozen_and_validates_non_negative():
    policy = RunpodGuardPolicy()
    assert policy.min_balance_usd == 5.0
    assert policy.max_hourly_usd == 2.0
    assert policy.max_runtime_hours == 6.0
    assert policy.max_total_usd is None
    assert policy.require_balance_when_postpaid is False

    with pytest.raises(FrozenInstanceError):
        policy.min_balance_usd = 1.0  # type: ignore[misc]

    zero = RunpodGuardPolicy(
        min_balance_usd=0,
        max_hourly_usd=0,
        max_runtime_hours=0,
        max_total_usd=0,
        require_balance_when_postpaid=True,
    )
    assert zero.max_total_usd == 0
    assert zero.require_balance_when_postpaid is True

    for field_name in (
        "min_balance_usd",
        "max_hourly_usd",
        "max_runtime_hours",
        "max_total_usd",
    ):
        with pytest.raises(ValueError, match=field_name):
            RunpodGuardPolicy(**{field_name: -0.01})  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=field_name):
            RunpodGuardPolicy(**{field_name: True})  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        RunpodGuardPolicy(max_hourly_usd=float("nan"))
    with pytest.raises(ValueError):
        RunpodGuardPolicy(max_total_usd=float("inf"))
    with pytest.raises(ValueError, match="require_balance_when_postpaid"):
        RunpodGuardPolicy(require_balance_when_postpaid=1)  # type: ignore[arg-type]


def test_guard_decision_fields_and_frozen():
    decision = RunpodGuardDecision(
        allowed=False,
        reasons=("low balance",),
        balance_usd=1.0,
        hourly_cost_usd=0.5,
        estimated_max_cost_usd=3.0,
        billing_mode="PREPAID",
    )
    assert decision.allowed is False
    assert decision.reasons == ("low balance",)
    assert decision.balance_usd == 1.0
    assert decision.hourly_cost_usd == 0.5
    assert decision.estimated_max_cost_usd == 3.0
    assert decision.billing_mode == "PREPAID"
    with pytest.raises(FrozenInstanceError):
        decision.allowed = True  # type: ignore[misc]

    empty = RunpodGuardDecision(allowed=True)
    assert empty.reasons == ()
    assert empty.balance_usd is None
    assert empty.hourly_cost_usd is None
    assert empty.estimated_max_cost_usd is None
    assert empty.billing_mode is None


def test_preflight_prepaid_low_balance_denies_with_reason():
    fake = FakeRunpodClient(balance=4.99, billing_mode="PREPAID")
    guard = RunpodBalanceGuard(fake)

    decision = guard.preflight()
    assert isinstance(decision, RunpodGuardDecision)
    assert decision.allowed is False
    assert decision.balance_usd == 4.99
    assert decision.billing_mode == "PREPAID"
    assert decision.hourly_cost_usd is None
    assert decision.estimated_max_cost_usd is None
    assert decision.reasons
    assert any("balance" in reason.lower() for reason in decision.reasons)
    assert fake.account_calls == 1
    assert fake.pod_calls == []
    assert fake.starts == []
    assert fake.stops == []


def test_preflight_prepaid_sufficient_balance_allows_balance_only():
    fake = FakeRunpodClient(balance=10.0, billing_mode="PREPAID")
    guard = RunpodBalanceGuard(fake)

    decision = guard.preflight()
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.balance_usd == 10.0
    assert decision.billing_mode == "PREPAID"
    assert fake.account_calls == 1
    assert fake.pod_calls == []
    assert fake.starts == []
    assert fake.stops == []


def test_preflight_postpaid_low_balance_allowed_unless_required():
    fake = FakeRunpodClient(balance=0.25, billing_mode="POSTPAID")
    guard = RunpodBalanceGuard(fake)

    allowed = guard.preflight()
    assert allowed.allowed is True
    assert allowed.reasons == ()
    assert allowed.balance_usd == 0.25
    assert allowed.billing_mode == "POSTPAID"
    assert fake.account_calls == 1

    strict = RunpodBalanceGuard(
        fake, RunpodGuardPolicy(min_balance_usd=5.0, require_balance_when_postpaid=True)
    )
    denied = strict.preflight()
    assert denied.allowed is False
    assert denied.billing_mode == "POSTPAID"
    assert denied.balance_usd == 0.25
    assert any("balance" in reason.lower() for reason in denied.reasons)
    assert any("postpaid" in reason.lower() for reason in denied.reasons)
    assert fake.starts == []
    assert fake.stops == []


@pytest.mark.parametrize("billing_mode", [None, "", "UNKNOWN"])
def test_preflight_unknown_billing_mode_applies_min_balance(billing_mode):
    fake = FakeRunpodClient(balance=1.0, billing_mode=billing_mode)
    guard = RunpodBalanceGuard(fake)

    denied = guard.preflight()
    assert denied.allowed is False
    assert any("balance" in reason.lower() for reason in denied.reasons)
    assert denied.billing_mode == (billing_mode or None)


def test_preflight_invalid_missing_balance_denies_prepaid_and_unknown():
    for billing_mode in ("PREPAID", None, "UNKNOWN"):
        for bad_balance in (None, "not-a-number", float("nan"), True):
            fake = FakeRunpodClient(balance=bad_balance, billing_mode=billing_mode)
            decision = RunpodBalanceGuard(fake).preflight()
            assert decision.allowed is False
            assert decision.balance_usd is None
            assert any(
                "balance" in reason.lower() and ("unavailable" in reason.lower() or "invalid" in reason.lower())
                for reason in decision.reasons
            )


def test_preflight_postpaid_missing_balance_allowed_when_not_required():
    fake = FakeRunpodClient(balance=None, billing_mode="POSTPAID")
    decision = RunpodBalanceGuard(fake).preflight()
    assert decision.allowed is True
    assert decision.balance_usd is None
    assert decision.billing_mode == "POSTPAID"


def test_preflight_uses_pod_hourly_cost_without_mutating_pod():
    fake = FakeRunpodClient(
        balance=10.0,
        billing_mode="PREPAID",
        pods={"pod-1": RunpodPod(id="pod-1", name="p", status="EXITED", hourly_cost=1.5)},
    )
    guard = RunpodBalanceGuard(
        fake, RunpodGuardPolicy(max_hourly_usd=2.0, max_runtime_hours=6.0)
    )

    decision = guard.preflight("pod-1")
    assert decision.allowed is True
    assert decision.hourly_cost_usd == 1.5
    assert decision.estimated_max_cost_usd == 9.0
    assert fake.pod_calls == ["pod-1"]
    assert fake.starts == []
    assert fake.stops == []

    explicit = guard.preflight("pod-1", hourly_cost=1.0)
    assert explicit.allowed is True
    assert explicit.hourly_cost_usd == 1.0
    assert explicit.estimated_max_cost_usd == 6.0
    assert fake.pod_calls == ["pod-1"]


def test_preflight_rejects_unknown_high_negative_and_invalid_hourly_cost():
    fake = FakeRunpodClient(
        balance=10.0,
        pods={"pod-1": RunpodPod(id="pod-1", name="p", status="EXITED", hourly_cost=None)},
    )
    guard = RunpodBalanceGuard(fake)

    unknown = guard.preflight("pod-1")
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

    for bad in ("not-a-number", float("inf"), True):
        invalid = guard.preflight(hourly_cost=bad)  # type: ignore[arg-type]
        assert invalid.allowed is False
        assert any("hourly" in reason.lower() for reason in invalid.reasons)
    assert fake.starts == []
    assert fake.stops == []


def test_preflight_enforces_estimated_max_total_budget():
    fake = FakeRunpodClient(balance=10.0)
    policy = RunpodGuardPolicy(max_hourly_usd=5.0, max_runtime_hours=6.0, max_total_usd=5.0)
    guard = RunpodBalanceGuard(fake, policy)

    denied = guard.preflight(hourly_cost=1.0)
    assert denied.allowed is False
    assert denied.estimated_max_cost_usd == 6.0
    assert any("total" in reason.lower() for reason in denied.reasons)

    boundary_policy = RunpodGuardPolicy(
        max_hourly_usd=5.0, max_runtime_hours=6.0, max_total_usd=6.0
    )
    boundary = RunpodBalanceGuard(fake, boundary_policy).preflight(hourly_cost=1.0)
    assert boundary.allowed is True
    assert boundary.estimated_max_cost_usd == 6.0

    assert fake.starts == []
    assert fake.stops == []


def test_preflight_propagates_api_errors_and_safe_start_never_starts():
    boom = RunpodAPIError("upstream failed", status_code=500)
    fake = FakeRunpodClient(account_error=boom)
    guard = RunpodBalanceGuard(fake)

    with pytest.raises(RunpodAPIError) as excinfo:
        guard.preflight(hourly_cost=1.0)
    assert excinfo.value is boom

    with pytest.raises(RunpodAPIError):
        guard.safe_start("pod-7", hourly_cost=1.0)
    assert fake.starts == []
    assert fake.stops == []


def test_guard_propagates_config_error_from_real_client_without_requests():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"})

    client, _ = _make_client(handler, environ={})
    guard = RunpodBalanceGuard(client)

    with pytest.raises(RunpodConfigError, match="RUNPOD_API_KEY"):
        guard.safe_start("pod-1", hourly_cost=1.0)
    assert seen == []


def test_require_preflight_denied_raises_guard_error_with_decision():
    fake = FakeRunpodClient(balance=1.0, billing_mode="PREPAID")
    guard = RunpodBalanceGuard(fake)

    decision = guard.preflight("pod-1", hourly_cost=1.0)
    assert decision.allowed is False

    with pytest.raises(RunpodGuardError) as excinfo:
        guard.require_preflight("pod-1", hourly_cost=1.0)
    err = excinfo.value
    assert isinstance(err, StruaxisError)
    assert "balance" in str(err).lower()
    assert err.decision is not None
    assert err.decision.allowed is False
    assert fake.starts == []
    assert fake.stops == []

    allowed = RunpodBalanceGuard(FakeRunpodClient(balance=10.0)).require_preflight(
        hourly_cost=1.0
    )
    assert allowed.allowed is True
    assert allowed.estimated_max_cost_usd == 6.0


def test_safe_start_denied_never_calls_start_or_touches_ledger():
    fake = FakeRunpodClient(balance=1.0)
    ledger = RecordingLedger()
    guard = RunpodBalanceGuard(fake, ledger=ledger)

    decision = guard.safe_start("pod-7", hourly_cost=1.0)
    assert decision.allowed is False
    assert decision.reasons
    assert fake.starts == []
    assert fake.stops == []
    assert ledger.upserts == []
    assert ledger.releases == []


def test_safe_start_allowed_starts_once_and_records_active_lease(caplog):
    fake = FakeRunpodClient(balance=10.0)
    ledger = RecordingLedger()
    guard = RunpodBalanceGuard(fake, ledger=ledger)

    with caplog.at_level(logging.INFO, logger="struaxis.adapters.runpod.guard"):
        decision = guard.safe_start("pod-7", hourly_cost=1.0)

    assert decision.allowed is True
    assert fake.starts == ["pod-7"]
    assert fake.stops == []
    assert ledger.upserts == [
        ("runpod:pod-7", {"provider": "runpod", "instance_id": "pod-7", "status": "active"})
    ]
    assert ledger.releases == []
    assert "pod-7" in caplog.text
    assert "runpod" in caplog.text.lower()
    assert SECRET not in caplog.text


def test_safe_start_without_explicit_cost_uses_pod_cost():
    fake = FakeRunpodClient(
        balance=10.0,
        pods={"pod-7": RunpodPod(id="pod-7", name="p", status="EXITED", hourly_cost=1.0)},
    )
    guard = RunpodBalanceGuard(fake)

    decision = guard.safe_start("pod-7")
    assert decision.allowed is True
    assert decision.hourly_cost_usd == 1.0
    assert decision.estimated_max_cost_usd == 6.0
    assert fake.pod_calls == ["pod-7"]
    assert fake.starts == ["pod-7"]


def test_guard_with_real_client_denied_never_sends_start_post():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/v2/billing/balance":
            return httpx.Response(200, json={"balanceAmount": 1.0, "billingMode": "PREPAID"})
        if request.url.path == "/v2/pods/pod-3" and request.method == "GET":
            return httpx.Response(200, json=_pod_payload(id="pod-3", status="EXITED", cost=0.5))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    client, _ = _make_client(handler)
    guard = RunpodBalanceGuard(client)

    decision = guard.safe_start("pod-3")
    assert decision.allowed is False
    assert decision.billing_mode == "PREPAID"
    assert [(req["method"], req["path"]) for req in requests] == [
        ("GET", "/v2/billing/balance"),
        ("GET", "/v2/pods/pod-3"),
    ]


def test_guard_with_real_client_allowed_sends_one_action_post_and_no_delete():
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(_record(request))
        if request.url.path == "/v2/billing/balance":
            return httpx.Response(200, json={"balanceAmount": 10.0, "billingMode": "PREPAID"})
        if request.url.path == "/v2/pods/pod-3/action" and request.method == "POST":
            return httpx.Response(
                200,
                json=_pod_payload(
                    id="pod-3", status="STARTING", actions=["stop", "terminate"], cost=0.5
                ),
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    ledger = RecordingLedger()
    client, _ = _make_client(handler, ledger=ledger)
    guard = RunpodBalanceGuard(client, ledger=ledger)

    decision = guard.safe_start("pod-3", hourly_cost=1.0)
    assert decision.allowed is True
    assert [(req["method"], req["path"]) for req in requests] == [
        ("GET", "/v2/billing/balance"),
        ("POST", "/v2/pods/pod-3/action"),
    ]
    assert json.loads(requests[1]["body"]) == {"action": "start"}
    assert [entry[1]["status"] for entry in ledger.upserts] == ["starting", "active"]
    assert ledger.releases == []


def test_runtime_check_allows_within_limits_without_client_calls():
    guard = RunpodBalanceGuard(ExplodingRunpodClient())

    decision = guard.runtime_check(elapsed_hours=1.0, hourly_cost=1.0, max_spend_usd=5.0)
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.balance_usd is None
    assert decision.hourly_cost_usd == 1.0
    assert decision.estimated_max_cost_usd == 1.0
    assert decision.billing_mode is None


def test_runtime_check_boundaries_are_inclusive():
    guard = RunpodBalanceGuard(
        ExplodingRunpodClient(),
        RunpodGuardPolicy(max_runtime_hours=6.0, max_total_usd=6.0),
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
        ({"elapsed_hours": 6.5, "hourly_cost": 0.1}, RunpodGuardPolicy(), "runtime"),
        (
            {"elapsed_hours": 2.0, "hourly_cost": 3.0},
            RunpodGuardPolicy(max_total_usd=5.0),
            "total",
        ),
        (
            {"elapsed_hours": 1.0, "hourly_cost": 2.0, "max_spend_usd": 1.5},
            RunpodGuardPolicy(),
            "spend",
        ),
        (
            {"elapsed_hours": 1.0, "hourly_cost": 2.0, "max_spend_usd": 0.0},
            RunpodGuardPolicy(),
            "spend",
        ),
        ({"elapsed_hours": -0.1, "hourly_cost": 1.0}, RunpodGuardPolicy(), "negative"),
        ({"elapsed_hours": 1.0, "hourly_cost": -1.0}, RunpodGuardPolicy(), "negative"),
    ],
)
def test_runtime_check_rejects_violations_without_side_effects(kwargs, policy, needle):
    guard = RunpodBalanceGuard(ExplodingRunpodClient(), policy)

    decision = guard.runtime_check(**kwargs)
    assert decision.allowed is False
    assert any(needle in reason.lower() for reason in decision.reasons), decision.reasons


@pytest.mark.parametrize(
    "kwargs",
    [
        {"elapsed_hours": float("nan"), "hourly_cost": 1.0},
        {"elapsed_hours": 1.0, "hourly_cost": float("inf")},
        {"elapsed_hours": 1.0, "hourly_cost": float("-inf")},
        {"elapsed_hours": "bad", "hourly_cost": 1.0},
        {"elapsed_hours": 1.0, "hourly_cost": "bad"},
    ],
)
def test_runtime_check_rejects_non_numeric_and_non_finite_values(kwargs):
    guard = RunpodBalanceGuard(ExplodingRunpodClient())

    decision = guard.runtime_check(**kwargs)  # type: ignore[arg-type]
    assert decision.allowed is False
    assert decision.reasons


def test_enforce_runtime_violation_stops_once_and_releases_lease(caplog):
    fake = FakeRunpodClient(balance=10.0)
    ledger = RecordingLedger()
    guard = RunpodBalanceGuard(fake, ledger=ledger)

    with caplog.at_level(logging.WARNING, logger="struaxis.adapters.runpod.guard"):
        decision = guard.enforce_runtime("pod-9", elapsed_hours=10.0, hourly_cost=1.0)

    assert decision.allowed is False
    assert fake.account_calls == 0
    assert fake.pod_calls == []
    assert fake.starts == []
    assert fake.stops == ["pod-9"]
    assert ledger.upserts == []
    assert ledger.releases == [("runpod:pod-9", {"status": "stopped"})]
    assert "pod-9" in caplog.text
    assert "runtime" in caplog.text.lower()
    assert SECRET not in caplog.text


def test_enforce_runtime_spend_violation_stops_exactly_once():
    fake = FakeRunpodClient(balance=10.0)
    guard = RunpodBalanceGuard(fake)

    decision = guard.enforce_runtime(
        "pod-4", elapsed_hours=1.0, hourly_cost=2.0, max_spend_usd=1.0
    )
    assert decision.allowed is False
    assert fake.stops == ["pod-4"]
    assert fake.starts == []


def test_enforce_runtime_within_budget_does_not_stop():
    fake = FakeRunpodClient(balance=10.0)
    ledger = RecordingLedger()
    guard = RunpodBalanceGuard(fake, ledger=ledger)

    decision = guard.enforce_runtime("pod-9", elapsed_hours=1.0, hourly_cost=1.0)
    assert decision.allowed is True
    assert fake.stops == []
    assert ledger.releases == []


def test_safe_stop_stops_and_releases_lease():
    fake = FakeRunpodClient()
    ledger = RecordingLedger()
    guard = RunpodBalanceGuard(fake, ledger=ledger)

    result = guard.safe_stop("pod-5")
    assert result == {"id": "pod-5", "status": "EXITED"}
    assert fake.stops == ["pod-5"]
    assert fake.starts == []
    assert ledger.releases == [("runpod:pod-5", {"status": "stopped"})]
    assert ledger.upserts == []

    plain = RunpodBalanceGuard(FakeRunpodClient())
    assert plain.safe_stop("pod-6") == {"id": "pod-6", "status": "EXITED"}


def test_guard_managed_start_stops_and_releases_lease_on_success_and_error(tmp_path):
    from struaxis.ledger import Ledger

    ledger = Ledger(tmp_path / "ledger.sqlite3")
    try:
        fake = FakeRunpodClient(balance=10.0, billing_mode="PREPAID")
        guard = RunpodBalanceGuard(fake, ledger=ledger)

        with guard.managed_start("pod-7", hourly_cost=1.0, ttl_seconds=60) as lease:
            assert lease.lease_id == "runpod:pod-7"
            assert fake.starts == ["pod-7"]
            assert fake.stops == []

        assert fake.stops == ["pod-7"]
        row = ledger.get_lease("runpod:pod-7")
        assert row["status"] == "released"
        assert row["metadata"]["reason"] == "finished"
        assert row["metadata"]["stopped"] is True

        with (
            pytest.raises(RuntimeError, match="boom"),
            guard.managed_start("pod-8", hourly_cost=1.0, ttl_seconds=60),
        ):
            raise RuntimeError("boom")

        assert fake.starts == ["pod-7", "pod-8"]
        assert fake.stops == ["pod-7", "pod-8"]
        row = ledger.get_lease("runpod:pod-8")
        assert row["status"] == "released"
        assert row["metadata"]["reason"] == "error"

        denied = RunpodBalanceGuard(
            fake, RunpodGuardPolicy(min_balance_usd=50.0), ledger=ledger
        )
        with pytest.raises(RunpodGuardError), denied.managed_start("pod-9", hourly_cost=1.0):
            pass  # pragma: no cover - preflight must raise
        assert fake.starts == ["pod-7", "pod-8"]
        assert ledger.get_lease("runpod:pod-9") is None
    finally:
        ledger.close()


def test_guard_error_hierarchy_and_public_exports():
    import struaxis.adapters.runpod as runpod_pkg

    assert issubclass(RunpodGuardError, StruaxisError)
    for name in (
        "RunpodClient",
        "RunpodPod",
        "RunpodAccount",
        "RunpodAPIError",
        "RunpodNotFoundError",
        "RunpodTimeoutError",
        "RunpodConfigError",
        "RunpodGuardPolicy",
        "RunpodGuardDecision",
        "RunpodBalanceGuard",
        "RunpodGuardError",
        "READY_STATUSES",
        "FAILED_STATUSES",
        "ALLOWED_ACTIONS",
    ):
        assert hasattr(runpod_pkg, name), name


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _call_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    from struaxis.cli.main import main

    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def _patch_cli_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    account: RunpodAccount | None = None,
    pods: dict[str, RunpodPod] | None = None,
    account_error: Exception | None = None,
) -> list[Any]:
    import struaxis.adapters.runpod as runpod_pkg

    created: list[Any] = []
    pod_map = dict(pods or {})
    account_value = account or RunpodAccount(balance=10.0, billing_mode="PREPAID")

    class FakeRunpodClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs
            self.closed = 0
            self.starts: list[str] = []
            self.stops: list[str] = []
            self.terminated: list[str] = []
            created.append(self)

        def account(self) -> RunpodAccount:
            if account_error is not None:
                raise account_error
            return account_value

        def get_pod(self, pod_id: str) -> RunpodPod:
            if pod_id not in pod_map:
                raise RunpodNotFoundError(
                    f"Runpod pod {pod_id} was not found", status_code=404
                )
            return pod_map[pod_id]

        def list_pods(self) -> list[RunpodPod]:
            return list(pod_map.values())

        def start_pod(self, pod_id: str, *, stop_at: str | None = None) -> dict[str, Any]:
            self.starts.append(pod_id)
            return {"id": pod_id, "status": "STARTING"}

        def stop_pod(self, pod_id: str) -> dict[str, Any]:
            self.stops.append(pod_id)
            return {"id": pod_id, "status": "EXITED"}

        def terminate_pod(self, pod_id: str) -> None:
            self.terminated.append(pod_id)
            return None

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr(runpod_pkg, "RunpodClient", FakeRunpodClient)
    return created


def test_cli_runpod_missing_key_exits_2_safely(monkeypatch, capsys):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    code, out, err = _call_cli(["runpod", "balance"], capsys)
    assert code == 2
    assert out == ""
    assert "RUNPOD_API_KEY" in err
    assert "Traceback" not in err
    assert SECRET not in err


def test_cli_runpod_balance_prints_json(monkeypatch, capsys):
    created = _patch_cli_client(
        monkeypatch,
        account=RunpodAccount(balance=7.5, billing_mode="POSTPAID"),
    )
    code, out, err = _call_cli(["runpod", "balance"], capsys)
    assert code == 0, err
    assert json.loads(out) == {"balance_usd": 7.5, "billing_mode": "POSTPAID"}
    assert len(created) == 1
    assert created[0].closed == 1


def test_cli_runpod_list_prints_pods(monkeypatch, capsys):
    pods = {
        "pod-a": RunpodPod(
            id="pod-a",
            name="first",
            status="RUNNING",
            hourly_cost=0.44,
            data_center_id="US-KS-2",
            ssh_host="ssh.runpod.io",
            ssh_port=22,
        ),
        "pod-b": RunpodPod(id="pod-b", name="second", status="EXITED"),
    }
    created = _patch_cli_client(monkeypatch, pods=pods)
    code, out, err = _call_cli(["runpod", "list"], capsys)
    assert code == 0, err
    payload = json.loads(out)
    assert payload == {
        "pods": [
            {
                "id": "pod-a",
                "name": "first",
                "status": "RUNNING",
                "hourly_cost": 0.44,
                "data_center_id": "US-KS-2",
                "ssh_host": "ssh.runpod.io",
                "ssh_port": 22,
            },
            {
                "id": "pod-b",
                "name": "second",
                "status": "EXITED",
                "hourly_cost": None,
                "data_center_id": None,
                "ssh_host": None,
                "ssh_port": None,
            },
        ]
    }
    assert len(created) == 1
    assert created[0].closed == 1


def test_cli_runpod_start_allowed_prints_decision_and_uses_flags(monkeypatch, capsys):
    pods = {
        "pod-1": RunpodPod(id="pod-1", name="p", status="EXITED", hourly_cost=1.0),
    }
    created = _patch_cli_client(monkeypatch, pods=pods)
    code, out, err = _call_cli(
        [
            "runpod",
            "start",
            "pod-1",
            "--min-balance",
            "5",
            "--max-hourly",
            "2",
            "--max-runtime-hours",
            "2",
            "--max-total",
            "5",
        ],
        capsys,
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["allowed"] is True
    assert payload["reasons"] == []
    assert payload["balance_usd"] == 10.0
    assert payload["hourly_cost_usd"] == 1.0
    assert payload["estimated_max_cost_usd"] == 2.0
    assert payload["billing_mode"] == "PREPAID"
    assert created[0].starts == ["pod-1"]
    assert created[0].stops == []
    assert created[0].closed == 1


def test_cli_runpod_start_denied_does_not_start_and_exits_1(monkeypatch, capsys):
    pods = {
        "pod-1": RunpodPod(id="pod-1", name="p", status="EXITED", hourly_cost=1.0),
    }
    created = _patch_cli_client(
        monkeypatch,
        account=RunpodAccount(balance=1.0, billing_mode="PREPAID"),
        pods=pods,
    )
    code, out, err = _call_cli(["runpod", "start", "pod-1"], capsys)
    assert code == 1, err
    payload = json.loads(out)
    assert payload["allowed"] is False
    assert payload["reasons"]
    assert payload["billing_mode"] == "PREPAID"
    assert created[0].starts == []
    assert created[0].closed == 1


def test_cli_runpod_start_postpaid_balance_options(monkeypatch, capsys):
    pods = {
        "pod-1": RunpodPod(id="pod-1", name="p", status="EXITED", hourly_cost=1.0),
    }
    _patch_cli_client(
        monkeypatch,
        account=RunpodAccount(balance=1.0, billing_mode="POSTPAID"),
        pods=pods,
    )
    code, out, err = _call_cli(["runpod", "start", "pod-1"], capsys)
    assert code == 0, err
    assert json.loads(out)["allowed"] is True

    code2, out2, err2 = _call_cli(
        ["runpod", "start", "pod-1", "--require-postpaid-balance"], capsys
    )
    assert code2 == 1, err2
    assert json.loads(out2)["allowed"] is False

    code3, out3, err3 = _call_cli(
        ["runpod", "start", "pod-1", "--allow-postpaid-low-balance"], capsys
    )
    assert code3 == 0, err3
    assert json.loads(out3)["allowed"] is True


def test_cli_runpod_stop_prints_json(monkeypatch, capsys):
    created = _patch_cli_client(monkeypatch)
    code, out, err = _call_cli(["runpod", "stop", "pod-1"], capsys)
    assert code == 0, err
    assert json.loads(out) == {"stopped": "pod-1"}
    assert created[0].stops == ["pod-1"]
    assert created[0].closed == 1


def test_cli_runpod_terminate_requires_yes(monkeypatch, capsys):
    created = _patch_cli_client(monkeypatch)
    code, out, err = _call_cli(["runpod", "terminate", "pod-1"], capsys)
    assert code == 2
    assert out == ""
    assert "confirm" in err.lower() or "yes" in err.lower()
    assert created == []

    code2, out2, err2 = _call_cli(["runpod", "terminate", "pod-1", "--yes"], capsys)
    assert code2 == 0, err2
    assert json.loads(out2) == {"terminated": "pod-1"}
    assert len(created) == 1
    assert created[0].terminated == ["pod-1"]
    assert created[0].closed == 1


def test_cli_runpod_api_error_exits_2_without_leaking_secret(monkeypatch, capsys):
    error = RunpodAPIError(f"denied Bearer {SECRET}", status_code=403)
    _patch_cli_client(monkeypatch, account_error=error)
    code, out, err = _call_cli(["runpod", "balance"], capsys)
    assert code == 2
    assert out == ""
    assert "Traceback" not in err
    assert SECRET not in err
    assert "[REDACTED]" in err


# ---------------------------------------------------------------------------
# Docs and examples smoke
# ---------------------------------------------------------------------------


def test_runpod_example_without_key_exits_2_with_hint():
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("RUNPOD_API_KEY", None)
    result = subprocess.run(
        [sys.executable, str(repo_root / "examples" / "runpod_lifecycle.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    combined = result.stdout + result.stderr
    assert "RUNPOD_API_KEY" in combined
    assert "Traceback" not in combined
    assert SECRET not in combined


def test_public_docs_mention_runpod():
    repo_root = Path(__file__).resolve().parents[2]
    for relative in (
        "README.md",
        "docs/adapters.md",
        "examples/README.md",
        "CHANGELOG.md",
    ):
        text = (repo_root / relative).read_text(encoding="utf-8")
        assert "Runpod" in text or "runpod" in text, relative
