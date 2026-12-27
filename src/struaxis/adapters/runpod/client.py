"""Runpod v2 REST lifecycle client with an optional, lazily imported httpx dependency."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import quote

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text, redact_value

READY_STATUSES = frozenset({"running"})
FAILED_STATUSES = frozenset({"exited", "error", "terminated"})
ALLOWED_ACTIONS = frozenset({"start", "stop", "restart", "terminate"})
_MAX_ERROR_BODY_CHARS = 500
_DEFAULT_MAX_PAGES = 1000


class RunpodAPIError(StruaxisError):
    """A Runpod API request failed or returned an unexpected payload."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        self.status_code = status_code
        self.message = redact_text(str(message), secrets)
        super().__init__(self.message)


class RunpodNotFoundError(RunpodAPIError):
    """A Runpod pod or account resource was not found."""

    def __init__(
        self,
        message: str,
        status_code: int | None = 404,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(message, status_code, secrets=secrets)


class RunpodTimeoutError(RunpodAPIError):
    """A Runpod request timed out or wait_ready exceeded its deadline."""


class RunpodConfigError(StruaxisError):
    """Runpod adapter configuration, such as the API key, is missing or invalid."""


def _load_httpx() -> Any:
    """Import httpx lazily so stdlib-only installs can import this module."""

    try:
        import httpx
    except ImportError as exc:
        raise AdapterUnavailableError(
            "The Runpod adapter requires the optional 'httpx' package. "
            "Install it with: pip install 'struaxis[http]'"
        ) from exc
    return httpx


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _validate_pod_id(pod_id: Any) -> str:
    if not isinstance(pod_id, str):
        raise ValueError("Runpod pod id must be a non-empty string")
    value = pod_id.strip()
    if not value:
        raise ValueError("Runpod pod id must be a non-empty string")
    return value


def _validate_rfc3339(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("stop_at must be an RFC3339 date-time string")
    text = value.strip()
    if not text or ("T" not in text and "t" not in text):
        raise ValueError("stop_at must be an RFC3339 date-time string")
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError("stop_at must be an RFC3339 date-time string") from exc
    if parsed.tzinfo is None:
        raise ValueError("stop_at must include a timezone offset")
    return text


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


@dataclass
class RunpodPod:
    """A normalized Runpod v2 pod record."""

    id: str
    name: str
    status: str
    actions: tuple[str, ...] = ()
    hourly_cost: float | None = None
    data_center_id: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    ssh_username: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_api(cls, payload: Mapping[str, Any]) -> RunpodPod:
        if not isinstance(payload, Mapping):
            raise RunpodAPIError("Runpod pod payload must be a JSON object")
        raw = dict(payload)
        raw_id = raw.get("id")
        if raw_id is None or isinstance(raw_id, (bool, Mapping, list, tuple)):
            raise RunpodAPIError("Runpod pod payload is missing a valid 'id'")
        pod_id = str(raw_id).strip()
        if not pod_id:
            raise RunpodAPIError("Runpod pod payload is missing a valid 'id'")

        raw_name = raw.get("name")
        name = "" if raw_name is None else str(raw_name)
        status_value = raw.get("status")
        status = "unknown" if status_value is None else str(status_value)

        actions_raw = raw.get("actions")
        actions: tuple[str, ...] = ()
        if isinstance(actions_raw, (list, tuple)):
            actions = tuple(str(item) for item in actions_raw if item is not None)

        ssh_host: str | None = None
        ssh_port: int | None = None
        ssh_username: str | None = None
        ssh_raw = raw.get("ssh")
        if isinstance(ssh_raw, Mapping):
            endpoint: Mapping[str, Any] | None = None
            for ssh_key in ("proxy", "direct"):
                candidate = ssh_raw.get(ssh_key)
                if isinstance(candidate, Mapping) and any(
                    candidate.get(field_name) is not None
                    for field_name in ("host", "port", "username")
                ):
                    endpoint = candidate
                    break
            if endpoint is not None:
                ssh_host = _optional_str(endpoint.get("host"))
                ssh_port = _optional_int(endpoint.get("port"))
                ssh_username = _optional_str(endpoint.get("username"))

        return cls(
            id=pod_id,
            name=name,
            status=status,
            actions=actions,
            hourly_cost=_optional_float(raw.get("cost")),
            data_center_id=_optional_str(raw.get("dataCenterId")),
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            ssh_username=ssh_username,
            raw=raw,
        )


@dataclass
class RunpodAccount:
    """A normalized Runpod billing balance record."""

    balance: float
    billing_mode: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class RunpodClient:
    """Lifecycle client for the Runpod v2 REST API.

    The API key is read from the configured environment variable at request
    time. Only the variable name is retained; key values are never stored,
    logged, or included in reprs or error messages.
    """

    def __init__(
        self,
        api_key_env: str = "RUNPOD_API_KEY",
        base_url: str = "https://api.runpod.io",
        timeout: float = 30.0,
        client: Any = None,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] | None = None,
        ledger: Any = None,
        poll_interval: float = 5.0,
        max_pages: int = _DEFAULT_MAX_PAGES,
    ) -> None:
        if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("max_pages must be a positive integer")
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.max_pages = max_pages
        self._client = client
        self._owned = False
        self._environ_get = None if environ is None else environ.get
        self._sleep = sleep
        self.ledger = ledger

    def __repr__(self) -> str:
        return (
            f"RunpodClient(api_key_env={self.api_key_env!r}, "
            f"base_url={self.base_url!r}, timeout={self.timeout!r})"
        )

    def __enter__(self) -> RunpodClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying client only when it was created by this instance."""

        if not self._owned or self._client is None:
            return
        client = self._client
        self._client = None
        self._owned = False
        client.close()

    def _api_key(self) -> str:
        if self._environ_get is not None:
            raw = self._environ_get(self.api_key_env)
        else:
            raw = os.environ.get(self.api_key_env)
        if raw is None or not str(raw).strip():
            raise RunpodConfigError(
                f"Missing Runpod API key; set environment variable {self.api_key_env!r}"
            )
        return str(raw).strip()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        httpx_mod = _load_httpx()
        self._client = httpx_mod.Client(base_url=self.base_url, timeout=self.timeout)
        self._owned = True
        return self._client

    @staticmethod
    def _raise_for_status(method: str, path: str, response: Any, key: str) -> None:
        status_code = response.status_code
        if status_code < 400:
            return
        try:
            raw_body = str(response.text)
        except Exception:
            raw_body = ""
        redacted_body = redact_text(raw_body, (key,))
        try:
            payload = response.json()
        except Exception:
            payload = None
        if payload is not None:
            try:
                serialized = json.dumps(
                    redact_value(payload, secrets=(key,)),
                    sort_keys=True,
                    ensure_ascii=False,
                )
            except (TypeError, ValueError):
                serialized = None
            if serialized is not None:
                redacted_body = serialized
        body = redacted_body.strip()
        if len(body) > _MAX_ERROR_BODY_CHARS:
            body = body[:_MAX_ERROR_BODY_CHARS] + "..."
        message = f"Runpod API error {status_code} for {method} {path}"
        if body:
            message = f"{message}: {body}"
        error_cls = RunpodNotFoundError if status_code == 404 else RunpodAPIError
        raise error_cls(message, status_code=status_code, secrets=(key,))

    @staticmethod
    def _decode_json(method: str, path: str, response: Any, key: str) -> Any:
        try:
            text = str(response.text)
        except Exception:
            text = ""
        if not text.strip():
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise RunpodAPIError(
                f"Runpod API returned invalid JSON for {method} {path}",
                status_code=getattr(response, "status_code", None),
                secrets=(key,),
            ) from exc

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        key = self._api_key()
        http = self._ensure_client()
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        kwargs: dict[str, Any] = {"headers": headers}
        if params:
            kwargs["params"] = dict(params)
        if json_body is not None:
            kwargs["json"] = json_body
        try:
            response = http.request(method, url, **kwargs)
        except Exception as exc:
            try:
                httpx_mod: Any = _load_httpx()
            except AdapterUnavailableError:
                httpx_mod = None
            if httpx_mod is not None:
                timeout_exc = getattr(httpx_mod, "TimeoutException", None)
                request_exc = getattr(httpx_mod, "RequestError", None)
                if isinstance(timeout_exc, type) and isinstance(exc, timeout_exc):
                    raise RunpodTimeoutError(
                        f"Runpod request timed out: {method} {path}", secrets=(key,)
                    ) from exc
                if isinstance(request_exc, type) and isinstance(exc, request_exc):
                    raise RunpodAPIError(
                        f"Runpod request failed for {method} {path}: {exc}",
                        secrets=(key,),
                    ) from exc
            raise
        self._raise_for_status(method, path, response, key)
        return self._decode_json(method, path, response, key)

    def account(self) -> RunpodAccount:
        payload = self._request("GET", "/v2/billing/balance")
        if not isinstance(payload, Mapping):
            raise RunpodAPIError("Unexpected Runpod account response shape")
        raw_balance = payload.get("balanceAmount")
        if raw_balance is None:
            raise RunpodAPIError("Runpod account response is missing 'balanceAmount'")
        balance = _optional_float(raw_balance)
        if balance is None:
            raise RunpodAPIError("Runpod account response has invalid 'balanceAmount'")
        billing_mode = _optional_str(payload.get("billingMode"))
        return RunpodAccount(balance=balance, billing_mode=billing_mode, raw=dict(payload))

    def get_balance(self) -> float:
        return self.account().balance

    def list_pods(self, limit: int | None = None) -> list[RunpodPod]:
        pods: list[RunpodPod] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        pages = 0
        while True:
            pages += 1
            params: dict[str, Any] = {}
            if limit is not None:
                params["limit"] = int(limit)
            if cursor is not None:
                params["cursor"] = cursor
            payload = self._request("GET", "/v2/pods", params=params or None)
            if not isinstance(payload, Mapping):
                raise RunpodAPIError("Unexpected Runpod pods response shape")
            items = payload.get("pods")
            if not isinstance(items, list):
                raise RunpodAPIError("Runpod pods response is missing a 'pods' list")
            for item in items:
                if not isinstance(item, Mapping):
                    raise RunpodAPIError("Runpod pod entry must be a JSON object")
                pods.append(RunpodPod.from_api(item))
            pagination = payload.get("pagination")
            if not isinstance(pagination, Mapping):
                break
            if not bool(pagination.get("hasNextPage")):
                break
            next_cursor = pagination.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor.strip():
                raise RunpodAPIError("Runpod pods pagination is missing a valid 'nextCursor'")
            next_cursor = next_cursor.strip()
            if next_cursor == cursor or next_cursor in seen_cursors:
                raise RunpodAPIError("Runpod pods pagination returned a repeated cursor")
            if pages >= self.max_pages:
                raise RunpodAPIError(
                    f"Runpod pods pagination exceeded maximum of {self.max_pages} pages"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return pods

    def get_pod(self, pod_id: str) -> RunpodPod:
        target = _validate_pod_id(pod_id)
        payload = self._request("GET", f"/v2/pods/{quote(target, safe='')}")
        if not isinstance(payload, Mapping):
            raise RunpodAPIError("Unexpected Runpod pod response shape")
        return RunpodPod.from_api(payload)

    def _upsert_lease(self, pod_id: str, *, status: str) -> None:
        if self.ledger is None:
            return
        upsert = getattr(self.ledger, "upsert_lease", None)
        if callable(upsert):
            upsert(
                f"runpod:{pod_id}",
                provider="runpod",
                instance_id=str(pod_id),
                status=status,
            )

    def _release_lease(self, pod_id: str, *, status: str) -> None:
        if self.ledger is None:
            return
        release = getattr(self.ledger, "release_lease", None)
        if callable(release):
            release(f"runpod:{pod_id}", status=status)

    def pod_action(
        self, pod_id: str, action: str, *, stop_at: str | None = None
    ) -> RunpodPod | dict[str, Any]:
        target = _validate_pod_id(pod_id)
        if not isinstance(action, str):
            raise ValueError("Runpod pod action must be a string")
        action_name = action.strip().lower()
        if action_name not in ALLOWED_ACTIONS:
            allowed = ", ".join(sorted(ALLOWED_ACTIONS))
            raise ValueError(
                f"Unsupported Runpod pod action {action!r}; expected one of: {allowed}"
            )
        body: dict[str, Any] = {"action": action_name}
        if stop_at is not None:
            if action_name != "start":
                raise ValueError("stop_at is only valid for the 'start' action")
            body["stopAt"] = _validate_rfc3339(stop_at)

        payload = self._request(
            "POST",
            f"/v2/pods/{quote(target, safe='')}/action",
            json_body=body,
        )
        if payload is None or payload == {}:
            result: RunpodPod | dict[str, Any] = {}
        elif isinstance(payload, Mapping):
            result = RunpodPod.from_api(payload) if "id" in payload else dict(payload)
        else:
            raise RunpodAPIError(
                f"Unexpected Runpod response for {action_name} on pod {target}"
            )

        if action_name == "start":
            self._upsert_lease(target, status="starting")
        elif action_name == "stop":
            self._release_lease(target, status="stopped")
        elif action_name == "terminate":
            self._release_lease(target, status="terminated")
        return result

    def start_pod(self, pod_id: str, *, stop_at: str | None = None) -> RunpodPod | dict[str, Any]:
        return self.pod_action(pod_id, "start", stop_at=stop_at)

    def stop_pod(self, pod_id: str) -> RunpodPod | dict[str, Any]:
        return self.pod_action(pod_id, "stop")

    def restart_pod(self, pod_id: str) -> RunpodPod | dict[str, Any]:
        return self.pod_action(pod_id, "restart")

    def terminate_pod(self, pod_id: str) -> None:
        target = _validate_pod_id(pod_id)
        self._request("DELETE", f"/v2/pods/{quote(target, safe='')}")
        self._release_lease(target, status="terminated")
        return None

    def wait_ready(
        self,
        pod_id: str,
        *,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> RunpodPod:
        """Poll until the pod reports ``RUNNING`` or the timeout expires.

        This method only observes pod state; it never starts a pod.
        """

        target = _validate_pod_id(pod_id)
        timeout_value = _validate_positive_float(timeout, "timeout")
        raw_interval = self.poll_interval if poll_interval is None else poll_interval
        interval = _validate_positive_float(raw_interval, "poll_interval")

        sleep_fn = sleep if sleep is not None else self._sleep
        if sleep_fn is None:
            sleep_fn = time.sleep
        deadline = time.monotonic() + timeout_value
        while True:
            pod = self.get_pod(target)
            status = str(pod.status).strip().lower()
            if status in READY_STATUSES:
                return pod
            if status in FAILED_STATUSES:
                raise RunpodAPIError(
                    f"Runpod pod {target} entered failure state {pod.status!r}"
                )
            now = time.monotonic()
            if now >= deadline:
                raise RunpodTimeoutError(
                    f"Timed out after {timeout_value}s waiting for Runpod pod "
                    f"{target} to become ready (last status: {pod.status!r})"
                )
            remaining = deadline - now
            sleep_fn(max(0.0, min(interval, remaining)))


__all__ = [
    "ALLOWED_ACTIONS",
    "FAILED_STATUSES",
    "READY_STATUSES",
    "RunpodAPIError",
    "RunpodAccount",
    "RunpodClient",
    "RunpodConfigError",
    "RunpodNotFoundError",
    "RunpodPod",
    "RunpodTimeoutError",
]
