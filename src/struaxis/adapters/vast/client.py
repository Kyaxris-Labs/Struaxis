"""Vast.ai lifecycle client with an optional, lazily imported httpx dependency."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text, redact_value

READY_STATUSES = frozenset({"running"})
_MAX_ERROR_BODY_CHARS = 500


class VastAPIError(StruaxisError):
    """A Vast.ai API request failed or returned an unexpected payload."""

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


class VastNotFoundError(VastAPIError):
    """A Vast.ai instance or endpoint was not found."""

    def __init__(
        self,
        message: str,
        status_code: int | None = 404,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(message, status_code, secrets=secrets)


class VastTimeoutError(VastAPIError):
    """A Vast.ai request timed out or wait_ready exceeded its deadline."""


class VastConfigError(StruaxisError):
    """Vast.ai adapter configuration, such as the API key, is missing or invalid."""


def _load_httpx() -> Any:
    """Import httpx lazily so stdlib-only installs can import this module."""

    try:
        import httpx
    except ImportError as exc:
        raise AdapterUnavailableError(
            "The Vast.ai adapter requires the optional 'httpx' package. "
            "Install it with: pip install 'struaxis[http]'"
        ) from exc
    return httpx


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class VastInstance:
    """A normalized Vast.ai instance record."""

    id: int
    status: str
    gpu_name: str | None = None
    hourly_cost: float | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_api(cls, payload: Mapping[str, Any]) -> VastInstance:
        if not isinstance(payload, Mapping):
            raise VastAPIError("Vast.ai instance payload must be a JSON object")
        raw = dict(payload)
        raw_id = raw.get("id")
        if raw_id is None or isinstance(raw_id, bool):
            raise VastAPIError("Vast.ai instance payload is missing a valid 'id'")
        try:
            instance_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise VastAPIError("Vast.ai instance payload has an invalid 'id'") from exc

        status_value = raw.get("actual_status") or raw.get("cur_state") or raw.get("status")
        status = "unknown" if status_value is None else str(status_value)
        gpu_value = raw.get("gpu_name")
        gpu_name = None if gpu_value is None else str(gpu_value)
        ssh_host_value = raw.get("ssh_host") or raw.get("public_ipaddr")
        ssh_host = None if ssh_host_value is None else str(ssh_host_value)
        return cls(
            id=instance_id,
            status=status,
            gpu_name=gpu_name,
            hourly_cost=_optional_float(raw.get("dph_total")),
            ssh_host=ssh_host,
            ssh_port=_optional_int(raw.get("ssh_port")),
            raw=raw,
        )


@dataclass
class VastAccount:
    """A normalized Vast.ai account balance/credit record."""

    credit: float
    balance: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class VastClient:
    """Lifecycle client for Vast.ai API v0.

    The API key is read from the configured environment variable at request
    time. Only the variable name is retained; key values are never stored,
    logged, or included in reprs or error messages.
    """

    def __init__(
        self,
        api_key_env: str = "VAST_API_KEY",
        base_url: str = "https://console.vast.ai/api/v0",
        timeout: float = 30.0,
        client: Any = None,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] | None = None,
        ledger: Any = None,
    ) -> None:
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client
        self._owned = False
        self._environ_get = None if environ is None else environ.get
        self._sleep = sleep
        self.ledger = ledger

    def __repr__(self) -> str:
        return (
            f"VastClient(api_key_env={self.api_key_env!r}, "
            f"base_url={self.base_url!r}, timeout={self.timeout!r})"
        )

    def __enter__(self) -> VastClient:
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
            raise VastConfigError(
                f"Missing Vast.ai API key; set environment variable {self.api_key_env!r}"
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
        message = f"Vast.ai API error {status_code} for {method} {path}"
        if body:
            message = f"{message}: {body}"
        error_cls = VastNotFoundError if status_code == 404 else VastAPIError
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
            raise VastAPIError(
                f"Vast.ai API returned invalid JSON for {method} {path}",
                status_code=getattr(response, "status_code", None),
                secrets=(key,),
            ) from exc

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        key = self._api_key()
        http = self._ensure_client()
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        kwargs: dict[str, Any] = {"headers": headers}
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
                    raise VastTimeoutError(
                        f"Vast.ai request timed out: {method} {path}", secrets=(key,)
                    ) from exc
                if isinstance(request_exc, type) and isinstance(exc, request_exc):
                    raise VastAPIError(
                        f"Vast.ai request failed for {method} {path}: {exc}",
                        secrets=(key,),
                    ) from exc
            raise
        self._raise_for_status(method, path, response, key)
        return self._decode_json(method, path, response, key)

    def account(self) -> VastAccount:
        payload = self._request("GET", "/users/current/")
        data: Any = payload
        if isinstance(payload, Mapping) and "credit" not in payload:
            for nested_key in ("user", "data"):
                nested = payload.get(nested_key)
                if isinstance(nested, Mapping) and "credit" in nested:
                    data = nested
                    break
        if not isinstance(data, Mapping):
            raise VastAPIError("Unexpected Vast.ai account response shape")
        if data.get("credit") is None:
            raise VastAPIError("Vast.ai account response is missing 'credit'")
        credit = _optional_float(data.get("credit"))
        if credit is None:
            raise VastAPIError("Vast.ai account response has invalid 'credit'")
        balance = _optional_float(data.get("balance"))
        raw = dict(payload) if isinstance(payload, Mapping) else {"value": payload}
        return VastAccount(credit=credit, balance=balance, raw=raw)

    def get_credit(self) -> float:
        return self.account().credit

    def list_instances(self) -> list[VastInstance]:
        payload = self._request("GET", "/instances/")
        items: Any = None
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, Mapping):
            items = payload.get("instances")
            if items is None:
                items = payload.get("data")
        if not isinstance(items, list):
            raise VastAPIError("Unexpected Vast.ai instances response shape")
        instances: list[VastInstance] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise VastAPIError("Vast.ai instance entry must be a JSON object")
            instances.append(VastInstance.from_api(item))
        return instances

    def get_instance(self, instance_id: int) -> VastInstance:
        target = int(instance_id)
        for instance in self.list_instances():
            if instance.id == target:
                return instance
        raise VastNotFoundError(f"Vast.ai instance {target} was not found", status_code=404)

    def _record_starting(self, instance_id: Any) -> None:
        if self.ledger is None:
            return
        upsert = getattr(self.ledger, "upsert_lease", None)
        if callable(upsert):
            upsert(
                f"vast:{instance_id}",
                provider="vast",
                instance_id=str(instance_id),
                status="starting",
            )

    def _record_stopped(self, instance_id: Any) -> None:
        if self.ledger is None:
            return
        release = getattr(self.ledger, "release_lease", None)
        if callable(release):
            release(f"vast:{instance_id}", status="stopped")

    @staticmethod
    def _response_dict(payload: Any, action: str, instance_id: Any) -> dict[str, Any]:
        if payload is None:
            return {}
        if isinstance(payload, Mapping):
            return dict(payload)
        raise VastAPIError(f"Unexpected Vast.ai response for {action} of instance {instance_id}")

    def start_instance(self, instance_id: int) -> dict[str, Any]:
        payload = self._request(
            "PUT",
            f"/instances/{instance_id}/",
            json_body={"state": "running"},
        )
        result = self._response_dict(payload, "start_instance", instance_id)
        self._record_starting(instance_id)
        return result

    def stop_instance(self, instance_id: int) -> dict[str, Any]:
        payload = self._request(
            "PUT",
            f"/instances/{instance_id}/",
            json_body={"state": "stopped"},
        )
        result = self._response_dict(payload, "stop_instance", instance_id)
        self._record_stopped(instance_id)
        return result

    def wait_ready(
        self,
        instance_id: int,
        *,
        timeout: float = 300.0,
        poll_interval: float = 5.0,
        sleep: Callable[[float], None] | None = None,
    ) -> VastInstance:
        """Poll until the instance reports ``running`` or the timeout expires.

        This method only observes instance state; it never starts an instance.
        """

        sleep_fn = sleep if sleep is not None else self._sleep
        if sleep_fn is None:
            sleep_fn = time.sleep
        deadline = time.monotonic() + timeout
        while True:
            instance = self.get_instance(instance_id)
            status = str(instance.status).strip().lower()
            if status in READY_STATUSES:
                return instance
            now = time.monotonic()
            if now >= deadline:
                raise VastTimeoutError(
                    f"Timed out after {timeout}s waiting for Vast.ai instance "
                    f"{instance_id} to become ready (last status: {instance.status!r})"
                )
            remaining = deadline - now
            sleep_fn(max(0.0, min(poll_interval, remaining)))


__all__ = [
    "READY_STATUSES",
    "VastAPIError",
    "VastAccount",
    "VastClient",
    "VastConfigError",
    "VastInstance",
    "VastNotFoundError",
    "VastTimeoutError",
]
