"""Tests for the offline batch API adapter framework and providers."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

import struaxis.adapters.batch as batch_pkg  # noqa: E402
from struaxis.adapters.batch import (  # noqa: E402
    TERMINAL_STATUSES,
    AnthropicBatchProvider,
    BatchAPIError,
    BatchConfigError,
    BatchError,
    BatchExecutor,
    BatchJob,
    BatchProvider,
    BatchRequest,
    BatchResult,
    BatchTimeoutError,
    BatchValidationError,
    GeminiBatchProvider,
    OpenAIBatchProvider,
    is_terminal_status,
    normalize_status,
)
from struaxis.adapters.teacher import (  # noqa: E402
    TeacherBudgetError,
    TeacherBudgetGuard,
    TeacherBudgetPolicy,
)
from struaxis.core.errors import StruaxisError  # noqa: E402
from struaxis.ledger import Ledger  # noqa: E402
from struaxis.redaction import REDACTED  # noqa: E402

SECRET = "sk-test-batch-secret-123"
OPENAI_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextmanager
def make_client(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        client.close()


class FakeClock:
    """Deterministic monotonic clock advanced by sleep()."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


def openai_batch_payload(
    batch_id: str = "batch_abc",
    status: str = "validating",
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": batch_id,
        "object": "batch",
        "endpoint": "/v1/chat/completions",
        "input_file_id": "file-in-1",
        "completion_window": "24h",
        "status": status,
        "output_file_id": None,
        "error_file_id": None,
        "created_at": 1714508499,
        "expires_at": 1714536634,
        "request_counts": {"total": 2, "completed": 0, "failed": 0},
        "metadata": None,
    }
    payload.update(overrides)
    return payload


def anthropic_batch_payload(
    batch_id: str = "msgbatch_1",
    processing_status: str = "in_progress",
    counts: dict[str, int] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": batch_id,
        "type": "message_batch",
        "processing_status": processing_status,
        "request_counts": counts
        or {"processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
        "ended_at": None,
        "created_at": "2026-01-01T00:00:00Z",
        "expires_at": "2026-01-02T00:00:00Z",
        "cancel_initiated_at": None,
        "results_url": None,
    }
    payload.update(overrides)
    return payload


def gemini_operation(
    name: str = "batches/123456",
    state: str | None = "JOB_STATE_PENDING",
    *,
    done: bool = False,
    response: Any = None,
    error: Any = None,
    stats: dict[str, Any] | None = None,
    metadata_extra: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "@type": "type.googleapis.com/google.ai.generativelanguage.v1beta.GenerateContentBatch"
    }
    if state is not None:
        metadata["state"] = state
    if stats is not None:
        metadata["batchStats"] = stats
    if metadata_extra:
        metadata.update(metadata_extra)
    payload: dict[str, Any] = {"name": name, "metadata": metadata, "done": done}
    if response is not None:
        payload["response"] = response
    if error is not None:
        payload["error"] = error
    payload.update(extra)
    return payload


def parse_multipart(request: httpx.Request) -> dict[str, tuple[str | None, bytes]]:
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=", 1)[1].strip('"').encode()
    fields: dict[str, tuple[str | None, bytes]] = {}
    for chunk in request.content.split(b"--" + boundary):
        if chunk.startswith(b"--"):
            continue
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if b"\r\n\r\n" not in chunk:
            continue
        head, _, body = chunk.partition(b"\r\n\r\n")
        if body.endswith(b"\r\n"):
            body = body[:-2]
        headers_text = head.decode("utf-8")
        name = None
        filename = None
        for token in headers_text.replace('"; ', '"\n').splitlines():
            if 'filename="' in token:
                filename = token.split('filename="', 1)[1].split('"', 1)[0]
                token = token.replace(f'filename="{filename}"', "")
            if 'name="' in token:
                name = token.split('name="', 1)[1].split('"', 1)[0]
        if name is not None:
            fields[name] = (filename, body)
    return fields


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")


class StubProvider(BatchProvider):
    provider_name = "stub"

    def __init__(self, *, jobs: list[Any] | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("api_key_env", "STUB_API_KEY")
        kwargs.setdefault("base_url", "https://stub.test/v1")
        kwargs.setdefault("environ", {"STUB_API_KEY": SECRET})
        super().__init__(**kwargs)
        self.jobs = list(jobs or [])
        self.get_calls: list[str] = []

    def submit(self, requests: Any, **options: Any) -> BatchJob:
        raise NotImplementedError

    def get(self, batch_id: str) -> BatchJob:
        self.get_calls.append(batch_id)
        if not self.jobs:
            raise AssertionError("no stub job queued")
        item = self.jobs.pop(0) if len(self.jobs) > 1 else self.jobs[0]
        if isinstance(item, Exception):
            raise item
        return item

    def results(self, batch_id: str) -> list[BatchResult]:
        return []

    def cancel(self, batch_id: str) -> BatchJob:
        return self.get(batch_id)


def make_job(status: str = "in_progress", **overrides: Any) -> BatchJob:
    data: dict[str, Any] = {
        "batch_id": "batch-1",
        "status": status,
        "provider": "stub",
        "request_counts": {"total": 1, "completed": 1 if status == "completed" else 0},
    }
    data.update(overrides)
    return BatchJob(**data)


# ---------------------------------------------------------------------------
# Framework: public surface, errors, dataclasses, status normalization
# ---------------------------------------------------------------------------


def test_public_exports_and_error_hierarchy():
    expected = {
        "AnthropicBatchProvider",
        "BatchAPIError",
        "BatchConfigError",
        "BatchError",
        "BatchJob",
        "BatchProvider",
        "BatchRequest",
        "BatchResult",
        "BatchTimeoutError",
        "BatchValidationError",
        "GeminiBatchProvider",
        "OpenAIBatchProvider",
        "TERMINAL_STATUSES",
        "is_terminal_status",
        "normalize_status",
    }
    assert expected <= set(batch_pkg.__all__)
    for name in expected:
        assert hasattr(batch_pkg, name)

    assert issubclass(BatchError, StruaxisError)
    assert issubclass(BatchConfigError, BatchError)
    assert issubclass(BatchAPIError, BatchError)
    assert issubclass(BatchTimeoutError, BatchError)
    assert issubclass(BatchValidationError, BatchError)
    assert isinstance(BatchConfigError("bad"), ValueError)
    assert isinstance(BatchValidationError("bad"), ValueError)
    assert isinstance(BatchValidationError("bad"), BatchError)

    err = BatchAPIError("boom", status_code=503, code="overloaded", batch_status="failed")
    assert err.status_code == 503
    assert err.code == "overloaded"
    assert err.batch_status == "failed"
    assert "503" in repr(err)
    assert "boom" in str(err)
    assert BatchAPIError("boom").status_code is None
    assert BatchTimeoutError("slow").batch_id is None


def test_batch_api_error_redacts_message_code_and_repr():
    err = BatchAPIError(
        f"failed with {SECRET} Authorization: Bearer {SECRET}",
        status_code=401,
        code=f"bad_{SECRET}",
        secrets=(SECRET,),
    )
    assert SECRET not in str(err)
    assert SECRET not in repr(err)
    assert REDACTED in str(err)
    assert err.code is not None
    assert SECRET not in err.code
    assert REDACTED in err.code
    assert err.status_code == 401


def test_batch_request_copies_inputs_and_defaults():
    messages = [{"role": "user", "content": "hello"}]
    params = {"temperature": 0.2, "nested": {"values": [1]}}
    req = BatchRequest("req-1", messages, params)
    messages[0]["content"] = "mutated"
    params["nested"]["values"].append(2)
    params["temperature"] = 0.9
    assert req.custom_id == "req-1"
    assert req.messages == [{"role": "user", "content": "hello"}]
    assert req.params == {"temperature": 0.2, "nested": {"values": [1]}}

    default_req = BatchRequest("req-2", tuple(messages), MappingProxyType({"n": 1}))
    assert default_req.params == {"n": 1}
    assert isinstance(default_req.params, dict)
    assert isinstance(default_req.messages, list)

    req3 = BatchRequest("req-3", [{"role": "user", "content": "x"}])
    assert req3.params == {}
    assert req3.params is not BatchRequest("req-4", [{"role": "user", "content": "x"}]).params


@pytest.mark.parametrize(
    "kwargs",
    [
        {"custom_id": "", "messages": [{"role": "user", "content": "x"}]},
        {"custom_id": "   ", "messages": [{"role": "user", "content": "x"}]},
        {"custom_id": 123, "messages": [{"role": "user", "content": "x"}]},
        {"custom_id": "id", "messages": []},
        {"custom_id": "id", "messages": "hello"},
        {"custom_id": "id", "messages": {"role": "user", "content": "hi"}},
        {"custom_id": "id", "messages": [1]},
        {"custom_id": "id", "messages": [{"content": "hi"}]},
        {"custom_id": "id", "messages": [{"role": "", "content": "hi"}]},
        {"custom_id": "id", "messages": [{"role": "user"}]},
        {"custom_id": "id", "messages": [{"role": "user", "content": "hi"}], "params": ["bad"]},
    ],
)
def test_batch_request_rejects_invalid_fields(kwargs: dict[str, Any]):
    with pytest.raises(BatchValidationError):
        BatchRequest(**kwargs)


def test_batch_job_and_result_defaults_and_raw_hidden_from_repr():
    job = BatchJob(
        batch_id="b1",
        status="completed",
        provider="stub",
        raw_status="completed",
        raw={"secret_marker": "SHOULD-NOT-APPEAR"},
    )
    assert job.request_counts == {}
    assert job.output_file_id is None
    assert job.error_file_id is None
    assert job.canceled_at is None
    assert job.expires_at is None
    assert job.raw_status == "completed"
    assert job.raw["secret_marker"] == "SHOULD-NOT-APPEAR"
    assert "SHOULD-NOT-APPEAR" not in repr(job)
    assert "b1" in repr(job)

    result = BatchResult(
        custom_id="req-1",
        content="hi",
        finish_reason="stop",
        usage={"total_tokens": 3},
        raw={"secret_marker": "SHOULD-NOT-APPEAR"},
    )
    assert result.error is None
    assert result.raw["secret_marker"] == "SHOULD-NOT-APPEAR"
    assert "SHOULD-NOT-APPEAR" not in repr(result)
    assert BatchResult("req-2").usage == {}
    assert BatchResult("req-2").content is None


def test_status_normalization_for_all_providers():
    assert {"completed", "failed", "expired", "canceled"} == TERMINAL_STATUSES
    for status in TERMINAL_STATUSES | {"pending", "in_progress", "canceling"}:
        assert is_terminal_status(status) is (status in TERMINAL_STATUSES)
    assert is_terminal_status("unknown") is False

    openai_map = {
        "validating": "pending",
        "in_progress": "in_progress",
        "finalizing": "in_progress",
        "cancelling": "canceling",
        "completed": "completed",
        "failed": "failed",
        "expired": "expired",
        "cancelled": "canceled",
    }
    for raw, expected in openai_map.items():
        assert normalize_status(raw, "openai") == expected

    assert normalize_status("in_progress", "anthropic") == "in_progress"
    assert normalize_status("canceling", "anthropic") == "canceling"
    assert normalize_status("ended", "anthropic") == "completed"
    all_canceled = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 2, "expired": 0}
    all_expired = {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 2}
    all_errored = {"processing": 0, "succeeded": 0, "errored": 2, "canceled": 0, "expired": 0}
    mixed = {"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0, "expired": 0}
    assert normalize_status("ended", "anthropic", request_counts=all_canceled) == "canceled"
    assert normalize_status("ended", "anthropic", request_counts=all_expired) == "expired"
    assert normalize_status("ended", "anthropic", request_counts=all_errored) == "completed"
    assert normalize_status("ended", "anthropic", request_counts=mixed) == "completed"

    gemini_map = {
        "BATCH_STATE_PENDING": "pending",
        "JOB_STATE_PENDING": "pending",
        "BATCH_STATE_RUNNING": "in_progress",
        "JOB_STATE_RUNNING": "in_progress",
        "BATCH_STATE_SUCCEEDED": "completed",
        "JOB_STATE_SUCCEEDED": "completed",
        "BATCH_STATE_FAILED": "failed",
        "JOB_STATE_FAILED": "failed",
        "BATCH_STATE_CANCELLED": "canceled",
        "JOB_STATE_CANCELLED": "canceled",
        "BATCH_STATE_EXPIRED": "expired",
        "JOB_STATE_EXPIRED": "expired",
        "BATCH_STATE_UNSPECIFIED": "unknown",
    }
    for raw, expected in gemini_map.items():
        assert normalize_status(raw, "gemini") == expected

    assert normalize_status("completed") == "completed"
    assert normalize_status("cancelled") == "canceled"
    assert normalize_status("something_new", "openai") == "unknown"
    assert normalize_status(None) == "unknown"
    assert normalize_status("") == "unknown"


def test_base_provider_is_abstract_and_validates_config():
    with pytest.raises(TypeError):
        BatchProvider(api_key_env="X", base_url="https://x.test/v1")  # type: ignore[abstract]

    bad_configs = [
        {"api_key_env": ""},
        {"api_key_env": "   "},
        {"base_url": ""},
        {"base_url": "  "},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("inf")},
        {"timeout": True},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": True},
        {"backoff_base": -0.1},
        {"backoff_base": float("nan")},
        {"backoff_max": -1.0},
        {"max_requests": 0},
        {"max_requests": -3},
        {"max_requests": True},
        {"max_requests": 1.5},
        {"max_result_lines": 0},
        {"max_result_lines": False},
        {"environ": ["not", "a", "mapping"]},
        {"sleep": "not-callable"},
        {"monotonic": 123},
    ]
    for overrides in bad_configs:
        kwargs: dict[str, Any] = {
            "api_key_env": "STUB_API_KEY",
            "base_url": "https://stub.test/v1",
            "environ": {"STUB_API_KEY": SECRET},
        }
        kwargs.update(overrides)
        with pytest.raises(BatchConfigError):
            StubProvider(**kwargs)


def test_provider_repr_and_constructor_never_expose_or_accept_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    providers = [
        (OpenAIBatchProvider(model="m"), "OPENAI_API_KEY"),
        (AnthropicBatchProvider(model="m"), "ANTHROPIC_API_KEY"),
        (GeminiBatchProvider(model="m"), "GEMINI_API_KEY"),
    ]
    for provider, env_name in providers:
        text = repr(provider)
        assert SECRET not in text
        assert env_name in text
        assert provider.client is None
        assert not hasattr(provider, "api_key")
    with pytest.raises(TypeError):
        OpenAIBatchProvider(model="m", api_key=SECRET)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        AnthropicBatchProvider(model="m", api_key=SECRET)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GeminiBatchProvider(model="m", api_key=SECRET)  # type: ignore[call-arg]


def test_package_import_is_lazy_and_missing_httpx_raises_adapter_unavailable():
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "src"
    code = "\n".join(
        [
            "import sys",
            "sys.modules['httpx'] = None",
            "import os",
            "os.environ['OPENAI_API_KEY'] = 'sk-dummy'",
            "import struaxis.adapters.batch as batch",
            "from struaxis.core.errors import AdapterUnavailableError",
            "p = batch.OpenAIBatchProvider(model='m')",
            "assert p.base_url == 'https://api.openai.com/v1'",
            "try:",
            "    p.get('batch-1')",
            "except AdapterUnavailableError as exc:",
            "    assert \"pip install 'struaxis[http]'\" in str(exc)",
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


def test_validate_requests_rejects_empty_duplicates_non_requests_and_excess(monkeypatch):
    provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, max_requests=2)
    valid = BatchRequest("req-1", [{"role": "user", "content": "hi"}])
    with pytest.raises(BatchValidationError):
        provider.submit([])
    with pytest.raises(BatchValidationError):
        provider.submit(["not-a-request"])
    with pytest.raises(BatchValidationError):
        provider.submit([valid, BatchRequest("req-1", [{"role": "user", "content": "dup"}])])
    with pytest.raises(BatchValidationError) as excinfo:
        provider.submit(
            [
                valid,
                BatchRequest("req-2", [{"role": "user", "content": "hi"}]),
                BatchRequest("req-3", [{"role": "user", "content": "hi"}]),
            ]
        )
    assert "max_requests" in str(excinfo.value)

    # A mutated inner messages list is caught defensively at submit time.
    mutated = BatchRequest("req-x", [{"role": "user", "content": "ok"}])
    mutated.messages.append({"role": "user"})  # type: ignore[union-attr]
    with pytest.raises(BatchValidationError):
        provider.submit([mutated])


# ---------------------------------------------------------------------------
# Framework: wait(), JSONL guards, client lifecycle
# ---------------------------------------------------------------------------


def test_wait_polls_until_completed_with_injected_sleep_and_monotonic():
    clock = FakeClock()
    jobs = [
        make_job("in_progress"),
        make_job("in_progress"),
        make_job("completed", raw_status="completed"),
    ]
    provider = StubProvider(jobs=jobs, sleep=clock.sleep, monotonic=clock.monotonic)
    job = provider.wait("batch-1", timeout=30.0, poll_interval=5.0)
    assert job.status == "completed"
    assert provider.get_calls == ["batch-1", "batch-1", "batch-1"]
    assert clock.sleeps == [5.0, 5.0]


def test_wait_returns_immediately_when_already_completed():
    clock = FakeClock()
    provider = StubProvider(jobs=[make_job("completed")], sleep=clock.sleep, monotonic=clock.monotonic)
    job = provider.wait("batch-1", timeout=1.0, poll_interval=0.25)
    assert job.status == "completed"
    assert provider.get_calls == ["batch-1"]
    assert clock.sleeps == []


def test_wait_uses_explicit_wait_sleep_and_monotonic_overrides():
    clock = FakeClock()
    provider = StubProvider(jobs=[make_job("in_progress"), make_job("completed")])
    job = provider.wait(
        "batch-1",
        timeout=10.0,
        poll_interval=3.0,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert job.status == "completed"
    assert clock.sleeps == [3.0]


def test_wait_timeout_raises_batch_timeout_error():
    clock = FakeClock()
    provider = StubProvider(
        jobs=[make_job("in_progress")], sleep=clock.sleep, monotonic=clock.monotonic
    )
    with pytest.raises(BatchTimeoutError) as excinfo:
        provider.wait("batch-1", timeout=10.0, poll_interval=5.0)
    exc = excinfo.value
    assert exc.batch_id == "batch-1"
    assert exc.timeout == 10.0
    assert "in_progress" in str(exc)
    assert "10.0" in str(exc)
    assert clock.sleeps == [5.0, 5.0]
    assert len(provider.get_calls) == 3


@pytest.mark.parametrize("status", ["failed", "expired", "canceled"])
def test_wait_terminal_failure_statuses_raise_redacted_api_error(status: str):
    clock = FakeClock()
    provider = StubProvider(
        jobs=[make_job(status, error=f"provider reason with {SECRET}")],
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    with pytest.raises(BatchAPIError) as excinfo:
        provider.wait("batch-1", timeout=5.0, poll_interval=1.0)
    exc = excinfo.value
    assert exc.batch_status == status
    assert exc.code == f"batch_{status}"
    assert status in str(exc)
    assert "provider reason" in str(exc)
    assert SECRET not in str(exc)
    assert SECRET not in repr(exc)
    assert REDACTED in str(exc)
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"poll_interval": 0},
        {"poll_interval": -0.5},
        {"poll_interval": float("nan")},
        {"poll_interval": float("inf")},
        {"poll_interval": False},
    ],
)
def test_wait_validates_positive_timeout_and_poll_interval(kwargs: dict[str, Any]):
    provider = StubProvider(jobs=[make_job("completed")])
    options: dict[str, Any] = {"timeout": 5.0, "poll_interval": 1.0}
    options.update(kwargs)
    with pytest.raises(BatchValidationError):
        provider.wait("batch-1", **options)
    assert provider.get_calls == []


@pytest.mark.parametrize("batch_id", ["", "   ", None, 123])
def test_wait_and_get_validate_batch_id(batch_id: Any):
    provider = StubProvider(jobs=[make_job("completed")])
    with pytest.raises(BatchValidationError):
        provider.wait(batch_id)
    assert provider.get_calls == []


def test_parse_jsonl_guard_skips_blank_lines_and_rejects_oversize_or_malformed():
    provider = StubProvider(jobs=[make_job("completed")], max_result_lines=2)
    rows = provider._parse_jsonl('{"a":1}\n\n{"a":2}\n', context="test", secrets=())
    assert rows == [{"a": 1}, {"a": 2}]
    with pytest.raises(BatchError) as excinfo:
        provider._parse_jsonl('{"a":1}\n{"a":2}\n{"a":3}\n', context="test", secrets=())
    assert "max_result_lines" in str(excinfo.value)
    with pytest.raises(BatchError):
        provider._parse_jsonl('{"a":1}\nnot json\n', context="test", secrets=())
    with pytest.raises(BatchError):
        provider._parse_jsonl("[1, 2]\n", context="test", secrets=())
    # Line numbers, not content or secrets, appear in malformed JSONL errors.
    with pytest.raises(BatchError) as excinfo2:
        provider._parse_jsonl(f'{{"a":1}}\n{{"bad": "{SECRET}"', context="test", secrets=(SECRET,))
    assert SECRET not in str(excinfo2.value)
    assert "line 2" in str(excinfo2.value)


def test_injected_client_is_not_closed_but_owned_client_is_closed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_batch_payload())

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        assert provider.client is client
        provider.get("batch-abc")
        provider.close()
        assert not client.is_closed
        assert provider.client is client
        with provider as entered:
            assert entered is provider
        assert not client.is_closed

    owned = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET})
    created = owned._ensure_client()
    assert owned.client is created
    assert not created.is_closed
    owned.close()
    assert created.is_closed
    assert owned.client is None
    owned.close()  # idempotent
    with OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}) as provider2:
        created2 = provider2._ensure_client()
    assert created2.is_closed
    assert provider2.client is None


# ---------------------------------------------------------------------------
# OpenAI Batch provider
# ---------------------------------------------------------------------------


def test_openai_submit_uploads_jsonl_creates_batch_and_maps_job():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST" and request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in-1", "object": "file", "purpose": "batch"})
        if request.method == "POST" and request.url.path == "/v1/batches":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_abc",
                    status="validating",
                    expires_at=1714536634,
                    raw_marker="RAW-ONLY",
                ),
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    requests = [
        BatchRequest(
            "req-1",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "Hello"}],
            {"temperature": 0.7},
        ),
        BatchRequest("req-2", [{"role": "user", "content": "Second"}], {"max_tokens": 32}),
    ]
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="gpt-config",
            default_params={"temperature": 0.2, "max_tokens": 64},
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
        )
        job = provider.submit(requests, metadata={"description": "nightly"})

    assert len(seen) == 2
    upload, create = seen

    # 1) Multipart JSONL upload.
    assert upload.url == httpx.URL("https://api.openai.com/v1/files")
    assert upload.headers["authorization"] == f"Bearer {SECRET}"
    assert upload.headers["content-type"].startswith("multipart/form-data; boundary=")
    fields = parse_multipart(upload)
    assert fields["purpose"] == (None, b"batch")
    filename, payload_bytes = fields["file"]
    assert filename == "batch.jsonl"
    lines = [json.loads(line) for line in payload_bytes.decode("utf-8").splitlines()]
    assert lines == [
        {
            "custom_id": "req-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "temperature": 0.7,
                "max_tokens": 64,
                "model": "gpt-config",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Hello"},
                ],
            },
        },
        {
            "custom_id": "req-2",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "temperature": 0.2,
                "max_tokens": 32,
                "model": "gpt-config",
                "messages": [{"role": "user", "content": "Second"}],
            },
        },
    ]
    assert payload_bytes.endswith(b"\n")

    # 2) Batch creation.
    assert create.url == httpx.URL("https://api.openai.com/v1/batches")
    assert create.headers["authorization"] == f"Bearer {SECRET}"
    assert create.headers["content-type"] == "application/json"
    assert json.loads(create.content) == {
        "input_file_id": "file-in-1",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "metadata": {"description": "nightly"},
    }

    assert job.batch_id == "batch_abc"
    assert job.status == "pending"
    assert job.raw_status == "validating"
    assert job.provider == "openai"
    assert job.request_counts == {"total": 2, "completed": 0, "failed": 0}
    assert job.output_file_id is None
    assert job.error_file_id is None
    assert job.expires_at == 1714536634
    assert job.canceled_at is None
    assert job.raw["raw_marker"] == "RAW-ONLY"
    assert "RAW-ONLY" not in repr(job)


def test_openai_submit_without_metadata_and_custom_base_url():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-9"})
        return httpx.Response(200, json=openai_batch_payload(batch_id="batch_9", status="completed"))

    req = BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": "gpt-x"})
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            base_url="https://proxy.test/v1/",
            model=None,
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
        )
        job = provider.submit(iter([req]))
    assert [str(r.url) for r in seen] == [
        "https://proxy.test/v1/files",
        "https://proxy.test/v1/batches",
    ]
    assert json.loads(seen[1].content) == {
        "input_file_id": "file-9",
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
    }
    assert job.status == "completed"


def test_openai_per_request_model_overrides_config_and_mixed_models_rejected():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-9"})
        return httpx.Response(200, json=openai_batch_payload(batch_id="batch_9", status="validating"))

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="gpt-config", environ={"OPENAI_API_KEY": SECRET}, client=client
        )
        req = BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": "gpt-request"})
        with pytest.raises(BatchValidationError) as excinfo:
            provider.submit(
                [
                    req,
                    BatchRequest(
                        "req-2", [{"role": "user", "content": "hi"}], {"model": "gpt-other"}
                    ),
                ]
            )
        assert "same model" in str(excinfo.value)
        assert seen == []
        provider.submit([req])

    assert len(seen) == 2
    fields = parse_multipart(seen[0])
    lines = [json.loads(line) for line in fields["file"][1].decode("utf-8").splitlines()]
    assert lines[0]["body"]["model"] == "gpt-request"


@pytest.mark.parametrize(
    "overrides",
    [
        {"endpoint": ""},
        {"endpoint": "v1/chat/completions"},
        {"completion_window": ""},
        {"model": ""},
        {"model": 123},
        {"default_params": ["not", "a", "mapping"]},
        {"timeout": 0},
        {"max_retries": -1},
    ],
)
def test_openai_config_validation(overrides: dict[str, Any]):
    kwargs: dict[str, Any] = {"model": "m", "environ": {"OPENAI_API_KEY": SECRET}}
    kwargs.update(overrides)
    with pytest.raises(BatchConfigError):
        OpenAIBatchProvider(**kwargs)


def test_openai_submit_validation_errors_happen_offline():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("no HTTP call expected")

    req = BatchRequest("req-1", [{"role": "user", "content": "hi"}])
    with make_client(handler) as client:
        no_model = OpenAIBatchProvider(environ={"OPENAI_API_KEY": SECRET}, client=client)
        with pytest.raises(BatchConfigError):
            no_model.submit([req])

        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        for params in ({"model": ""}, {"model": "   "}, {"model": 123}):
            with pytest.raises(BatchValidationError):
                provider.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}], params)])
        with pytest.raises(BatchValidationError):
            provider.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"stream": True})])
        with pytest.raises(BatchValidationError):
            provider.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"bad": object()})])
        with pytest.raises(BatchValidationError):
            provider.submit([req], metadata=["bad"])
        with pytest.raises(BatchValidationError):
            provider.submit([req], metadata={"k": 1})  # type: ignore[dict-item]
        with pytest.raises(BatchValidationError) as excinfo:
            provider.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"bad": object()})])
        assert "JSON serializable" in str(excinfo.value)
    assert calls == []


def test_openai_missing_api_key_and_env_read_at_request_time(monkeypatch):
    auth_headers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers.append(request.headers["authorization"])
        return httpx.Response(200, json=openai_batch_payload(status="completed"))

    env: dict[str, str] = {}
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ=env, client=client)
        for bad in ("missing", "", "   "):
            if bad != "missing":
                env["OPENAI_API_KEY"] = bad
            with pytest.raises(BatchConfigError) as excinfo:
                provider.get("batch_abc")
            message = str(excinfo.value)
            assert "OPENAI_API_KEY" in message
            assert SECRET not in message

        env["OPENAI_API_KEY"] = "sk-first"
        provider.get("batch_abc")
        env["OPENAI_API_KEY"] = "sk-second"
        provider.get("batch_abc")
    assert auth_headers == ["Bearer sk-first", "Bearer sk-second"]

    # Default os.environ lookup and custom variable name.
    seen: list[str] = []

    def handler2(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json=openai_batch_payload(status="completed"))

    with make_client(handler2) as client:
        provider2 = OpenAIBatchProvider(
            model="m", api_key_env="CUSTOM_OPENAI_KEY", environ=None, client=client
        )
        monkeypatch.delenv("CUSTOM_OPENAI_KEY", raising=False)
        with pytest.raises(BatchConfigError) as excinfo:
            provider2.get("batch_abc")
        assert "CUSTOM_OPENAI_KEY" in str(excinfo.value)
        monkeypatch.setenv("CUSTOM_OPENAI_KEY", "sk-from-os")
        provider2.get("batch_abc")
    assert seen == ["Bearer sk-from-os"]


def test_openai_get_cancel_paths_headers_and_status_mapping():
    seen: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers["authorization"]))
        if request.url.path == "/v1/batches/batch_abc":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    status="completed",
                    output_file_id="file-out",
                    error_file_id="file-err",
                    cancelled_at=1714508600,
                    expires_at=1714536634,
                    request_counts={"total": 2, "completed": 1, "failed": 1},
                ),
            )
        if request.url.path == "/v1/batches/batch_abc/cancel":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    status="cancelling",
                    cancelled_at=1714508600,
                    request_counts={"total": 2, "completed": 1, "failed": 0},
                ),
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        job = provider.get("batch_abc")
        canceled = provider.cancel("batch_abc")
        with pytest.raises(BatchValidationError):
            provider.get("")
        with pytest.raises(BatchValidationError):
            provider.cancel("  ")

    assert seen == [
        ("GET", "/v1/batches/batch_abc", f"Bearer {SECRET}"),
        ("POST", "/v1/batches/batch_abc/cancel", f"Bearer {SECRET}"),
    ]
    assert job.status == "completed"
    assert job.raw_status == "completed"
    assert job.output_file_id == "file-out"
    assert job.error_file_id == "file-err"
    assert job.canceled_at == 1714508600
    assert job.request_counts == {"total": 2, "completed": 1, "failed": 1}
    assert canceled.status == "canceling"
    assert canceled.raw_status == "cancelling"
    assert canceled.canceled_at == 1714508600


def test_openai_separate_cancelled_status_normalizes_to_canceled():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=openai_batch_payload(status="cancelled", cancelled_at=1714508600)
        )

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        job = provider.get("batch_abc")
    assert job.status == "canceled"
    assert job.raw_status == "cancelled"


def test_openai_results_parses_output_and_error_files_and_redacts_errors():
    output_rows = [
        {
            "id": "batch_req_2",
            "custom_id": "req-2",
            "raw_marker": "RAW-OUTPUT",
            "response": {
                "status_code": 200,
                "request_id": "r2",
                "body": {
                    "id": "chatcmpl-2",
                    "object": "chat.completion",
                    "model": "gpt-returned",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "second answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": dict(OPENAI_USAGE),
                },
            },
            "error": None,
        },
        {
            "id": "batch_req_3",
            "custom_id": "req-3",
            "response": None,
            "error": {"code": "rate_limit_exceeded", "message": f"slow down {SECRET}"},
        },
        {
            "id": "batch_req_1",
            "custom_id": "req-1",
            "response": {
                "status_code": 200,
                "request_id": "r1",
                "body": {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}],
                            },
                            "finish_reason": "length",
                        }
                    ],
                },
            },
            "error": None,
        },
        {
            "id": "batch_req_5",
            "custom_id": "req-5",
            "response": {
                "status_code": 400,
                "request_id": "r5",
                "body": {"error": {"type": "invalid_request_error", "message": f"bad {SECRET}"}},
            },
            "error": None,
        },
    ]
    error_rows = [
        {
            "id": "batch_req_4",
            "custom_id": "req-4",
            "response": None,
            "error": {
                "code": "batch_expired",
                "message": "This request could not be executed before the completion window expired.",
            },
        }
    ]
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/v1/batches/batch_done":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_done",
                    status="completed",
                    output_file_id="file-out",
                    error_file_id="file-err",
                ),
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(output_rows) + b"\n")
        if request.url.path == "/v1/files/file-err/content":
            return httpx.Response(200, content=jsonl_bytes(error_rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        results = provider.results("batch_done")

    assert seen == [
        ("GET", "/v1/batches/batch_done"),
        ("GET", "/v1/files/file-out/content"),
        ("GET", "/v1/files/file-err/content"),
    ]
    by_id = {result.custom_id: result for result in results}
    assert [result.custom_id for result in results] == ["req-2", "req-3", "req-1", "req-5", "req-4"]

    ok2 = by_id["req-2"]
    assert ok2.content == "second answer"
    assert ok2.error is None
    assert ok2.finish_reason == "stop"
    assert ok2.usage == OPENAI_USAGE
    assert ok2.raw["raw_marker"] == "RAW-OUTPUT"
    assert "RAW-OUTPUT" not in repr(ok2)

    ok1 = by_id["req-1"]
    assert ok1.content == "part one part two"
    assert ok1.finish_reason == "length"
    assert ok1.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    assert by_id["req-3"].content is None
    assert by_id["req-3"].error is not None
    assert "rate_limit_exceeded" in by_id["req-3"].error
    assert SECRET not in by_id["req-3"].error
    assert REDACTED in by_id["req-3"].error

    assert by_id["req-5"].error is not None
    assert "invalid_request_error" in by_id["req-5"].error
    assert SECRET not in by_id["req-5"].error
    assert REDACTED in by_id["req-5"].error

    expired = by_id["req-4"]
    assert expired.content is None
    assert expired.error is not None
    assert "batch_expired" in expired.error
    assert "completion window expired" in expired.error


def test_openai_results_requires_completed_and_handles_missing_or_empty_files():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/batches/batch_running":
            return httpx.Response(200, json=openai_batch_payload(status="in_progress"))
        if request.url.path == "/v1/batches/batch_failed":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    status="failed",
                    errors={
                        "object": "list",
                        "data": [
                            {
                                "code": "invalid_file",
                                "message": f"file problem {SECRET}",
                                "line": None,
                                "param": None,
                            }
                        ],
                    },
                ),
            )
        if request.url.path == "/v1/batches/batch_no_files":
            return httpx.Response(200, json=openai_batch_payload(status="completed"))
        if request.url.path == "/v1/batches/batch_empty":
            return httpx.Response(
                200, json=openai_batch_payload(status="completed", output_file_id="file-empty")
            )
        if request.url.path == "/v1/batches/batch_error_only":
            return httpx.Response(
                200, json=openai_batch_payload(status="completed", error_file_id="file-err")
            )
        if request.url.path == "/v1/files/file-empty/content":
            return httpx.Response(200, content=b"\n\n")
        if request.url.path == "/v1/files/file-err/content":
            return httpx.Response(
                200,
                content=jsonl_bytes(
                    [
                        {
                            "id": "batch_req_9",
                            "custom_id": "req-9",
                            "response": None,
                            "error": {"code": "batch_expired", "message": "expired"},
                        }
                    ]
                ),
            )
        raise AssertionError(f"unexpected request {request.url}")

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}, client=client)
        with pytest.raises(BatchError) as excinfo:
            provider.results("batch_running")
        assert not isinstance(excinfo.value, BatchAPIError)
        assert "in_progress" in str(excinfo.value)
        with pytest.raises(BatchAPIError) as excinfo2:
            provider.results("batch_failed")
        exc = excinfo2.value
        assert exc.batch_status == "failed"
        assert exc.code == "batch_failed"
        assert "file problem" in str(exc)
        assert SECRET not in str(exc)
        assert REDACTED in str(exc)

        assert provider.results("batch_no_files") == []
        assert provider.results("batch_empty") == []
        error_only = provider.results("batch_error_only")
        assert [r.custom_id for r in error_only] == ["req-9"]
        assert error_only[0].error is not None and "batch_expired" in error_only[0].error

    assert calls == [
        "/v1/batches/batch_running",
        "/v1/batches/batch_failed",
        "/v1/batches/batch_no_files",
        "/v1/batches/batch_empty",
        "/v1/files/file-empty/content",
        "/v1/batches/batch_error_only",
        "/v1/files/file-err/content",
    ]


def test_openai_results_malformed_lines_and_max_result_lines_guard():
    lines = [
        {
            "custom_id": "req-1",
            "response": {"status_code": 200, "body": {"choices": []}},
            "error": None,
        },
        {"custom_id": "req-2", "response": {"status_code": 200, "body": {}}, "error": None},
    ]
    responses: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/batches/"):
            return httpx.Response(
                200, json=openai_batch_payload(status="completed", output_file_id="file-out")
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(lines))
        raise AssertionError(f"unexpected request {request.url}")

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="m", environ={"OPENAI_API_KEY": SECRET}, client=client, max_result_lines=1
        )
        with pytest.raises(BatchError) as excinfo:
            provider.results("batch_done")
        assert "max_result_lines" in str(excinfo.value)

    for payload_text, expected_fragment in [
        ("not-json\n", "malformed JSONL"),
        (json.dumps({"response": None, "error": None}) + "\n", "custom_id"),
        (json.dumps({"custom_id": "req-1", "response": None, "error": None}) + "\n", "neither"),
        (
            json.dumps(
                {"custom_id": "req-1", "response": {"status_code": 200, "body": {}}, "error": None}
            )
            + "\n",
            "choices",
        ),
    ]:
        def handler2(request: httpx.Request, payload_text=payload_text) -> httpx.Response:
            if request.url.path.startswith("/v1/batches/"):
                return httpx.Response(
                    200, json=openai_batch_payload(status="completed", output_file_id="file-out")
                )
            return httpx.Response(200, content=payload_text.encode("utf-8"))

        with make_client(handler2) as client:
            provider = OpenAIBatchProvider(
                model="m", environ={"OPENAI_API_KEY": SECRET}, client=client
            )
            with pytest.raises(BatchError) as excinfo:
                provider.results("batch_done")
            assert expected_fragment in str(excinfo.value)
        responses.append(expected_fragment)
    assert len(responses) == 4


def test_openai_api_error_redaction_and_traceback():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": f"bad key {SECRET} (Authorization: Bearer {SECRET})",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": f"bad_{SECRET}",
                }
            },
        )

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="m", environ={"OPENAI_API_KEY": SECRET}, client=client, max_retries=0
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("batch_abc")

    exc = excinfo.value
    assert exc.status_code == 400
    assert exc.code is not None and SECRET not in exc.code and REDACTED in exc.code
    for text in (str(exc), repr(exc), "".join(traceback.format_exception(exc))):
        assert SECRET not in text
        assert "HTTP 400" in text
    assert REDACTED in str(exc)
    assert "batch retrieve" in str(exc)
    assert "bad key" in str(exc)


def test_openai_api_error_with_non_json_body_is_redacted():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text=f"upstream exploded with {SECRET}", headers={"x": "y"})

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="m", environ={"OPENAI_API_KEY": SECRET}, client=client, max_retries=0
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("batch_abc")
    exc = excinfo.value
    assert exc.status_code == 502
    assert exc.code is None
    assert SECRET not in str(exc)
    assert REDACTED in str(exc)
    assert "upstream exploded" in str(exc)


def test_openai_retries_retryable_statuses_and_honors_retry_after(caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.batch")
    clock = FakeClock()
    responses = [
        httpx.Response(500, json={"error": {"message": f"oops {SECRET}"}}),
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error": {"message": "slow"}}),
        httpx.Response(200, json=openai_batch_payload(status="completed")),
        httpx.Response(
            429,
            headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"},
            json={"error": {"message": "wait"}},
        ),
        httpx.Response(503, json={"error": {"message": "unavailable"}}),
        httpx.Response(503, json={"error": {"message": f"still down {SECRET}"}}),
    ]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return responses.pop(0)

    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="m",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            max_retries=2,
            backoff_base=0.5,
            backoff_max=8.0,
            sleep=clock.sleep,
        )
        job = provider.get("batch_abc")
        assert job.status == "completed"
        assert calls == 3
        # attempt 0: 0.5; attempt 1: Retry-After 2.0 verbatim.
        assert clock.sleeps == [0.5, 2.0]
        assert clock.now == 2.5

        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("batch_abc")
        assert excinfo.value.status_code == 503
        assert SECRET not in str(excinfo.value)
        assert calls == 6
        # attempt 0 -> 0.5 (HTTP-date falls back); attempt 1 -> 1.0.
        assert clock.sleeps == [0.5, 2.0, 0.5, 1.0]

    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert SECRET not in log_text
    assert "status=500" in log_text
    assert "status=429" in log_text
    assert "attempt=1/3" in log_text


def test_openai_retries_transport_errors_and_does_not_retry_non_retryable():
    clock = FakeClock()
    calls = 0
    actions = ["connect", "401", "connect", "ok"]

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        action = actions.pop(0)
        if action == "connect":
            raise httpx.ConnectError(f"cannot connect {SECRET}")
        if action == "401":
            return httpx.Response(401, json={"error": {"message": "nope", "type": "auth"}})
        return httpx.Response(200, json=openai_batch_payload(status="completed"))

    with make_client(flaky_handler) as client:
        provider = OpenAIBatchProvider(
            model="m",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            max_retries=1,
            backoff_base=0.5,
            sleep=clock.sleep,
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("batch_abc")
        assert excinfo.value.status_code == 401
        # Transport error retried once (sleep 0.5), then 401 was not retried.
        assert calls == 2
        assert clock.sleeps == [0.5]

        # Retry succeeds on the second attempt after another transport error.
        clock.sleeps.clear()
        job = provider.get("batch_abc")
        assert job.status == "completed"
        assert calls == 4
        assert clock.sleeps == [0.5]

    # Separate exhaustion path.
    transport_clock = FakeClock()

    def always_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timed out with {SECRET}")

    with make_client(always_fail) as client:
        provider2 = OpenAIBatchProvider(
            model="m",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            max_retries=2,
            backoff_base=1.0,
            sleep=transport_clock.sleep,
        )
        with pytest.raises(BatchAPIError) as excinfo2:
            provider2.get("batch_abc")
        exc = excinfo2.value
        assert exc.status_code is None
        assert "ReadTimeout" in str(exc)
        assert "attempt" in str(exc)
        assert SECRET not in str(exc)
        assert SECRET not in repr(exc)
        assert SECRET not in "".join(traceback.format_exception(exc))
        assert transport_clock.sleeps == [1.0, 2.0]

    # Unexpected client exceptions are not retried.
    unexpected_calls = 0

    def broken(request: httpx.Request) -> httpx.Response:
        nonlocal unexpected_calls
        unexpected_calls += 1
        raise RuntimeError("bug in client")

    with make_client(broken) as client:
        provider3 = OpenAIBatchProvider(
            model="m", environ={"OPENAI_API_KEY": SECRET}, client=client, max_retries=3
        )
        with pytest.raises(RuntimeError, match="bug in client"):
            provider3.get("batch_abc")
    assert unexpected_calls == 1


def test_openai_get_malformed_json_and_missing_fields_raise_batch_error():
    payloads = [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={"status": "completed"}),
        httpx.Response(200, json={"id": "batch_1"}),
    ]

    for response in payloads:
        def handler(request: httpx.Request, response=response) -> httpx.Response:
            return response

        with make_client(handler) as client:
            provider = OpenAIBatchProvider(
                model="m", environ={"OPENAI_API_KEY": SECRET}, client=client
            )
            with pytest.raises(BatchError) as excinfo:
                provider.get("batch_1")
            assert not isinstance(excinfo.value, BatchAPIError)
            assert SECRET not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Anthropic Message Batches provider
# ---------------------------------------------------------------------------


def test_anthropic_submit_builds_requests_maps_system_and_parses_job():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=anthropic_batch_payload())

    requests = [
        BatchRequest(
            "req-1",
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Bye"},
            ],
            {"temperature": 0.3, "max_tokens": 256, "model": "claude-request"},
        ),
        BatchRequest(
            "req-2",
            [
                {"role": "system", "content": "S1"},
                {"role": "system", "content": "S2"},
                {"role": "user", "content": [{"type": "text", "text": "part"}]},
            ],
        ),
        BatchRequest(
            "req-3",
            [{"role": "system", "content": "Extra"}, {"role": "user", "content": "Q"}],
            {"system": "Existing", "top_k": 5},
        ),
    ]
    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-config",
            max_tokens=512,
            default_params={"metadata": {"user_id": "u1"}},
            environ={"ANTHROPIC_API_KEY": SECRET},
            client=client,
        )
        job = provider.submit(requests)

    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST"
    assert req.url == httpx.URL("https://api.anthropic.com/v1/messages/batches")
    assert req.headers["x-api-key"] == SECRET
    assert req.headers["anthropic-version"] == "2026-10-21"
    assert req.headers["content-type"] == "application/json"
    assert "authorization" not in req.headers

    body = json.loads(req.content)
    assert len(body["requests"]) == 3

    first = body["requests"][0]
    assert first["custom_id"] == "req-1"
    assert first["params"]["model"] == "claude-request"
    assert first["params"]["max_tokens"] == 256
    assert first["params"]["temperature"] == 0.3
    assert first["params"]["metadata"] == {"user_id": "u1"}
    assert first["params"]["system"] == "Be terse."
    assert first["params"]["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]

    second = body["requests"][1]
    assert second["custom_id"] == "req-2"
    assert second["params"]["model"] == "claude-config"
    assert second["params"]["max_tokens"] == 512
    assert second["params"]["system"] == [
        {"type": "text", "text": "S1"},
        {"type": "text", "text": "S2"},
    ]
    assert second["params"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "part"}]}
    ]

    third = body["requests"][2]
    assert third["custom_id"] == "req-3"
    assert third["params"]["top_k"] == 5
    assert third["params"]["system"] == [
        {"type": "text", "text": "Existing"},
        {"type": "text", "text": "Extra"},
    ]

    assert job.batch_id == "msgbatch_1"
    assert job.status == "in_progress"
    assert job.raw_status == "in_progress"
    assert job.provider == "anthropic"
    assert job.request_counts == {
        "total": 2,
        "completed": 0,
        "failed": 0,
        "processing": 2,
        "canceled": 0,
        "expired": 0,
    }
    assert job.output_file_id is None
    assert job.error_file_id is None
    assert job.expires_at == "2026-01-02T00:00:00Z"
    assert job.canceled_at is None


def test_anthropic_custom_version_header_and_message_content_string():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=anthropic_batch_payload())

    req = BatchRequest(
        "req-1", [{"role": "user", "content": "plain"}], {"system": "Keep existing system"}
    )
    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x",
            anthropic_version="2025-01-01",
            environ={"ANTHROPIC_API_KEY": SECRET},
            client=client,
        )
        provider.submit([req])
    assert seen[0].headers["anthropic-version"] == "2025-01-01"
    body = json.loads(seen[0].content)
    assert body == {
        "requests": [
            {
                "custom_id": "req-1",
                "params": {
                    "model": "claude-x",
                    "max_tokens": 1024,
                    "system": "Keep existing system",
                    "messages": [{"role": "user", "content": "plain"}],
                },
            }
        ]
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key_env": ""},
        {"base_url": ""},
        {"anthropic_version": ""},
        {"anthropic_version": 1},
        {"model": ""},
        {"max_tokens": 0},
        {"max_tokens": -1},
        {"max_tokens": True},
        {"max_tokens": 1.5},
        {"default_params": ["bad"]},
        {"timeout": 0},
    ],
)
def test_anthropic_config_validation(overrides: dict[str, Any]):
    kwargs: dict[str, Any] = {"model": "m", "environ": {"ANTHROPIC_API_KEY": SECRET}}
    kwargs.update(overrides)
    with pytest.raises(BatchConfigError):
        AnthropicBatchProvider(**kwargs)


def test_anthropic_submit_validation_errors_happen_offline():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("no HTTP call expected")

    with make_client(handler) as client:
        env = {"ANTHROPIC_API_KEY": SECRET}
        no_model = AnthropicBatchProvider(environ=env, client=client)
        with pytest.raises(BatchConfigError):
            no_model.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}])])

        provider = AnthropicBatchProvider(model="claude-x", environ=env, client=client)
        bad_requests = [
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": ""}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": 123}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"max_tokens": 0}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"max_tokens": True}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"max_tokens": "10"}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"stream": True}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"bad": object()}),
            BatchRequest("req-1", [{"role": "system", "content": "only system"}]),
            BatchRequest("req-1", [{"role": "tool", "content": "nope"}]),
            BatchRequest("req-1", [{"role": "user", "content": 123}]),
            BatchRequest("req with space", [{"role": "user", "content": "hi"}]),
            BatchRequest("req.with.dot", [{"role": "user", "content": "hi"}]),
            BatchRequest("x" * 65, [{"role": "user", "content": "hi"}]),
        ]
        for request in bad_requests:
            with pytest.raises(BatchValidationError):
                provider.submit([request])

        duplicate = [
            BatchRequest("req-1", [{"role": "user", "content": "a"}]),
            BatchRequest("req-1", [{"role": "user", "content": "b"}]),
        ]
        with pytest.raises(BatchValidationError):
            provider.submit(duplicate)
    assert calls == []


def test_anthropic_accepts_64_char_custom_id_and_system_block_content():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=anthropic_batch_payload())

    req = BatchRequest(
        "x" * 64,
        [
            {"role": "system", "content": [{"type": "text", "text": "block sys"}]},
            {"role": "user", "content": "hi"},
        ],
    )
    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
        )
        provider.submit([req])
    body = json.loads(seen[0].content)
    assert body["requests"][0]["custom_id"] == "x" * 64
    assert body["requests"][0]["params"]["system"] == [{"type": "text", "text": "block sys"}]


def test_anthropic_missing_api_key_and_env_read_at_request_time(monkeypatch):
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["x-api-key"])
        return httpx.Response(
            200,
            json=anthropic_batch_payload(
                processing_status="ended",
                counts={"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
            ),
        )

    env: dict[str, str] = {}
    with make_client(handler) as client:
        provider = AnthropicBatchProvider(model="claude-x", environ=env, client=client)
        for value in (None, "", "   "):
            if value is not None:
                env["ANTHROPIC_API_KEY"] = value
            with pytest.raises(BatchConfigError) as excinfo:
                provider.get("msgbatch_1")
            assert "ANTHROPIC_API_KEY" in str(excinfo.value)
            assert SECRET not in str(excinfo.value)
        env["ANTHROPIC_API_KEY"] = "sk-ant-first"
        provider.get("msgbatch_1")
        env["ANTHROPIC_API_KEY"] = "sk-ant-second"
        provider.get("msgbatch_1")
    assert keys == ["sk-ant-first", "sk-ant-second"]

    with make_client(handler) as client:
        provider2 = AnthropicBatchProvider(
            model="claude-x", api_key_env="CUSTOM_ANT_KEY", environ=None, client=client
        )
        monkeypatch.delenv("CUSTOM_ANT_KEY", raising=False)
        with pytest.raises(BatchConfigError) as excinfo:
            provider2.get("msgbatch_1")
        assert "CUSTOM_ANT_KEY" in str(excinfo.value)
        monkeypatch.setenv("CUSTOM_ANT_KEY", "sk-ant-os")
        provider2.get("msgbatch_1")
    assert keys[-1] == "sk-ant-os"


def test_anthropic_get_cancel_and_status_normalization():
    seen: list[tuple[str, str, str, str]] = []
    responses = [
        anthropic_batch_payload(processing_status="in_progress"),
        anthropic_batch_payload(
            processing_status="canceling",
            cancel_initiated_at="2026-01-01T01:00:00Z",
            counts={"processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            ended_at="2026-01-01T02:00:00Z",
            results_url="https://api.anthropic.com/v1/messages/batches/msgbatch_1/results",
            counts={"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 0, "canceled": 2, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 2},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 1, "errored": 0, "canceled": 1, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 2, "canceled": 0, "expired": 0},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                request.method,
                request.url.path,
                request.headers["x-api-key"],
                request.headers["anthropic-version"],
            )
        )
        return httpx.Response(200, json=responses.pop(0))

    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
        )
        first = provider.get("msgbatch_1")
        canceled = provider.cancel("msgbatch_1")
        mixed = provider.get("msgbatch_1")
        all_canceled = provider.get("msgbatch_1")
        all_expired = provider.get("msgbatch_1")
        partial = provider.get("msgbatch_1")
        all_errored = provider.get("msgbatch_1")
        with pytest.raises(BatchValidationError):
            provider.get("   ")
        with pytest.raises(BatchValidationError):
            provider.cancel("")

    assert seen[0] == ("GET", "/v1/messages/batches/msgbatch_1", SECRET, "2026-10-21")
    assert seen[1] == ("POST", "/v1/messages/batches/msgbatch_1/cancel", SECRET, "2026-10-21")
    assert first.status == "in_progress"
    assert canceled.status == "canceling"
    assert canceled.raw_status == "canceling"
    assert canceled.canceled_at == "2026-01-01T01:00:00Z"
    assert mixed.status == "completed"
    assert mixed.raw_status == "ended"
    assert mixed.request_counts == {
        "total": 2,
        "completed": 1,
        "failed": 1,
        "processing": 0,
        "canceled": 0,
        "expired": 0,
    }
    assert all_canceled.status == "canceled"
    assert all_expired.status == "expired"
    assert partial.status == "completed"
    assert all_errored.status == "completed"


def test_anthropic_results_parses_all_result_types_and_redacts():
    seen: list[tuple[str, str]] = []
    rows = [
        {
            "custom_id": "req-1",
            "result": {
                "type": "succeeded",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-returned",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "thinking", "thinking": "hidden"},
                        {"type": "text", "text": "world"},
                    ],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 12,
                        "output_tokens": 8,
                        "cache_read_input_tokens": 3,
                    },
                },
            },
        },
        {
            "custom_id": "req-2",
            "result": {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"bad SECRET {SECRET} in request",
                    },
                    "request_id": "req_x",
                },
            },
        },
        {"custom_id": "req-3", "result": {"type": "canceled"}},
        {"custom_id": "req-4", "result": {"type": "expired"}},
        {
            "custom_id": "req-5",
            "result": {
                "type": "succeeded",
                "message": {
                    "id": "msg_5",
                    "content": [{"type": "text", "text": "raw marker result"}],
                    "stop_reason": "max_tokens",
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                    "raw_marker": "RAW-ANTHROPIC",
                },
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/v1/messages/batches/msgbatch_1":
            return httpx.Response(
                200,
                json=anthropic_batch_payload(
                    processing_status="ended",
                    counts={"processing": 0, "succeeded": 2, "errored": 1, "canceled": 1, "expired": 1},
                    results_url="https://api.anthropic.com/v1/messages/batches/msgbatch_1/results",
                ),
            )
        if request.url.path == "/v1/messages/batches/msgbatch_1/results":
            assert request.headers["x-api-key"] == SECRET
            assert request.headers["anthropic-version"] == "2026-10-21"
            return httpx.Response(200, content=jsonl_bytes(rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
        )
        results = provider.results("msgbatch_1")

    assert seen == [
        ("GET", "/v1/messages/batches/msgbatch_1"),
        ("GET", "/v1/messages/batches/msgbatch_1/results"),
    ]
    by_id = {result.custom_id: result for result in results}
    assert [r.custom_id for r in results] == ["req-1", "req-2", "req-3", "req-4", "req-5"]

    ok = by_id["req-1"]
    assert ok.content == "Hello world"
    assert ok.error is None
    assert ok.finish_reason == "end_turn"
    assert ok.usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    assert ok.raw["custom_id"] == "req-1"

    errored = by_id["req-2"]
    assert errored.content is None
    assert errored.error is not None
    assert "invalid_request_error" in errored.error
    assert "bad" in errored.error
    assert SECRET not in errored.error
    assert REDACTED in errored.error

    assert by_id["req-3"].error == "request canceled"
    assert by_id["req-3"].content is None
    assert by_id["req-4"].error == "request expired"

    fifth = by_id["req-5"]
    assert fifth.content == "raw marker result"
    assert fifth.finish_reason == "max_tokens"
    assert fifth.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert fifth.raw["result"]["message"]["raw_marker"] == "RAW-ANTHROPIC"
    assert "RAW-ANTHROPIC" not in repr(fifth)


def test_anthropic_results_requires_completed_and_handles_malformed():
    seen: list[str] = []
    payloads = [
        anthropic_batch_payload(processing_status="in_progress"),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 0, "canceled": 2, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 2},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 0, "errored": 2, "canceled": 0, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
        ),
        anthropic_batch_payload(
            processing_status="ended",
            counts={"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/v1/messages/batches/msgbatch_1/results":
            if seen.count("/v1/messages/batches/msgbatch_1/results") == 1:
                return httpx.Response(200, content=b"")
            return httpx.Response(
                200,
                content=jsonl_bytes(
                    [
                        {
                            "custom_id": "req-1",
                            "result": {
                                "type": "errored",
                                "error": {
                                    "type": "error",
                                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                                },
                            },
                        }
                    ]
                ),
            )
        return httpx.Response(200, json=payloads.pop(0))

    with make_client(handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
        )
        with pytest.raises(BatchError) as excinfo:
            provider.results("msgbatch_1")
        assert not isinstance(excinfo.value, BatchAPIError)
        assert "in_progress" in str(excinfo.value)
        with pytest.raises(BatchAPIError) as excinfo2:
            provider.results("msgbatch_1")
        assert excinfo2.value.batch_status == "canceled"
        with pytest.raises(BatchAPIError) as excinfo3:
            provider.results("msgbatch_1")
        assert excinfo3.value.batch_status == "expired"
        assert provider.results("msgbatch_1") == []
        error_results = provider.results("msgbatch_1")
        assert [r.custom_id for r in error_results] == ["req-1"]
        assert error_results[0].error is not None and "overloaded_error" in error_results[0].error
        assert seen.count("/v1/messages/batches/msgbatch_1/results") == 2

    # Malformed result lines raise BatchError.
    malformed_rows = [
        "not-json\n",
        json.dumps({"result": {"type": "succeeded"}}) + "\n",
        json.dumps({"custom_id": "req-1", "result": "bad"}) + "\n",
        json.dumps({"custom_id": "req-1", "result": {"type": "weird"}}) + "\n",
        json.dumps(
            {"custom_id": "req-1", "result": {"type": "succeeded", "message": "bad"}}
        )
        + "\n",
    ]
    for text in malformed_rows:
        def handler2(request: httpx.Request, text=text) -> httpx.Response:
            if request.url.path.endswith("/results"):
                return httpx.Response(200, content=text.encode("utf-8"))
            return httpx.Response(
                200,
                json=anthropic_batch_payload(
                    processing_status="ended",
                    counts={
                        "processing": 0,
                        "succeeded": 1,
                        "errored": 0,
                        "canceled": 0,
                        "expired": 0,
                    },
                ),
            )

        with make_client(handler2) as client:
            provider = AnthropicBatchProvider(
                model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
            )
            with pytest.raises(BatchError) as excinfo:
                provider.results("msgbatch_1")
            assert not isinstance(excinfo.value, BatchAPIError)


def test_anthropic_api_error_redaction_and_retries():
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": f"credit balance too low {SECRET}",
                },
            },
        )

    with make_client(error_handler) as client:
        provider = AnthropicBatchProvider(
            model="claude-x",
            environ={"ANTHROPIC_API_KEY": SECRET},
            client=client,
            max_retries=0,
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("msgbatch_1")
    exc = excinfo.value
    assert exc.status_code == 400
    assert exc.code == "invalid_request_error"
    for text in (str(exc), repr(exc), "".join(traceback.format_exception(exc))):
        assert SECRET not in text
        assert "400" in text
    assert REDACTED in str(exc)
    assert "credit balance too low" in str(exc)

    clock = FakeClock()
    responses = [
        httpx.Response(503, json={"type": "error", "error": {"type": "overloaded_error"}}),
        httpx.Response(
            200,
            json=anthropic_batch_payload(
                processing_status="ended",
                counts={"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
            ),
        ),
    ]

    def retry_handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_client(retry_handler) as client:
        provider2 = AnthropicBatchProvider(
            model="claude-x",
            environ={"ANTHROPIC_API_KEY": SECRET},
            client=client,
            max_retries=1,
            backoff_base=0.5,
            sleep=clock.sleep,
        )
        job = provider2.get("msgbatch_1")
    assert job.status == "completed"
    assert clock.sleeps == [0.5]

    # Non-retryable transport failures produce redacted API errors.
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connect failed {SECRET}")

    with make_client(broken) as client:
        provider3 = AnthropicBatchProvider(
            model="claude-x",
            environ={"ANTHROPIC_API_KEY": SECRET},
            client=client,
            max_retries=0,
        )
        with pytest.raises(BatchAPIError) as excinfo2:
            provider3.get("msgbatch_1")
    assert excinfo2.value.status_code is None
    assert SECRET not in str(excinfo2.value)
    assert REDACTED in str(excinfo2.value)


# ---------------------------------------------------------------------------
# Google Gemini Batch provider
# ---------------------------------------------------------------------------


def test_gemini_submit_inline_batch_payload_and_operation_mapping():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json=gemini_operation(
                name="batches/123456",
                state="JOB_STATE_PENDING",
                stats={
                    "requestCount": "2",
                    "successfulRequestCount": "0",
                    "failedRequestCount": "0",
                    "pendingRequestCount": "2",
                },
                metadata_extra={"raw_marker": "RAW-GEMINI"},
            ),
        )

    requests = [
        BatchRequest(
            "req-1",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Question"},
            ],
            {"generation_config": {"temperature": 0.2}},
        ),
        BatchRequest(
            "req-2",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Block A"},
                        {"type": "text", "text": "Block B"},
                    ],
                }
            ],
        ),
    ]
    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test",
            default_params={"generation_config": {"temperature": 0.5}},
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
        )
        job = provider.submit(requests, display_name="my-batch", priority=2)

    assert len(seen) == 1
    req = seen[0]
    assert req.method == "POST"
    assert req.url == httpx.URL(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:batchGenerateContent"
    )
    assert req.headers["x-goog-api-key"] == SECRET
    assert req.headers["content-type"] == "application/json"
    assert "key=" not in str(req.url)
    assert json.loads(req.content) == {
        "batch": {
            "display_name": "my-batch",
            "input_config": {
                "requests": {
                    "requests": [
                        {
                            "request": {
                                "generation_config": {"temperature": 0.2},
                                "contents": [
                                    {"role": "user", "parts": [{"text": "Hello"}]},
                                    {"role": "model", "parts": [{"text": "Hi"}]},
                                    {"role": "user", "parts": [{"text": "Question"}]},
                                ],
                                "system_instruction": {"parts": [{"text": "Be brief."}]},
                            },
                            "metadata": {"key": "req-1"},
                        },
                        {
                            "request": {
                                "generation_config": {"temperature": 0.5},
                                "contents": [
                                    {
                                        "role": "user",
                                        "parts": [{"text": "Block A"}, {"text": "Block B"}],
                                    }
                                ],
                            },
                            "metadata": {"key": "req-2"},
                        },
                    ]
                }
            },
            "priority": 2,
        }
    }

    assert job.batch_id == "batches/123456"
    assert job.status == "pending"
    assert job.raw_status == "JOB_STATE_PENDING"
    assert job.provider == "gemini"
    assert job.request_counts == {"total": 2, "completed": 0, "failed": 0, "processing": 2}
    assert job.output_file_id is None
    assert job.error_file_id is None
    assert job.raw["metadata"]["raw_marker"] == "RAW-GEMINI"
    assert "RAW-GEMINI" not in repr(job)


def test_gemini_submit_default_display_name_model_override_and_system_merge():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=gemini_operation(state="BATCH_STATE_PENDING"))

    req = BatchRequest(
        "req-1",
        [{"role": "system", "content": "Extra"}, {"role": "user", "content": "hi"}],
        {"model": "models/gemini-override", "system_instruction": {"parts": [{"text": "Existing"}]}},
    )
    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-default",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
        )
        provider.submit([req])
        provider.submit([req], display_name="explicit")

    first = json.loads(seen[0].content)
    assert seen[0].url.path.endswith("/models/gemini-override:batchGenerateContent")
    assert first["batch"]["display_name"] == "struaxis-batch"
    body = first["batch"]["input_config"]["requests"]["requests"][0]["request"]
    assert body["system_instruction"] == {
        "parts": [{"text": "Existing"}, {"text": "Extra"}]
    }
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert "model" not in body
    second = json.loads(seen[1].content)
    assert second["batch"]["display_name"] == "explicit"


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key_env": ""},
        {"base_url": ""},
        {"model": ""},
        {"model": 1},
        {"display_name": ""},
        {"default_params": ["bad"]},
        {"timeout": 0},
    ],
)
def test_gemini_config_validation(overrides: dict[str, Any]):
    kwargs: dict[str, Any] = {"model": "gemini-test", "environ": {"GEMINI_API_KEY": SECRET}}
    kwargs.update(overrides)
    with pytest.raises(BatchConfigError):
        GeminiBatchProvider(**kwargs)


def test_gemini_submit_validation_errors_happen_offline():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("no HTTP call expected")

    with make_client(handler) as client:
        env = {"GEMINI_API_KEY": SECRET}
        no_model = GeminiBatchProvider(environ=env, client=client)
        with pytest.raises(BatchConfigError):
            no_model.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}])])

        provider = GeminiBatchProvider(model="gemini-test", environ=env, client=client)
        bad_single = [
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": ""}),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": 123}),
            BatchRequest("req-1", [{"role": "system", "content": "only system"}]),
            BatchRequest("req-1", [{"role": "tool", "content": "nope"}]),
            BatchRequest("req-1", [{"role": "user", "content": 123}]),
            BatchRequest("req-1", [{"role": "user", "content": [{"type": "image_url", "url": "x"}]}]),
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"bad": object()}),
            BatchRequest(
                "req-1",
                [{"role": "system", "content": [{"inlineData": {"mimeType": "image/png", "data": "x"}}]},
                 {"role": "user", "content": "hi"}],
            ),
        ]
        for request in bad_single:
            with pytest.raises(BatchValidationError):
                provider.submit([request])

        mismatch = [
            BatchRequest("req-1", [{"role": "user", "content": "hi"}], {"model": "gemini-a"}),
            BatchRequest("req-2", [{"role": "user", "content": "hi"}], {"model": "gemini-b"}),
        ]
        with pytest.raises(BatchValidationError) as excinfo:
            provider.submit(mismatch)
        assert "same model" in str(excinfo.value)

        duplicate = [
            BatchRequest("req-1", [{"role": "user", "content": "a"}]),
            BatchRequest("req-1", [{"role": "user", "content": "b"}]),
        ]
        with pytest.raises(BatchValidationError):
            provider.submit(duplicate)
        with pytest.raises(BatchValidationError):
            provider.submit([BatchRequest("req-1", [{"role": "user", "content": "hi"}])], display_name="")
        with pytest.raises(BatchValidationError):
            provider.submit(
                [BatchRequest("req-1", [{"role": "user", "content": "hi"}])], priority=True
            )
    assert calls == []


def test_gemini_get_status_cancel_and_delete_paths():
    seen: list[tuple[str, str]] = []
    responses: list[httpx.Response] = [
        httpx.Response(200, json=gemini_operation(state="BATCH_STATE_RUNNING", done=False)),
        httpx.Response(
            200,
            json=gemini_operation(
                state="JOB_STATE_CANCELLED",
                done=True,
                error={"code": 1, "message": "cancelled"},
            ),
        ),
        httpx.Response(200, json={"name": "batches/123456", "metadata": {"state": "JOB_STATE_CANCELLED"}}),
        httpx.Response(200, json={}),
        httpx.Response(200, json=gemini_operation(state="JOB_STATE_CANCELLED", done=True)),
        httpx.Response(200, json={}),
        httpx.Response(200, json={}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        assert request.headers["x-goog-api-key"] == SECRET
        return responses.pop(0)

    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
        )
        running = provider.get("batches/123456")
        # Bare id gets normalized to batches/{id}.
        running_bare = provider.get("123456")
        direct_cancel = provider.cancel("123456")
        fallback_cancel = provider.cancel("batches/123456")
        deleted = provider.delete("123456")
        deleted_full = provider.delete("batches/123456")
        with pytest.raises(BatchValidationError):
            provider.get("")
        with pytest.raises(BatchValidationError):
            provider.cancel("   ")
        with pytest.raises(BatchValidationError):
            provider.delete("")

    assert seen == [
        ("GET", "/v1beta/batches/123456"),
        ("GET", "/v1beta/batches/123456"),
        ("POST", "/v1beta/batches/123456:cancel"),
        ("POST", "/v1beta/batches/123456:cancel"),
        ("GET", "/v1beta/batches/123456"),
        ("DELETE", "/v1beta/batches/123456"),
        ("DELETE", "/v1beta/batches/123456"),
    ]
    assert running.status == "in_progress"
    assert running.raw_status == "BATCH_STATE_RUNNING"
    assert running_bare.status == "canceled"
    assert running_bare.raw_status == "JOB_STATE_CANCELLED"
    assert direct_cancel.status == "canceled"
    assert direct_cancel.raw_status == "JOB_STATE_CANCELLED"
    assert fallback_cancel.status == "canceled"
    assert deleted is None
    assert deleted_full is None


def test_gemini_operation_state_fallbacks():
    states = [
        (gemini_operation(state=None, done=False), "in_progress", None),
        (
            gemini_operation(state=None, done=True, error={"code": 1, "message": "cancel"}),
            "canceled",
            None,
        ),
        (
            gemini_operation(state=None, done=True, error={"code": 13, "message": "boom"}),
            "failed",
            None,
        ),
        (gemini_operation(state=None, done=True, response={"inlinedResponses": []}), "completed", None),
        (gemini_operation(state="BATCH_STATE_PENDING", done=False), "pending", "BATCH_STATE_PENDING"),
        (gemini_operation(state="BATCH_STATE_SUCCEEDED"), "completed", "BATCH_STATE_SUCCEEDED"),
        (gemini_operation(state="JOB_STATE_EXPIRED"), "expired", "JOB_STATE_EXPIRED"),
        (gemini_operation(state="JOB_STATE_FAILED"), "failed", "JOB_STATE_FAILED"),
    ]

    for operation, expected_status, expected_raw in states:
        def handler(request: httpx.Request, operation=operation) -> httpx.Response:
            return httpx.Response(200, json=operation)

        with make_client(handler) as client:
            provider = GeminiBatchProvider(
                model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
            )
            job = provider.get("batches/123456")
        assert job.status == expected_status
        assert job.raw_status == expected_raw


def test_gemini_wait_polls_with_fake_clock_and_reports_failures():
    clock = FakeClock()
    operations = [
        gemini_operation(state="JOB_STATE_PENDING", done=False),
        gemini_operation(state="JOB_STATE_RUNNING", done=False),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={"inlinedResponses": []},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=operations.pop(0))

    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            sleep=clock.sleep,
            monotonic=clock.monotonic,
        )
        job = provider.wait("batches/123456", timeout=30.0, poll_interval=5.0)
    assert job.status == "completed"
    assert clock.sleeps == [5.0, 5.0]
    assert clock.now == 10.0

    # Failure with redacted reason.
    failed_clock = FakeClock()
    failed_op = gemini_operation(
        state="JOB_STATE_FAILED",
        done=True,
        error={"code": 13, "message": f"backend failed with {SECRET}"},
    )

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=failed_op)

    with make_client(fail_handler) as client:
        provider2 = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            sleep=failed_clock.sleep,
            monotonic=failed_clock.monotonic,
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider2.wait("batches/123456", timeout=10.0, poll_interval=2.0)
    exc = excinfo.value
    assert exc.batch_status == "failed"
    assert exc.code == "batch_failed"
    assert "backend failed" in str(exc)
    assert SECRET not in str(exc)
    assert REDACTED in str(exc)
    assert failed_clock.sleeps == []

    # Timeout while always running.
    timeout_clock = FakeClock()

    def running_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=gemini_operation(state="JOB_STATE_RUNNING", done=False))

    with make_client(running_handler) as client:
        provider3 = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            sleep=timeout_clock.sleep,
            monotonic=timeout_clock.monotonic,
        )
        with pytest.raises(BatchTimeoutError):
            provider3.wait("batches/123456", timeout=10.0, poll_interval=5.0)
    assert timeout_clock.sleeps == [5.0, 5.0]


def test_gemini_results_parses_inlined_success_errors_and_usage():
    seen: list[tuple[str, str, str]] = []
    completed_op = gemini_operation(
        name="batches/999",
        state="JOB_STATE_SUCCEEDED",
        done=True,
        stats={
            "requestCount": "4",
            "successfulRequestCount": "2",
            "failedRequestCount": "2",
            "pendingRequestCount": "0",
        },
        response={
            "inlinedResponses": [
                {
                    "metadata": {"key": "req-1", "raw_marker": "RAW-GEMINI-RESULT"},
                    "response": {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {"text": "Hello "},
                                        {"text": "world"},
                                        {"text": "secret thought", "thought": True},
                                    ]
                                },
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 10,
                            "candidatesTokenCount": 5,
                            "totalTokenCount": 15,
                        },
                    },
                },
                {
                    "metadata": {"key": "req-2"},
                    "error": {"code": 3, "message": f"Invalid argument {SECRET}"},
                },
                {
                    "metadata": {"key": "req-3"},
                    "response": {"promptFeedback": {"blockReason": "SAFETY"}},
                },
                {
                    "metadata": {"key": "req-4"},
                    "response": {"candidates": [{"content": {"parts": [{"text": "no usage"}]}}]},
                },
            ]
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers["x-goog-api-key"]))
        return httpx.Response(200, json=completed_op)

    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
        )
        results = provider.results("batches/999")

    assert seen == [("GET", "/v1beta/batches/999", SECRET)]
    assert [r.custom_id for r in results] == ["req-1", "req-2", "req-3", "req-4"]

    first = results[0]
    assert first.content == "Hello world"
    assert first.error is None
    assert first.finish_reason == "STOP"
    assert first.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert first.raw["metadata"]["raw_marker"] == "RAW-GEMINI-RESULT"
    assert "RAW-GEMINI-RESULT" not in repr(first)

    second = results[1]
    assert second.content is None
    assert second.error is not None
    assert "Invalid argument" in second.error
    assert SECRET not in second.error
    assert REDACTED in second.error
    assert second.usage == {}

    third = results[2]
    assert third.content is None
    assert third.error is not None
    assert "SAFETY" in third.error

    fourth = results[3]
    assert fourth.content == "no usage"
    assert fourth.finish_reason is None
    assert fourth.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_gemini_results_supports_snake_case_output_and_requires_completed():
    seen: list[str] = []
    jobs = [
        gemini_operation(state="JOB_STATE_RUNNING", done=False),
        gemini_operation(
            state="JOB_STATE_FAILED",
            done=True,
            error={"code": 13, "message": f"boom {SECRET}"},
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={
                "inlined_responses": [
                    {
                        "metadata": {"key": "req-1"},
                        "response": {
                            "candidates": [
                                {"content": {"parts": [{"text": "snake"}]}, "finish_reason": "STOP"}
                            ],
                            "usage_metadata": {
                                "prompt_token_count": 1,
                                "candidates_token_count": 2,
                            },
                        },
                    }
                ]
            },
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={"responsesFile": "files/out-1"},
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={"inlinedResponses": []},
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={
                "inlinedResponses": [
                    {"metadata": {"key": "req-1"}, "response": {"candidates": []}}
                ]
            },
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={"inlinedResponses": [{"response": {"candidates": []}}]},
        ),
        gemini_operation(
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={"inlinedResponses": [{"metadata": {"key": "req-1"}}]},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json=jobs.pop(0))

    with make_client(handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
        )
        with pytest.raises(BatchError) as excinfo:
            provider.results("batches/1")
        assert not isinstance(excinfo.value, BatchAPIError)
        assert "in_progress" in str(excinfo.value)

        with pytest.raises(BatchAPIError) as excinfo2:
            provider.results("batches/1")
        assert excinfo2.value.batch_status == "failed"
        assert SECRET not in str(excinfo2.value)
        assert REDACTED in str(excinfo2.value)

        snake_results = provider.results("batches/1")
        assert [r.custom_id for r in snake_results] == ["req-1"]
        assert snake_results[0].content == "snake"
        assert snake_results[0].finish_reason == "STOP"
        assert snake_results[0].usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}

        with pytest.raises(BatchError) as excinfo3:
            provider.results("batches/1")
        assert "file-based" in str(excinfo3.value) or "inline" in str(excinfo3.value)
        assert provider.results("batches/1") == []

        for _ in range(3):
            with pytest.raises(BatchError):
                provider.results("batches/1")

    assert seen == ["/v1beta/batches/1"] * 8


def test_gemini_missing_api_key_and_env_read_at_request_time(monkeypatch):
    keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["x-goog-api-key"])
        return httpx.Response(200, json=gemini_operation(state="JOB_STATE_RUNNING"))

    env: dict[str, str] = {}
    with make_client(handler) as client:
        provider = GeminiBatchProvider(model="gemini-test", environ=env, client=client)
        for value in (None, "", "   "):
            if value is not None:
                env["GEMINI_API_KEY"] = value
            with pytest.raises(BatchConfigError) as excinfo:
                provider.get("batches/1")
            assert "GEMINI_API_KEY" in str(excinfo.value)
            assert SECRET not in str(excinfo.value)
        env["GEMINI_API_KEY"] = "gem-first"
        provider.get("batches/1")
        env["GEMINI_API_KEY"] = "gem-second"
        provider.get("batches/1")
    assert keys == ["gem-first", "gem-second"]

    with make_client(handler) as client:
        provider2 = GeminiBatchProvider(
            model="gemini-test", api_key_env="CUSTOM_GEMINI_KEY", environ=None, client=client
        )
        monkeypatch.delenv("CUSTOM_GEMINI_KEY", raising=False)
        with pytest.raises(BatchConfigError) as excinfo:
            provider2.get("batches/1")
        assert "CUSTOM_GEMINI_KEY" in str(excinfo.value)
        monkeypatch.setenv("CUSTOM_GEMINI_KEY", "gem-os")
        provider2.get("batches/1")
    assert keys[-1] == "gem-os"


def test_gemini_api_error_redaction_and_retries():
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": f"API key {SECRET} not valid",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )

    with make_client(error_handler) as client:
        provider = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            max_retries=0,
        )
        with pytest.raises(BatchAPIError) as excinfo:
            provider.get("batches/1")
    exc = excinfo.value
    assert exc.status_code == 400
    assert exc.code == "INVALID_ARGUMENT"
    for text in (str(exc), repr(exc), "".join(traceback.format_exception(exc))):
        assert SECRET not in text
        assert "400" in text
    assert REDACTED in str(exc)

    clock = FakeClock()
    responses = [
        httpx.Response(503, json={"error": {"code": 503, "message": "unavailable"}}),
        httpx.Response(429, headers={"Retry-After": "3"}, json={"error": {"message": "slow"}}),
        httpx.Response(200, json=gemini_operation(state="JOB_STATE_RUNNING")),
    ]

    def retry_handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with make_client(retry_handler) as client:
        provider2 = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            max_retries=2,
            backoff_base=0.5,
            sleep=clock.sleep,
        )
        job = provider2.get("batches/1")
    assert job.status == "in_progress"
    assert clock.sleeps == [0.5, 3.0]

    # Transport exhaustion is redacted.
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout with {SECRET}")

    with make_client(broken) as client:
        provider3 = GeminiBatchProvider(
            model="gemini-test",
            environ={"GEMINI_API_KEY": SECRET},
            client=client,
            max_retries=0,
        )
        with pytest.raises(BatchAPIError) as excinfo2:
            provider3.get("batches/1")
    assert excinfo2.value.status_code is None
    assert SECRET not in str(excinfo2.value)
    assert REDACTED in str(excinfo2.value)
    assert "ReadTimeout" in str(excinfo2.value)


def test_gemini_get_malformed_payloads_raise_batch_error():
    payloads = [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"metadata": {}}),
        httpx.Response(200, json={"name": 123}),
    ]
    for response in payloads:
        def handler(request: httpx.Request, response=response) -> httpx.Response:
            return response

        with make_client(handler) as client:
            provider = GeminiBatchProvider(
                model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
            )
            with pytest.raises(BatchError) as excinfo:
                provider.get("batches/1")
            assert not isinstance(excinfo.value, BatchAPIError)


# ---------------------------------------------------------------------------
# Per-provider client ownership (injected vs lazily owned)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        lambda client: OpenAIBatchProvider(
            model="m", environ={"OPENAI_API_KEY": SECRET}, client=client
        ),
        lambda client: AnthropicBatchProvider(
            model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}, client=client
        ),
        lambda client: GeminiBatchProvider(
            model="gemini-test", environ={"GEMINI_API_KEY": SECRET}, client=client
        ),
    ],
)
def test_injected_clients_are_never_closed_by_providers(factory):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    with make_client(handler) as client:
        provider = factory(client)
        with provider:
            assert provider.client is client
        provider.close()
        assert not client.is_closed
        assert provider.client is client


@pytest.mark.parametrize(
    "factory",
    [
        lambda: OpenAIBatchProvider(model="m", environ={"OPENAI_API_KEY": SECRET}),
        lambda: AnthropicBatchProvider(model="claude-x", environ={"ANTHROPIC_API_KEY": SECRET}),
        lambda: GeminiBatchProvider(model="gemini-test", environ={"GEMINI_API_KEY": SECRET}),
    ],
)
def test_lazily_owned_clients_are_closed_on_close(factory):
    provider = factory()
    assert provider.client is None
    created = provider._ensure_client()
    assert provider.client is created
    assert not created.is_closed
    provider.close()
    assert created.is_closed
    assert provider.client is None
    provider.close()
    assert provider.client is None


# ---------------------------------------------------------------------------
# Ledger integration, budgets, attach/resume and BatchExecutor
# ---------------------------------------------------------------------------


def make_ledger(tmp_path: Path, run_id: str = "run-1") -> Ledger:
    ledger = Ledger(tmp_path / "ledger.sqlite")
    ledger.create_run(run_id, "batch-tests")
    return ledger


def openai_success_row(
    custom_id: str,
    content: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    return {
        "id": f"batch_req_{custom_id}",
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "body": {
                "id": f"chatcmpl-{custom_id}",
                "object": "chat.completion",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        },
        "error": None,
    }


def test_openai_ledger_events_usage_cost_idempotency_and_attach(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        rows = [
            openai_success_row("req-1", "one", prompt_tokens=100, completion_tokens=50),
            openai_success_row("req-2", "two", prompt_tokens=200, completion_tokens=25),
        ]
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            if request.url.path == "/v1/files":
                return httpx.Response(200, json={"id": "file-in"})
            if request.method == "POST" and request.url.path == "/v1/batches":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(batch_id="batch_ledger", status="validating"),
                )
            if request.method == "GET" and request.url.path == "/v1/batches/batch_ledger":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(
                        batch_id="batch_ledger",
                        status="completed",
                        output_file_id="file-out",
                    ),
                )
            if request.url.path == "/v1/files/file-out/content":
                return httpx.Response(200, content=jsonl_bytes(rows))
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        requests = [
            BatchRequest("req-1", [{"role": "user", "content": "hi"}]),
            BatchRequest("req-2", [{"role": "user", "content": "yo"}]),
        ]
        with make_client(handler) as client:
            provider = OpenAIBatchProvider(
                model="gpt-test",
                environ={"OPENAI_API_KEY": SECRET},
                client=client,
                ledger=ledger,
                run_id="run-1",
                node_name="node-a",
                input_cost_per_million=3.0,
                output_cost_per_million=15.0,
            )
            job = provider.submit(requests)
            assert job.batch_id == "batch_ledger"
            assert provider.batch_id == "batch_ledger"
            first = provider.results("batch_ledger")
            second = provider.results("batch_ledger")

        assert [result.content for result in first] == ["one", "two"]
        assert [result.content for result in second] == ["one", "two"]
        events = ledger.list_events("run-1", limit=None)
        submitted = [event for event in events if event["event_type"] == "batch_submitted"]
        assert len(submitted) == 1
        assert submitted[0]["node_name"] == "node-a"
        data = submitted[0]["data"]
        assert data["batch_id"] == "batch_ledger"
        assert data["provider"] == "openai"
        assert data["model"] == "gpt-test"
        assert data["request_count"] == 2
        assert data["custom_ids"] == ["req-1", "req-2"]
        completed = [event for event in events if event["event_type"] == "batch_completed"]
        assert len(completed) == 1
        usage_events = [
            event for event in events if event["event_type"] == "batch_usage_recorded"
        ]
        assert len(usage_events) == 1
        usage = ledger.list_usage("run-1")
        assert len(usage) == 1
        row = usage[0]
        expected_cost = (300 * 3.0 + 75 * 15.0) / 1_000_000
        assert row["provider"] == "openai"
        assert row["model"] == "gpt-test"
        assert row["prompt_tokens"] == 300
        assert row["completion_tokens"] == 75
        assert row["cost_usd"] == pytest.approx(expected_cost)
        assert row["node_name"] == "node-a"
        assert row["cached"] is False
        assert row["metadata"]["batch_id"] == "batch_ledger"
        assert row["metadata"]["request_count"] == 2

        attach_seen: list[tuple[str, str]] = []

        def attach_handler(request: httpx.Request) -> httpx.Response:
            attach_seen.append((request.method, request.url.path))
            if request.method == "GET" and request.url.path == "/v1/batches/batch_ledger":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(
                        batch_id="batch_ledger",
                        status="completed",
                        output_file_id="file-out",
                    ),
                )
            if request.url.path == "/v1/files/file-out/content":
                return httpx.Response(200, content=jsonl_bytes(rows))
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        with make_client(attach_handler) as client2:
            provider2 = OpenAIBatchProvider(
                model="gpt-test",
                environ={"OPENAI_API_KEY": SECRET},
                client=client2,
                ledger=ledger,
                run_id="run-1",
                node_name="node-a",
                input_cost_per_million=3.0,
                output_cost_per_million=15.0,
            )
            resumed = provider2.attach("batch_ledger")
            assert resumed.batch_id == "batch_ledger"
            assert provider2.get().status == "completed"
            assert provider2.wait(timeout=1.0, poll_interval=0.1).status == "completed"
            resumed_results = provider2.results()
            assert [result.content for result in resumed_results] == ["one", "two"]

        assert ("POST", "/v1/batches") not in attach_seen
        assert ("POST", "/v1/files") not in attach_seen
        assert len(ledger.list_usage("run-1")) == 1
        assert (
            len(
                [
                    event
                    for event in ledger.list_events("run-1", limit=None)
                    if event["event_type"] == "batch_usage_recorded"
                ]
            )
            == 1
        )
    finally:
        ledger.close()


def test_failed_batch_records_status_event_without_usage(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        handler_calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            handler_calls.append(request.url.path)
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_fail",
                    status="failed",
                    errors={
                        "object": "list",
                        "data": [{"code": "invalid_file", "message": "bad input file"}],
                    },
                ),
            )

        budget = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=5))
        with make_client(handler) as client:
            provider = OpenAIBatchProvider(
                model="gpt-test",
                environ={"OPENAI_API_KEY": SECRET},
                client=client,
                ledger=ledger,
                run_id="run-1",
                input_cost_per_million=1.0,
                output_cost_per_million=1.0,
                budget=budget,
            )
            job = provider.attach("batch_fail")
            assert job.status == "failed"
            with pytest.raises(BatchAPIError):
                provider.results()
            with pytest.raises(BatchAPIError):
                provider.wait(timeout=1.0, poll_interval=0.1)

        assert handler_calls
        assert ledger.list_usage("run-1") == []
        events = ledger.list_events("run-1", limit=None)
        assert [event["event_type"] for event in events].count("batch_failed") == 1
        assert all(event["event_type"] != "batch_usage_recorded" for event in events)
        assert budget.requests == 0
        assert budget.spend_usd == 0.0
    finally:
        ledger.close()


def test_budget_preflight_denies_submit_and_records_aggregate_once():
    calls: list[tuple[str, str]] = []
    rows = [
        openai_success_row("req-1", "one", prompt_tokens=100, completion_tokens=10),
        openai_success_row("req-2", "two", prompt_tokens=200, completion_tokens=20),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.method == "POST" and request.url.path == "/v1/batches":
            return httpx.Response(
                200,
                json=openai_batch_payload(batch_id="batch_budget", status="validating"),
            )
        if request.method == "GET" and request.url.path == "/v1/batches/batch_budget":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_budget",
                    status="completed",
                    output_file_id="file-out",
                ),
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    too_many = [
        BatchRequest(f"req-{index}", [{"role": "user", "content": "hi"}])
        for index in range(3)
    ]
    denying = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=2))
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="gpt-x",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            budget=denying,
        )
        with pytest.raises(TeacherBudgetError):
            provider.submit(too_many)
    assert calls == []

    budget = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=5))
    with make_client(handler) as client:
        provider2 = OpenAIBatchProvider(
            model="gpt-x",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            budget=budget,
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
        )
        provider2.submit(
            [
                BatchRequest("req-1", [{"role": "user", "content": "hi"}]),
                BatchRequest("req-2", [{"role": "user", "content": "yo"}]),
            ]
        )
        first = provider2.results("batch_budget")
        second = provider2.results("batch_budget")
    assert [result.custom_id for result in first] == ["req-1", "req-2"]
    assert [result.custom_id for result in second] == ["req-1", "req-2"]
    snapshot = budget.snapshot()
    expected_cost = (300 * 2.0 + 30 * 10.0) / 1_000_000
    assert snapshot["requests"] == 2
    assert snapshot["input_tokens"] == 300
    assert snapshot["output_tokens"] == 30
    assert snapshot["total_tokens"] == 330
    assert snapshot["spend_usd"] == pytest.approx(expected_cost)


def test_budget_spend_cap_uses_submit_estimate_and_provider_pricing():
    calls: list[tuple[str, str]] = []
    rows = [openai_success_row("req-1", "ok", prompt_tokens=100, completion_tokens=50)]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.method == "POST" and request.url.path == "/v1/batches":
            return httpx.Response(
                200,
                json=openai_batch_payload(batch_id="batch_spend", status="validating"),
            )
        if request.method == "GET" and request.url.path == "/v1/batches/batch_spend":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_spend",
                    status="completed",
                    output_file_id="file-out",
                ),
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_spend_usd=0.01))
    request = BatchRequest("req-1", [{"role": "user", "content": "hi"}])
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="gpt-x",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            budget=guard,
            input_cost_per_million=3.0,
            output_cost_per_million=15.0,
        )
        with pytest.raises(TeacherBudgetError):
            provider.submit([request], estimated_cost_usd=2.0)
        assert calls == []
        provider.submit([request], estimated_cost_usd=0.005)
        results = provider.results("batch_spend")
    assert [result.custom_id for result in results] == ["req-1"]
    assert guard.spend_usd == pytest.approx((100 * 3.0 + 50 * 15.0) / 1_000_000)


class _RecordResponseOnlyBudget:
    def __init__(self) -> None:
        self.preflight_calls = 0
        self.records: list[dict[str, Any]] = []

    def require_preflight(self) -> None:
        self.preflight_calls += 1

    def record_response(self, usage: Any) -> None:
        self.records.append(dict(usage))


def test_batch_budget_supports_record_response_only_guard():
    rows = [openai_success_row("req-1", "ok", prompt_tokens=10, completion_tokens=5)]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.method == "POST" and request.url.path == "/v1/batches":
            return httpx.Response(
                200,
                json=openai_batch_payload(batch_id="batch_rr", status="validating"),
            )
        if request.method == "GET" and request.url.path == "/v1/batches/batch_rr":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_rr",
                    status="completed",
                    output_file_id="file-out",
                ),
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    budget = _RecordResponseOnlyBudget()
    request = BatchRequest("req-1", [{"role": "user", "content": "hi"}])
    with make_client(handler) as client:
        provider = OpenAIBatchProvider(
            model="gpt-x",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            budget=budget,
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )
        provider.submit([request])
        provider.results("batch_rr")
        provider.results("batch_rr")
    assert budget.preflight_calls == 1
    assert len(budget.records) == 1
    assert budget.records[0] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cost_usd": pytest.approx((10 * 2.0 + 5 * 4.0) / 1_000_000),
    }


def test_anthropic_attach_resume_without_resubmit_and_ledger_usage(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        rows = [
            {
                "custom_id": "req-1",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "id": "msg_1",
                        "content": [{"type": "text", "text": "hi"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 12, "output_tokens": 8},
                    },
                },
            }
        ]
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            if request.method == "GET" and request.url.path == "/v1/messages/batches/msgbatch_1":
                return httpx.Response(
                    200,
                    json=anthropic_batch_payload(
                        batch_id="msgbatch_1",
                        processing_status="ended",
                        counts={
                            "processing": 0,
                            "succeeded": 1,
                            "errored": 0,
                            "canceled": 0,
                            "expired": 0,
                        },
                    ),
                )
            if (
                request.method == "GET"
                and request.url.path == "/v1/messages/batches/msgbatch_1/results"
            ):
                return httpx.Response(200, content=jsonl_bytes(rows))
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        with make_client(handler) as client:
            provider = AnthropicBatchProvider(
                model="claude-x",
                environ={"ANTHROPIC_API_KEY": SECRET},
                client=client,
                ledger=ledger,
                run_id="run-1",
                node_name="node-anth",
                input_cost_per_million=2.0,
                output_cost_per_million=10.0,
            )
            job = provider.attach("msgbatch_1")
            assert job.batch_id == "msgbatch_1"
            assert provider.attached_batch_id == "msgbatch_1"
            assert provider.get().status == "completed"
            results = provider.results()
            assert [result.custom_id for result in results] == ["req-1"]
            assert results[0].usage == {
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "total_tokens": 20,
            }
            provider.results()

        assert all(method != "POST" for method, _ in seen)
        usage = ledger.list_usage("run-1")
        assert len(usage) == 1
        assert usage[0]["provider"] == "anthropic"
        assert usage[0]["model"] == "claude-x"
        assert usage[0]["prompt_tokens"] == 12
        assert usage[0]["completion_tokens"] == 8
        assert usage[0]["cost_usd"] == pytest.approx((12 * 2.0 + 8 * 10.0) / 1_000_000)
        events = ledger.list_events("run-1", limit=None)
        assert any(event["event_type"] == "batch_attached" for event in events)
        assert len([event for event in events if event["event_type"] == "batch_completed"]) == 1
    finally:
        ledger.close()


def test_gemini_attach_resume_without_resubmit_and_ledger_usage(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        completed_op = gemini_operation(
            name="batches/123",
            state="JOB_STATE_SUCCEEDED",
            done=True,
            response={
                "inlinedResponses": [
                    {
                        "metadata": {"key": "req-1"},
                        "response": {
                            "candidates": [
                                {
                                    "content": {"parts": [{"text": "hello"}]},
                                    "finishReason": "STOP",
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 7,
                                "candidatesTokenCount": 3,
                                "totalTokenCount": 10,
                            },
                        },
                    }
                ]
            },
        )
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            if request.method == "GET" and request.url.path == "/v1beta/batches/123":
                return httpx.Response(200, json=completed_op)
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        with make_client(handler) as client:
            provider = GeminiBatchProvider(
                model="gemini-test",
                environ={"GEMINI_API_KEY": SECRET},
                client=client,
                ledger=ledger,
                run_id="run-1",
                node_name="node-gem",
                input_cost_per_million=1.0,
                output_cost_per_million=2.0,
            )
            job = provider.attach("123")
            assert job.batch_id == "batches/123"
            assert provider.batch_id == "batches/123"
            assert provider.wait(timeout=1.0, poll_interval=0.1).status == "completed"
            results = provider.results()
            assert results[0].custom_id == "req-1"
            assert results[0].content == "hello"
            assert results[0].usage == {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
            }

        assert all(method != "POST" for method, _ in seen)
        usage = ledger.list_usage("run-1")
        assert len(usage) == 1
        assert usage[0]["provider"] == "gemini"
        assert usage[0]["model"] == "gemini-test"
        assert usage[0]["prompt_tokens"] == 7
        assert usage[0]["completion_tokens"] == 3
        assert usage[0]["cost_usd"] == pytest.approx((7 * 1.0 + 3 * 2.0) / 1_000_000)
    finally:
        ledger.close()


def test_batch_executor_submit_wait_results_resume_cancel_and_context(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        rows = [openai_success_row("req-1", "exec", prompt_tokens=4, completion_tokens=2)]
        state = {"status": "validating"}
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((request.method, request.url.path))
            if request.url.path == "/v1/files":
                return httpx.Response(200, json={"id": "file-in"})
            if request.method == "POST" and request.url.path == "/v1/batches":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(batch_id="batch_exec", status="validating"),
                )
            if request.method == "POST" and request.url.path == "/v1/batches/batch_exec/cancel":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(batch_id="batch_exec", status="cancelled"),
                )
            if request.method == "GET" and request.url.path == "/v1/batches/batch_exec":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(
                        batch_id="batch_exec",
                        status=state["status"],
                        output_file_id="file-out" if state["status"] == "completed" else None,
                    ),
                )
            if request.url.path == "/v1/files/file-out/content":
                return httpx.Response(200, content=jsonl_bytes(rows))
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        request = BatchRequest("req-1", [{"role": "user", "content": "hi"}])
        with make_client(handler) as client:
            provider = OpenAIBatchProvider(
                model="gpt-exec",
                environ={"OPENAI_API_KEY": SECRET},
                client=client,
                input_cost_per_million=1.0,
                output_cost_per_million=1.0,
            )
            executor = BatchExecutor(
                provider, ledger=ledger, run_id="run-1", node_name="exec-node"
            )
            assert executor.ledger is ledger
            assert provider.ledger is ledger
            assert provider.run_id == "run-1"
            assert provider.node_name == "exec-node"
            assert "BatchExecutor" in repr(executor)

            job = executor.submit(request)
            assert job.batch_id == "batch_exec"
            assert executor.batch_id == "batch_exec"

            state["status"] = "completed"
            waited = executor.wait(timeout=1.0, poll_interval=0.1)
            assert waited.status == "completed"
            results = executor.results()
            assert [result.custom_id for result in results] == ["req-1"]

            events = ledger.list_events("run-1", limit=None)
            assert any(
                event["event_type"] == "batch_submitted"
                and event["node_name"] == "exec-node"
                for event in events
            )
            usage = ledger.list_usage("run-1")
            assert len(usage) == 1
            assert usage[0]["node_name"] == "exec-node"

            provider2 = OpenAIBatchProvider(
                model="gpt-exec",
                environ={"OPENAI_API_KEY": SECRET},
                client=client,
            )
            executor2 = BatchExecutor(
                provider2, ledger=ledger, run_id="run-1", node_name="exec-node"
            )
            resumed = executor2.resume()
            assert resumed.batch_id == "batch_exec"
            assert executor2.batch_id == "batch_exec"
            assert executor2.get().status == "completed"
            assert executor2.results() == results
            assert len(ledger.list_usage("run-1")) == 1

            canceled = executor2.cancel()
            assert canceled.status == "canceled"

        assert seen.count(("POST", "/v1/batches")) == 1
        assert seen.count(("POST", "/v1/files")) == 1
    finally:
        ledger.close()


def test_ledger_without_run_id_and_pricing_without_sinks_are_noops(tmp_path: Path):
    ledger = make_ledger(tmp_path)
    try:
        rows = [openai_success_row("req-1", "ok", prompt_tokens=5, completion_tokens=2)]

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/v1/batches/batch_noop":
                return httpx.Response(
                    200,
                    json=openai_batch_payload(
                        batch_id="batch_noop",
                        status="completed",
                        output_file_id="file-out",
                    ),
                )
            if request.url.path == "/v1/files/file-out/content":
                return httpx.Response(200, content=jsonl_bytes(rows))
            raise AssertionError(f"unexpected request {request.method} {request.url}")

        with make_client(handler) as client:
            provider = OpenAIBatchProvider(
                model="gpt-x",
                environ={"OPENAI_API_KEY": SECRET},
                client=client,
                ledger=ledger,
                input_cost_per_million=2.0,
                output_cost_per_million=4.0,
            )
            results = provider.results("batch_noop")
            assert [result.custom_id for result in results] == ["req-1"]
            assert provider.compute_cost(1_000_000, 0) == 2.0
            assert provider.compute_cost(0, 1_000_000) == 4.0

        assert ledger.list_usage("run-1") == []
        assert ledger.list_events("run-1", limit=None) == []
    finally:
        ledger.close()

    def no_sink_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/batches/batch_noop":
            return httpx.Response(
                200,
                json=openai_batch_payload(
                    batch_id="batch_noop",
                    status="completed",
                    output_file_id="file-out",
                ),
            )
        if request.url.path == "/v1/files/file-out/content":
            return httpx.Response(200, content=jsonl_bytes(rows))
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    with make_client(no_sink_handler) as client:
        provider2 = OpenAIBatchProvider(
            model="gpt-x",
            environ={"OPENAI_API_KEY": SECRET},
            client=client,
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )
        assert [r.custom_id for r in provider2.results("batch_noop")] == ["req-1"]
