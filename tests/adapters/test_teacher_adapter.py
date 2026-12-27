"""Tests for the optional OpenAI-compatible async teacher adapter."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import subprocess
import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from struaxis.adapters.teacher import (  # noqa: E402
    OpenAICompatibleTeacher,
    TeacherConfig,
    TeacherConfigError,
    TeacherError,
    TeacherHTTPError,
    TeacherRequest,
    TeacherResponse,
    TeacherResponseError,
    request_hash,
)
from struaxis.core.errors import AdapterUnavailableError, StruaxisError  # noqa: E402
from struaxis.redaction import REDACTED  # noqa: E402

SECRET = "sk-test-secret-123"
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "TOP-SECRET-PROMPT: hello"}]
DEFAULT_USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
_UNSET = object()


@asynccontextmanager
async def make_client(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        await client.aclose()


def make_config(**overrides: Any) -> TeacherConfig:
    data: dict[str, Any] = {"model": "test-model"}
    data.update(overrides)
    return TeacherConfig(**data)


def make_teacher(
    *,
    config: TeacherConfig | None = None,
    ledger: Any = None,
    run_id: str | None = None,
    node_name: str | None = None,
    client: Any = None,
    environ: Any = _UNSET,
    sleeps: list[float] | None = None,
    jitter: Any = None,
):
    config = config if config is not None else make_config()
    sleep_calls = sleeps if sleeps is not None else []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    env = {"OPENAI_API_KEY": SECRET} if environ is _UNSET else environ
    teacher = OpenAICompatibleTeacher(
        config,
        ledger=ledger,
        run_id=run_id,
        node_name=node_name,
        client=client,
        sleep=fake_sleep,
        jitter=(lambda: 0.0) if jitter is None else jitter,
        environ=env,
    )
    return teacher, sleep_calls


def chat_response(
    content: str = "ok",
    *,
    model: str = "test-model-returned",
    usage: dict[str, int] | None = None,
    finish_reason: str | None = "stop",
    status_code: int = 200,
    headers: dict[str, str] | None = None,
):
    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage if usage is not None else dict(DEFAULT_USAGE),
    }
    return httpx.Response(status_code, json=payload, headers=headers)


class FakeLedger:
    """Ledger-like cache and usage sink."""

    def __init__(self, entries: dict[str, Any] | None = None):
        self.entries = copy.deepcopy(entries) if entries is not None else {}
        self.get_calls: list[str] = []
        self.puts: list[dict[str, Any]] = []
        self.usage: list[dict[str, Any]] = []

    def get_llm_response(self, request_hash_value: str) -> Any:
        self.get_calls.append(request_hash_value)
        entry = self.entries.get(request_hash_value)
        return copy.deepcopy(entry) if entry is not None else None

    def put_llm_response(
        self,
        request_hash_value: str,
        *,
        provider: str,
        model: str,
        response: dict[str, Any],
        usage: dict[str, int],
        cost_usd: float,
    ) -> None:
        record = {
            "request_hash": request_hash_value,
            "provider": provider,
            "model": model,
            "response": copy.deepcopy(response),
            "usage": copy.deepcopy(usage),
            "cost_usd": cost_usd,
        }
        self.puts.append(record)
        self.entries[request_hash_value] = copy.deepcopy(record)

    def record_usage(
        self,
        run_id: str,
        *,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        node_name: str | None = None,
        cached: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.usage.append(
            {
                "run_id": run_id,
                "provider": provider,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
                "node_name": node_name,
                "cached": cached,
                "metadata": copy.deepcopy(metadata),
            }
        )


class CacheOnlyLedger:
    """Duck-typed cache with no record_usage method."""

    def __init__(self) -> None:
        self.entries: dict[str, Any] = {}

    def get_llm_response(self, request_hash_value: str) -> Any:
        return self.entries.get(request_hash_value)

    def put_llm_response(self, request_hash_value: str, **kwargs: Any) -> None:
        self.entries[request_hash_value] = copy.deepcopy(kwargs)


# ---------------------------------------------------------------------------
# API surface and configuration
# ---------------------------------------------------------------------------


def test_public_exports_and_exception_hierarchy():
    import struaxis.adapters.teacher as teacher_pkg

    expected = {
        "OpenAICompatibleTeacher",
        "TeacherConfig",
        "TeacherConfigError",
        "TeacherError",
        "TeacherHTTPError",
        "TeacherRequest",
        "TeacherResponse",
        "TeacherResponseError",
        "request_hash",
    }
    assert expected <= set(teacher_pkg.__all__)
    for name in expected:
        assert hasattr(teacher_pkg, name)
    assert issubclass(TeacherError, StruaxisError)
    assert issubclass(TeacherConfigError, TeacherError)
    assert issubclass(TeacherHTTPError, TeacherError)
    assert issubclass(TeacherResponseError, TeacherError)
    assert isinstance(TeacherConfigError("bad config"), ValueError)
    err = TeacherHTTPError("boom", status_code=503)
    assert err.status_code == 503
    assert "boom" in str(err)
    assert "503" in repr(err)
    assert TeacherHTTPError("boom").status_code is None


def test_teacher_package_import_is_lazy_without_httpx():
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "src"
    code = "\n".join(
        [
            "import sys",
            "sys.modules['httpx'] = None",
            "import struaxis.adapters.teacher as teacher",
            "assert teacher.TeacherConfig(model='m').model == 'm'",
            "h = teacher.request_hash([{'role': 'user', 'content': 'hi'}], {}, model='m', base_url='https://x/v1')",
            "assert len(h) == 64",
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


def test_teacher_config_defaults_and_safe_default_params_copy():
    source = {"temperature": 0.1, "nested": {"stop": ["a"]}}
    config = TeacherConfig(model="gpt-x", default_params=source)
    assert config.model == "gpt-x"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.api_key_env == "OPENAI_API_KEY"
    assert config.concurrency == 8
    assert config.timeout == 60.0
    assert config.max_retries == 3
    assert config.backoff_base == 0.5
    assert config.backoff_max == 8.0
    assert config.provider == "openai-compatible"
    assert config.input_cost_per_million is None
    assert config.output_cost_per_million is None
    assert config.default_params == source

    source["temperature"] = 0.9
    source["nested"]["stop"].append("b")
    assert config.default_params["temperature"] == 0.1
    assert config.default_params["nested"] == {"stop": ["a"]}

    other = TeacherConfig(model="gpt-y")
    assert other.default_params == {}
    assert config.default_params is not other.default_params


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": ""},
        {"model": "   "},
        {"model": 123},
        {"base_url": ""},
        {"base_url": "   "},
        {"api_key_env": ""},
        {"concurrency": 0},
        {"concurrency": -1},
        {"concurrency": True},
        {"concurrency": 1.5},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("inf")},
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": False},
        {"backoff_base": -0.1},
        {"backoff_base": float("nan")},
        {"backoff_max": -1.0},
        {"backoff_max": float("inf")},
        {"default_params": None},
        {"default_params": ["temperature"]},
        {"provider": ""},
        {"input_cost_per_million": -1.0},
        {"input_cost_per_million": float("nan")},
        {"output_cost_per_million": -0.5},
    ],
)
def test_teacher_config_rejects_invalid_values(overrides: dict[str, Any]):
    data: dict[str, Any] = {"model": "m"}
    data.update(overrides)
    with pytest.raises(TeacherConfigError):
        TeacherConfig(**data)


def test_teacher_config_repr_never_contains_env_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-secret-xyz")
    config = make_config(api_key_env="OPENAI_API_KEY")
    text = repr(config)
    assert "sk-env-secret-xyz" not in text
    assert "OPENAI_API_KEY" in text


def test_request_hash_is_canonical_and_sensitive_to_inputs():
    base = "https://teacher.test/v1"
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    reordered = [{"content": "hello", "role": "user"}, {"content": "hi", "role": "assistant"}]
    params = {"temperature": 0.5, "max_tokens": 10}
    params_reordered = {"max_tokens": 10, "temperature": 0.5}

    digest = request_hash(messages, params, model="m", base_url=base)
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert digest == request_hash(reordered, params_reordered, model="m", base_url=base)
    assert digest == request_hash(tuple(messages), MappingProxyType(params), model="m", base_url=base)

    payload = {"base_url": base, "model": "m", "messages": messages, "params": params}
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == expected

    assert digest != request_hash(messages, params, model="m2", base_url=base)
    assert digest != request_hash(messages, params, model="m", base_url="https://other.test/v1")
    assert digest != request_hash(messages, params, model="m", base_url=base + "/")
    assert digest != request_hash(messages, {**params, "temperature": 0.6}, model="m", base_url=base)
    assert digest != request_hash(
        [*messages, {"role": "user", "content": "more"}], params, model="m", base_url=base
    )


def test_teacher_request_copies_inputs_and_defaults():
    messages = [{"role": "user", "content": "hi"}]
    params = {"temperature": 0.1}
    req = TeacherRequest(messages=messages, params=params, request_id="r1")
    messages[0]["content"] = "mutated"
    params["temperature"] = 0.9
    assert req.messages == [{"role": "user", "content": "hi"}]
    assert req.params == {"temperature": 0.1}
    assert req.request_id == "r1"

    default_req = TeacherRequest(messages=[{"role": "user", "content": "x"}])
    assert default_req.params == {}
    assert default_req.request_id is None


# ---------------------------------------------------------------------------
# Successful completions
# ---------------------------------------------------------------------------


def test_complete_success_payload_headers_response_and_cost():
    async def scenario():
        seen: list[Any] = []

        def handler(request):
            seen.append(request)
            return chat_response(
                "hello",
                model="returned-model",
                usage=dict(DEFAULT_USAGE),
                finish_reason="stop",
            )

        config = make_config(
            base_url="https://teacher.test/v1/",
            default_params={"temperature": 0.2, "max_tokens": 100},
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
            provider="custom-provider",
        )
        # Dict key order in the request must not matter.
        request_messages = [{"content": "TOP-SECRET-PROMPT: hello", "role": "user"}]
        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            resp = await teacher.complete(
                request_messages, params={"temperature": 0.7}, request_id="req-1"
            )

        assert len(seen) == 1
        req = seen[0]
        assert req.method == "POST"
        assert str(req.url) == "https://teacher.test/v1/chat/completions"
        assert req.headers["authorization"] == f"Bearer {SECRET}"
        assert req.headers["content-type"] == "application/json"

        body = json.loads(req.content)
        expected_messages = [{"role": "user", "content": "TOP-SECRET-PROMPT: hello"}]
        expected_params = {"temperature": 0.7, "max_tokens": 100}
        assert body == {"model": "test-model", **expected_params, "messages": expected_messages}

        expected_hash = request_hash(
            expected_messages, expected_params, model="test-model", base_url=config.base_url
        )
        assert resp.request_id == "req-1"
        assert resp.content == "hello"
        assert resp.model == "returned-model"
        assert resp.usage == DEFAULT_USAGE
        assert resp.cost_usd == pytest.approx(0.004)
        assert resp.request_hash == expected_hash
        assert resp.cached is False
        assert resp.finish_reason == "stop"
        assert sleeps == []
        assert config.default_params == {"temperature": 0.2, "max_tokens": 100}
        assert request_messages == [{"content": "TOP-SECRET-PROMPT: hello", "role": "user"}]

    asyncio.run(scenario())


def test_complete_accepts_tuple_messages_and_teacher_request():
    async def scenario():
        bodies: list[dict[str, Any]] = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return chat_response("ok")

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client)
            resp_tuple = await teacher.complete(tuple(MESSAGES), request_id="tuple-id")
            assert resp_tuple.request_id == "tuple-id"

            req = TeacherRequest(
                messages=[{"role": "user", "content": "from request"}],
                params={"temperature": 0.3},
                request_id="req-id",
            )
            resp_req = await teacher.complete(req)
            assert resp_req.request_id == "req-id"
            assert bodies[1]["temperature"] == 0.3
            assert bodies[1]["messages"] == [{"role": "user", "content": "from request"}]
            assert bodies[0]["messages"] == MESSAGES

        assert resp_req.request_hash == request_hash(
            [{"role": "user", "content": "from request"}],
            {"temperature": 0.3},
            model="test-model",
            base_url=make_config().base_url,
        )

    asyncio.run(scenario())


def test_complete_teacher_request_with_override_arguments_is_rejected():
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response()

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client)
            req = TeacherRequest(messages=MESSAGES, params={"temperature": 0.1}, request_id="r")
            for kwargs in ({"params": {"temperature": 0.2}}, {"request_id": "other"}):
                with pytest.raises(TeacherError) as excinfo:
                    await teacher.complete(req, **kwargs)
                assert isinstance(excinfo.value, ValueError)
            with pytest.raises(TeacherError) as excinfo:
                await teacher.complete(MESSAGES, params=["not", "a", "mapping"])
            assert isinstance(excinfo.value, ValueError)
        assert calls == []

    asyncio.run(scenario())


def test_complete_defaults_for_missing_response_metadata_and_cost():
    async def scenario():
        responses = [
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}],
                },
            ),
            httpx.Response(
                200,
                json={
                    "model": 123,
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": -2,
                        "total_tokens": "7",
                        "extra": 1,
                    },
                    "choices": [{"message": {"content": ""}, "finish_reason": 99}],
                },
            ),
        ]

        def handler(request):
            return responses.pop(0)

        # Only one price configured -> cost stays 0.0.
        config = make_config(input_cost_per_million=2.0)
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config)
            first = await teacher.complete(MESSAGES)
            second = await teacher.complete(MESSAGES, params={"n": 1})

        assert first.model == "test-model"
        assert first.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        assert first.finish_reason == "stop"
        assert first.cost_usd == 0.0

        assert second.content == ""
        assert second.model == "test-model"
        assert second.usage == {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 0}
        assert second.finish_reason is None
        assert second.cost_usd == 0.0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "messages",
    [
        [],
        "hello",
        {"role": "user", "content": "hi"},
        None,
        [1],
        [{"content": "hi"}],
        [{"role": "", "content": "hi"}],
        [{"role": "   ", "content": "hi"}],
        [{"role": 1, "content": "hi"}],
        [{"role": "user"}],
        [{"role": "user", "content": "hi"}, "bad"],
    ],
)
def test_invalid_messages_raise_and_make_no_request(messages: Any):
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response()

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client)
            with pytest.raises(TeacherError) as excinfo:
                await teacher.complete(messages)
            assert isinstance(excinfo.value, ValueError)
        assert calls == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# API key handling and environments
# ---------------------------------------------------------------------------


def test_api_key_is_read_from_environ_at_request_time():
    async def scenario():
        auth_headers: list[str] = []

        def handler(request):
            auth_headers.append(request.headers["authorization"])
            return chat_response()

        env: dict[str, str] = {}
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, environ=env)
            with pytest.raises(TeacherConfigError) as excinfo:
                await teacher.complete(MESSAGES)
            message = str(excinfo.value)
            assert "OPENAI_API_KEY" in message
            assert SECRET not in message

            env["OPENAI_API_KEY"] = ""
            with pytest.raises(TeacherConfigError):
                await teacher.complete(MESSAGES)
            env["OPENAI_API_KEY"] = "   "
            with pytest.raises(TeacherConfigError):
                await teacher.complete(MESSAGES)

            env["OPENAI_API_KEY"] = "sk-first"
            await teacher.complete(MESSAGES)
            env["OPENAI_API_KEY"] = "sk-second"
            await teacher.complete(MESSAGES)

        assert auth_headers == ["Bearer sk-first", "Bearer sk-second"]

    asyncio.run(scenario())


def test_api_key_defaults_to_os_environ(monkeypatch):
    async def scenario():
        seen: list[str] = []

        def handler(request):
            seen.append(request.headers["authorization"])
            return chat_response()

        async with make_client(handler) as client:
            config = make_config(api_key_env="CUSTOM_TEACHER_KEY")
            teacher, _ = make_teacher(client=client, config=config, environ=None)
            monkeypatch.delenv("CUSTOM_TEACHER_KEY", raising=False)
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
            with pytest.raises(TeacherConfigError) as excinfo:
                await teacher.complete(MESSAGES)
            assert "CUSTOM_TEACHER_KEY" in str(excinfo.value)

            monkeypatch.setenv("CUSTOM_TEACHER_KEY", "sk-from-os")
            resp = await teacher.complete(MESSAGES)
            assert resp.content == "ok"

        assert seen == ["Bearer sk-from-os"]

    asyncio.run(scenario())


def test_constructor_does_not_accept_api_key_value():
    with pytest.raises(TypeError):
        OpenAICompatibleTeacher(make_config(), api_key=SECRET)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Response cache and usage ledger
# ---------------------------------------------------------------------------


def test_cache_miss_stores_response_and_records_usage_with_cost():
    async def scenario():
        ledger = FakeLedger()
        config = make_config(
            provider="custom-provider",
            default_params={"max_tokens": 100},
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )
        usage = dict(DEFAULT_USAGE)

        def handler(request):
            return chat_response(
                "cached later", model="returned-model", usage=usage, finish_reason="length"
            )

        async with make_client(handler) as client:
            teacher, _ = make_teacher(
                client=client,
                config=config,
                ledger=ledger,
                run_id="run-1",
                node_name="author",
            )
            resp = await teacher.complete(MESSAGES, params={"temperature": 0.7}, request_id="req-1")

        expected_hash = request_hash(
            MESSAGES,
            {"max_tokens": 100, "temperature": 0.7},
            model="test-model",
            base_url=config.base_url,
        )
        assert resp.request_hash == expected_hash
        assert ledger.get_calls == [expected_hash]
        assert len(ledger.puts) == 1
        put = ledger.puts[0]
        assert put["request_hash"] == expected_hash
        assert put["provider"] == "custom-provider"
        assert put["model"] == "returned-model"
        assert put["response"] == {
            "content": "cached later",
            "finish_reason": "length",
            "usage": usage,
        }
        assert put["usage"] == usage
        assert put["cost_usd"] == pytest.approx(0.004)

        assert len(ledger.usage) == 1
        recorded = ledger.usage[0]
        assert recorded["run_id"] == "run-1"
        assert recorded["provider"] == "custom-provider"
        assert recorded["model"] == "returned-model"
        assert recorded["prompt_tokens"] == 1000
        assert recorded["completion_tokens"] == 500
        assert recorded["cost_usd"] == pytest.approx(0.004)
        assert recorded["node_name"] == "author"
        assert recorded["cached"] is False
        assert recorded["metadata"] == {"request_hash": expected_hash}

    asyncio.run(scenario())


def test_cache_hit_skips_http_and_records_zero_usage():
    config = make_config(
        provider="custom-provider",
        default_params={"max_tokens": 100},
        input_cost_per_million=2.0,
        output_cost_per_million=4.0,
    )
    merged = {"max_tokens": 100, "temperature": 0.7}
    expected_hash = request_hash(MESSAGES, merged, model=config.model, base_url=config.base_url)
    cached_usage = {"prompt_tokens": 25, "completion_tokens": 7, "total_tokens": 32}
    entry = {
        "provider": "custom-provider",
        "model": "cached-model",
        "response": {
            "content": "from cache",
            "finish_reason": "stop",
            "usage": cached_usage,
        },
        "usage": cached_usage,
        "cost_usd": 0.99,
    }
    ledger = FakeLedger({expected_hash: entry})

    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            raise AssertionError("HTTP must not be called on a cache hit")

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(
                client=client,
                config=config,
                ledger=ledger,
                run_id="run-2",
                node_name="reviewer",
                environ={},  # no API key: cache hits must not need credentials
            )
            resp = await teacher.complete(MESSAGES, params={"temperature": 0.7}, request_id="req-cached")
            assert resp.request_id == "req-cached"
            assert resp.content == "from cache"
            assert resp.model == "cached-model"
            assert resp.usage == cached_usage
            assert resp.cost_usd == 0.0
            assert resp.request_hash == expected_hash
            assert resp.cached is True
            assert resp.finish_reason == "stop"
            assert sleeps == []
            assert teacher.client is client

        assert calls == []
        assert ledger.puts == []
        assert ledger.entries[expected_hash]["cost_usd"] == 0.99

        assert len(ledger.usage) == 1
        recorded = ledger.usage[0]
        assert recorded["run_id"] == "run-2"
        assert recorded["provider"] == "custom-provider"
        assert recorded["model"] == "cached-model"
        assert recorded["prompt_tokens"] == 0
        assert recorded["completion_tokens"] == 0
        assert recorded["cost_usd"] == 0.0
        assert recorded["node_name"] == "reviewer"
        assert recorded["cached"] is True
        assert recorded["metadata"] == {"request_hash": expected_hash}

        # A cache-only teacher with no client and no run_id still returns the cached response.
        teacher2 = OpenAICompatibleTeacher(config, ledger=ledger, environ={})
        resp2 = await teacher2.complete(MESSAGES, params={"temperature": 0.7}, request_id="req-2")
        assert resp2.cached is True
        assert resp2.request_id == "req-2"
        assert teacher2.client is None
        assert len(ledger.usage) == 1
        assert ledger.puts == []

    asyncio.run(scenario())


def test_cache_miss_without_run_id_stores_but_does_not_record_usage():
    async def scenario():
        ledger = CacheOnlyLedger()

        def handler(request):
            return chat_response("fresh")

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, ledger=ledger)
            resp = await teacher.complete(MESSAGES)
            assert resp.cached is False
            assert resp.content == "fresh"
            # Second call must hit the cache-only ledger without any HTTP or record_usage method.
            calls_before = len(ledger.entries)
            resp2 = await teacher.complete(MESSAGES)
            assert resp2.cached is True
            assert resp2.content == "fresh"
            assert len(ledger.entries) == calls_before == 1

    asyncio.run(scenario())


def test_cache_key_includes_params_but_not_request_id():
    async def scenario():
        config = make_config(default_params={"max_tokens": 100})
        default_hash = request_hash(
            MESSAGES,
            {"max_tokens": 100, "temperature": 0.2},
            model=config.model,
            base_url=config.base_url,
        )
        usage = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
        ledger = FakeLedger(
            {
                default_hash: {
                    "provider": config.provider,
                    "model": "cached-model",
                    "response": {"content": "cached", "finish_reason": "stop", "usage": usage},
                    "usage": usage,
                    "cost_usd": 0.01,
                }
            }
        )
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response("fresh response")

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config, ledger=ledger)
            # Different temperature -> different hash -> miss.
            miss = await teacher.complete(MESSAGES, params={"temperature": 0.7}, request_id="id-a")
            assert miss.cached is False
            assert miss.content == "fresh response"
            assert len(calls) == 1
            # Different request_id, same params -> cache hit.
            hit = await teacher.complete(MESSAGES, params={"temperature": 0.7}, request_id="id-b")
            assert hit.cached is True
            assert hit.request_id == "id-b"
            assert hit.content == "fresh response"
            # Original params still hit the pre-populated entry.
            hit2 = await teacher.complete(MESSAGES, params={"temperature": 0.2}, request_id="id-c")
            assert hit2.cached is True
            assert hit2.content == "cached"
            assert hit2.request_id == "id-c"
            assert len(calls) == 1
            assert len(ledger.puts) == 1
            assert ledger.usage == []

    asyncio.run(scenario())


def test_cache_hit_reads_json_encoded_response_and_falls_back_model_and_usage():
    async def scenario():
        config = make_config()
        usage = {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
        expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
        entry = {
            "provider": config.provider,
            "response": json.dumps(
                {"content": "encoded content", "finish_reason": "stop", "usage": usage}
            ),
            "usage": usage,
            "cost_usd": 0.2,
        }
        ledger = FakeLedger({expected_hash: entry})

        def handler(request):
            raise AssertionError("HTTP must not be called")

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config, ledger=ledger)
            resp = await teacher.complete(MESSAGES)
        assert resp.cached is True
        assert resp.content == "encoded content"
        assert resp.model == config.model
        assert resp.usage == usage
        assert resp.cost_usd == 0.0

    asyncio.run(scenario())


def test_malformed_cache_entry_raises_response_error_without_http():
    async def scenario():
        config = make_config()
        expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
        ledger = FakeLedger({expected_hash: {"model": "m", "response": {"content": None}, "usage": {}}})
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response()

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config, ledger=ledger, run_id="r")
            with pytest.raises(TeacherResponseError):
                await teacher.complete(MESSAGES)
        assert calls == []
        assert ledger.puts == []
        assert ledger.usage == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# HTTP errors, retries, jitter and Retry-After
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_non_retryable_http_status_raises_redacted_error(status: int, caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.teacher")

    async def scenario():
        config = make_config(max_retries=3)
        expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(
                status,
                json={
                    "error": f"bad request with key {SECRET}",
                    "header": f"Authorization: Bearer {SECRET}",
                },
            )

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)

            exc = excinfo.value
            assert exc.status_code == status
            message = str(exc)
            assert "HTTP" in message
            assert str(status) in message
            assert SECRET not in message
            assert SECRET not in repr(exc)
            assert REDACTED in message
            assert "bad request" in message
            assert calls and len(calls) == 1
            assert sleeps == []

        log_text = "\n".join(
            record.getMessage() for record in caplog.records if record.name == "struaxis.teacher"
        )
        assert SECRET not in log_text
        assert "bad request" not in log_text
        assert "Authorization" not in log_text
        assert f"status={status}" in log_text
        assert expected_hash in log_text

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [408, 425, 429, 500, 503])
def test_retryable_http_statuses_retry_with_exponential_backoff_then_raise(status: int, caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.teacher")

    async def scenario():
        config = make_config(max_retries=2, backoff_base=0.5, backoff_max=8.0)
        expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
        calls: list[Any] = []
        jitter_calls: list[int] = []

        def jitter() -> float:
            jitter_calls.append(1)
            return 0.0

        def handler(request):
            calls.append(request)
            return httpx.Response(status, json={"error": f"retryable {SECRET}"})

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config, jitter=jitter)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)

            exc = excinfo.value
            assert exc.status_code == status
            assert SECRET not in str(exc)
            assert SECRET not in repr(exc)
            assert REDACTED in str(exc)
            assert len(calls) == 3
            assert sleeps == [0.5, 1.0]
            assert len(jitter_calls) == 2

        log_text = "\n".join(
            record.getMessage() for record in caplog.records if record.name == "struaxis.teacher"
        )
        assert SECRET not in log_text
        assert "TOP-SECRET-PROMPT" not in log_text
        assert "Bearer" not in log_text
        assert f"status={status}" in log_text
        assert "delay=0.500" in log_text
        assert "delay=1.000" in log_text
        assert "attempt=1/3" in log_text
        assert "attempt=2/3" in log_text
        assert "attempt=3/3" in log_text
        assert expected_hash in log_text

    asyncio.run(scenario())


def test_numeric_retry_after_is_used_verbatim_without_jitter():
    async def scenario():
        config = make_config(max_retries=2, backoff_base=0.5, backoff_max=8.0)
        responses = [
            httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "slow down"}),
            chat_response("recovered"),
        ]
        calls: list[Any] = []
        jitter_calls: list[int] = []

        def jitter() -> float:
            jitter_calls.append(1)
            return 0.75

        def handler(request):
            calls.append(request)
            return responses.pop(0)

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config, jitter=jitter)
            resp = await teacher.complete(MESSAGES)

        assert resp.content == "recovered"
        assert len(calls) == 2
        assert sleeps == [2.0]
        assert jitter_calls == []

    asyncio.run(scenario())


def test_retry_after_is_not_capped_by_backoff_max_and_invalid_values_fall_back():
    async def scenario():
        # Numeric Retry-After is honored as given, even when it exceeds backoff_max.
        config = make_config(max_retries=1, backoff_base=0.5, backoff_max=8.0)

        def large_header_handler(request):
            return httpx.Response(429, headers={"Retry-After": "100"}, json={"error": "wait"})

        async with make_client(large_header_handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config, jitter=lambda: 0.75)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)
            assert excinfo.value.status_code == 429
        assert sleeps == [100.0]

        # A small backoff configuration must not reduce a numeric Retry-After.
        small_backoff = make_config(max_retries=1, backoff_base=0.01, backoff_max=0.02)
        responses = [
            httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "wait"}),
            chat_response("after header"),
        ]

        def header_handler(request):
            return responses.pop(0)

        async with make_client(header_handler) as client:
            teacher, sleeps = make_teacher(client=client, config=small_backoff)
            resp = await teacher.complete(MESSAGES)
            assert resp.content == "after header"
        assert sleeps == [2.0]

        # HTTP-date style or otherwise non-numeric Retry-After falls back to exponential backoff.
        responses = [
            httpx.Response(
                429,
                headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"},
                json={"error": "wait"},
            ),
            chat_response("after fallback"),
        ]

        def fallback_handler(request):
            return responses.pop(0)

        async with make_client(fallback_handler) as client:
            teacher2, sleeps2 = make_teacher(
                client=client, config=config, jitter=lambda: 0.0
            )
            resp = await teacher2.complete(MESSAGES)
            assert resp.content == "after fallback"
        assert sleeps2 == [0.5]

    asyncio.run(scenario())


def test_backoff_jitter_scales_base_and_respects_backoff_max():
    async def scenario():
        config = make_config(max_retries=2, backoff_base=1.0, backoff_max=2.0)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(503, json={"error": "unavailable"})

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config, jitter=lambda: 0.5)
            with pytest.raises(TeacherHTTPError):
                await teacher.complete(MESSAGES)

        # attempt 0: base 1.0 * (1 + 0.5) = 1.5; attempt 1: min(2.0, 2.0*1.5) = 2.0
        assert len(calls) == 3
        assert sleeps == [pytest.approx(1.5), pytest.approx(2.0)]

    asyncio.run(scenario())


def test_mixed_retry_sequence_recovers_success():
    async def scenario():
        config = make_config(max_retries=3, backoff_base=1.0, backoff_max=2.0)
        responses = [
            httpx.Response(503, json={"error": "unavailable"}),
            httpx.Response(429, headers={"Retry-After": "0.25"}, json={"error": "slow"}),
            chat_response("finally ok"),
        ]
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return responses.pop(0)

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config, jitter=lambda: 0.5)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "finally ok"
        assert resp.cached is False
        assert len(calls) == 3
        assert sleeps == [pytest.approx(1.5), pytest.approx(0.25)]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: httpx.ConnectError("connection reset"),
        lambda: httpx.ReadTimeout("read timed out"),
        lambda: httpx.WriteTimeout("write timed out"),
        lambda: httpx.ConnectTimeout("connect timed out"),
        lambda: httpx.PoolTimeout("pool timed out"),
    ],
)
def test_transport_and_timeout_errors_retry_then_succeed(error_factory):
    async def scenario():
        config = make_config(max_retries=2, backoff_base=0.5, backoff_max=8.0)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                raise error_factory()
            return chat_response("recovered")

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "recovered"
        assert len(calls) == 2
        assert sleeps == [0.5]

    asyncio.run(scenario())


def test_transport_error_exhaustion_raises_http_error_with_status_none(caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.teacher")

    async def scenario():
        config = make_config(max_retries=2, backoff_base=1.0, backoff_max=8.0)
        calls: list[Any] = []
        original = httpx.ReadTimeout("request timed out")

        def handler(request):
            calls.append(request)
            raise original

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)

            exc = excinfo.value
            assert exc.status_code is None
            assert isinstance(exc.__cause__, httpx.ReadTimeout)
            assert "ReadTimeout" in str(exc)
            assert "attempt" in str(exc)
            assert "None" in repr(exc)
            assert len(calls) == 3
            assert sleeps == [1.0, 2.0]

        log_text = "\n".join(
            record.getMessage() for record in caplog.records if record.name == "struaxis.teacher"
        )
        assert "status=None" in log_text
        assert "attempt=1/3" in log_text
        assert "delay=1.000" in log_text
        assert "delay=2.000" in log_text
        assert "attempt=3/3" in log_text
        assert SECRET not in log_text
        assert "TOP-SECRET-PROMPT" not in log_text

    asyncio.run(scenario())


def test_transport_error_message_is_redacted():
    async def scenario():
        config = make_config(max_retries=0)

        def handler(request):
            raise httpx.ConnectError(f"cannot connect with key {SECRET}")

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)

        exc = excinfo.value
        assert exc.status_code is None
        assert SECRET not in str(exc)
        assert SECRET not in repr(exc)
        assert REDACTED in str(exc)
        assert sleeps == []

    asyncio.run(scenario())


def test_unexpected_client_exceptions_are_not_retried():
    async def scenario():
        config = make_config(max_retries=3)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            raise RuntimeError("bug in client")

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, config=config)
            with pytest.raises(RuntimeError, match="bug in client"):
                await teacher.complete(MESSAGES)
        assert len(calls) == 1
        assert sleeps == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Malformed successful responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": "nope"},
        {"choices": ["not-a-dict"]},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": 123}}]},
        {"choices": [{"message": {"content": ["parts"]}}]},
    ],
)
def test_malformed_200_response_raises_response_error_and_writes_no_cache(payload: dict[str, Any]):
    async def scenario():
        ledger = FakeLedger()

        def handler(request):
            return httpx.Response(200, json=payload)

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, ledger=ledger, run_id="run-x")
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            assert SECRET not in str(excinfo.value)
            assert SECRET not in repr(excinfo.value)
        assert sleeps == []
        assert ledger.puts == []
        assert ledger.usage == []

    asyncio.run(scenario())


def test_invalid_json_response_is_redacted_and_raises_response_error(caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.teacher")

    async def scenario():
        ledger = FakeLedger()

        def handler(request):
            return httpx.Response(
                200,
                text='{"error": "bad json ' + SECRET,
                headers={"content-type": "application/json"},
            )

        async with make_client(handler) as client:
            teacher, sleeps = make_teacher(client=client, ledger=ledger, run_id="run-x")
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert SECRET not in str(exc)
            assert SECRET not in repr(exc)
            assert REDACTED in str(exc)
            formatted = "".join(traceback.format_exception(exc))
            assert SECRET not in formatted
        assert sleeps == []
        assert ledger.puts == []
        assert ledger.usage == []

    asyncio.run(scenario())
    log_text = "\n".join(
        record.getMessage() for record in caplog.records if record.name == "struaxis.teacher"
    )
    assert SECRET not in log_text


# ---------------------------------------------------------------------------
# Batch completion
# ---------------------------------------------------------------------------


def test_complete_many_bounds_concurrency_and_preserves_order():
    async def scenario():
        active = 0
        peak = 0
        seen: list[str] = []

        async def handler(request):
            nonlocal active, peak
            body = json.loads(request.content)
            content = body["messages"][-1]["content"]
            seen.append(content)
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
            finally:
                active -= 1
            return chat_response(f"answer:{content}")

        config = make_config(concurrency=2)
        items: list[Any] = [
            TeacherRequest(
                messages=[{"role": "user", "content": "q0"}], request_id="id-0"
            ),
            [{"role": "user", "content": "q1"}],
            TeacherRequest(
                messages=[{"role": "user", "content": "q2"}], request_id="id-2"
            ),
            [{"role": "user", "content": "q3"}],
            [{"role": "user", "content": "q4"}],
            [{"role": "user", "content": "q5"}],
        ]
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config)
            results = await teacher.complete_many(items)

        assert [r.content for r in results] == [f"answer:q{i}" for i in range(6)]
        assert [r.request_id for r in results] == ["id-0", None, "id-2", None, None, None]
        assert peak == 2
        assert sorted(seen) == [f"q{i}" for i in range(6)]

    asyncio.run(scenario())


def test_complete_many_concurrency_override_with_generator_input():
    async def scenario():
        active = 0
        peak = 0

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.005)
            finally:
                active -= 1
            body = json.loads(request.content)
            return chat_response(f"echo:{body['messages'][-1]['content']}")

        config = make_config(concurrency=4)
        requests = (
            TeacherRequest(messages=[{"role": "user", "content": f"g{i}"}], request_id=f"gid-{i}")
            for i in range(4)
        )
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=config)
            results = await teacher.complete_many(requests, concurrency=1)

        assert [r.content for r in results] == [f"echo:g{i}" for i in range(4)]
        assert [r.request_id for r in results] == [f"gid-{i}" for i in range(4)]
        assert peak == 1

    asyncio.run(scenario())


def test_complete_many_empty_and_invalid_concurrency():
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response()

        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client)
            assert await teacher.complete_many([]) == []
            assert await teacher.complete_many(iter(())) == []
            for bad in (0, -1, 1.5, True):
                with pytest.raises(TeacherConfigError) as excinfo:
                    await teacher.complete_many([MESSAGES], concurrency=bad)
                assert isinstance(excinfo.value, ValueError)
        assert calls == []

    asyncio.run(scenario())


def test_complete_many_return_exceptions_preserves_order_and_isolates_failures():
    async def scenario():
        ledger = FakeLedger()
        calls: list[str] = []

        async def handler(request):
            body = json.loads(request.content)
            content = body["messages"][-1]["content"]
            calls.append(content)
            await asyncio.sleep(0.005)
            if content == "bad-http":
                return httpx.Response(400, json={"error": f"rejected {SECRET}"})
            return chat_response(f"ok:{content}")

        items: list[Any] = [
            [{"role": "user", "content": "one"}],
            [{"role": "user", "content": "bad-http"}],
            [{"role": "user", "content": "two"}],
            [],
            [{"role": "user", "content": "three"}],
        ]
        async with make_client(handler) as client:
            teacher, _ = make_teacher(
                client=client,
                ledger=ledger,
                run_id="run-batch",
                config=make_config(concurrency=2),
            )
            results = await teacher.complete_many(items, return_exceptions=True)

        assert len(results) == 5
        assert isinstance(results[0], TeacherResponse)
        assert results[0].content == "ok:one"
        assert isinstance(results[1], TeacherHTTPError)
        assert results[1].status_code == 400
        assert SECRET not in str(results[1])
        assert REDACTED in str(results[1])
        assert isinstance(results[2], TeacherResponse)
        assert results[2].content == "ok:two"
        assert isinstance(results[3], TeacherError)
        assert isinstance(results[3], ValueError)
        assert isinstance(results[4], TeacherResponse)
        assert results[4].content == "ok:three"
        assert sorted(calls) == ["bad-http", "one", "three", "two"]
        assert len(ledger.puts) == 3
        assert len(ledger.usage) == 3
        assert all(record["cached"] is False for record in ledger.usage)

    asyncio.run(scenario())


def test_complete_many_fail_fast_cancels_pending_and_leaves_no_tasks():
    async def scenario():
        loop = asyncio.get_running_loop()
        loop_errors: list[dict[str, Any]] = []
        loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
        cancelled: list[str] = []

        async def handler(request):
            body = json.loads(request.content)
            content = body["messages"][-1]["content"]
            if content == "fail":
                return httpx.Response(400, json={"error": "nope"})
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(content)
                raise
            return chat_response(f"done:{content}")

        items: list[Any] = [
            [{"role": "user", "content": "slow-1"}],
            [{"role": "user", "content": "fail"}],
            [{"role": "user", "content": "slow-2"}],
            [{"role": "user", "content": "slow-3"}],
            [{"role": "user", "content": "slow-4"}],
        ]
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=make_config(concurrency=3))
            with pytest.raises(TeacherHTTPError) as excinfo:
                await asyncio.wait_for(teacher.complete_many(items), timeout=1.0)
            assert excinfo.value.status_code == 400
            await asyncio.sleep(0)
            current = asyncio.current_task()
            leftovers = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
            assert leftovers == []
            assert len(cancelled) >= 1
            assert set(cancelled) <= {"slow-1", "slow-2", "slow-3", "slow-4"}
        await asyncio.sleep(0)
        assert loop_errors == []

    asyncio.run(scenario())


def test_complete_many_return_exceptions_false_raises_first_error_without_gather_wrapper():
    async def scenario():
        def handler(request):
            body = json.loads(request.content)
            if body["messages"][-1]["content"] == "bad":
                return httpx.Response(401, json={"error": f"unauthorized {SECRET}"})
            return chat_response("fine")

        items = [
            [{"role": "user", "content": "good"}],
            [{"role": "user", "content": "bad"}],
        ]
        async with make_client(handler) as client:
            teacher, _ = make_teacher(client=client, config=make_config(concurrency=2))
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete_many(items, return_exceptions=False)
            assert excinfo.value.status_code == 401
            assert not isinstance(excinfo.value, ExceptionGroup)
            assert SECRET not in str(excinfo.value)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Context management and client ownership
# ---------------------------------------------------------------------------


def test_injected_client_is_not_closed_by_teacher_context():
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return chat_response("ok")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            teacher, _ = make_teacher(client=client)
            async with teacher as entered:
                assert entered is teacher
                assert teacher.client is client
                first = await teacher.complete(MESSAGES)
            assert first.content == "ok"
            assert client.is_closed is False
            await teacher.aclose()
            assert client.is_closed is False
            assert teacher.client is client
            second = await teacher.complete(MESSAGES)
            assert second.content == "ok"
            assert len(calls) == 2
        finally:
            await client.aclose()
        assert client.is_closed is True

    asyncio.run(scenario())


def test_owned_client_is_lazy_configured_from_config_and_closed(monkeypatch):
    async def scenario():
        created: list[dict[str, Any]] = []
        real_async_client = httpx.AsyncClient

        def handler(request):
            return chat_response("owned")

        def factory(*args: Any, **kwargs: Any):
            created.append({"args": args, "kwargs": kwargs})
            client = real_async_client(*args, transport=httpx.MockTransport(handler), **kwargs)
            created[-1]["client"] = client
            return client

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        config = make_config(base_url="https://teacher.test/v1/", timeout=12.5, concurrency=3)
        teacher, _ = make_teacher(config=config, client=None, environ={"OPENAI_API_KEY": SECRET})
        assert teacher.client is None
        assert created == []

        async with teacher as entered:
            assert entered is teacher
            resp = await teacher.complete(MESSAGES)
            assert resp.content == "owned"
            assert len(created) == 1
            client_obj = teacher.client
            assert client_obj is not None
            assert client_obj.is_closed is False

        assert created[0]["args"] == ()
        assert created[0]["kwargs"]["base_url"] == "https://teacher.test/v1"
        assert created[0]["kwargs"]["timeout"] == 12.5
        limits = created[0]["kwargs"]["limits"]
        assert limits.max_connections == 3
        assert limits.max_keepalive_connections == 3
        assert client_obj.is_closed is True
        assert teacher.client is None
        await teacher.aclose()  # idempotent no-op after closing / when no client exists
        assert teacher.client is None

    asyncio.run(scenario())


def test_missing_httpx_raises_adapter_unavailable(monkeypatch):
    async def scenario():
        teacher, _ = make_teacher(client=None, environ={"OPENAI_API_KEY": SECRET})
        monkeypatch.setitem(sys.modules, "httpx", None)
        with pytest.raises(AdapterUnavailableError) as excinfo:
            await teacher.complete(MESSAGES)
        message = str(excinfo.value)
        assert "pip install 'struaxis[http]'" in message
        assert SECRET not in message
        assert teacher.client is None

    asyncio.run(scenario())


def test_missing_httpx_does_not_affect_cache_hits(monkeypatch):
    config = make_config()
    expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
    usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    ledger = FakeLedger(
        {
            expected_hash: {
                "provider": config.provider,
                "model": "cached-model",
                "response": {"content": "cached", "finish_reason": "stop", "usage": usage},
                "usage": usage,
                "cost_usd": 0.2,
            }
        }
    )

    async def scenario():
        teacher = OpenAICompatibleTeacher(config, ledger=ledger, environ={})
        monkeypatch.setitem(sys.modules, "httpx", None)
        resp = await teacher.complete(MESSAGES)
        assert resp.cached is True
        assert resp.content == "cached"
        assert teacher.client is None

    asyncio.run(scenario())
