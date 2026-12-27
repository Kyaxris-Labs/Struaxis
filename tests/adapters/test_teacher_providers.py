"""Tests for native Anthropic/Gemini teacher providers and shared budget integration."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from struaxis.adapters.teacher import (  # noqa: E402
    AnthropicTeacher,
    GeminiTeacher,
    OpenAICompatibleTeacher,
    TeacherBudgetError,
    TeacherBudgetGuard,
    TeacherBudgetPolicy,
    TeacherConfig,
    TeacherConfigError,
    TeacherError,
    TeacherHTTPError,
    TeacherRequest,
    TeacherResponse,
    TeacherResponseError,
    request_hash,
)
from struaxis.core.errors import AdapterUnavailableError  # noqa: E402
from struaxis.redaction import REDACTED  # noqa: E402

SECRET = "sk-native-secret-xyz"
OPENAI_SECRET = "sk-openai-secret-xyz"
GEMINI_SECRET = "gm-native-secret-xyz"
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "hello"}]
USAGE = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
_UNSET = object()


@asynccontextmanager
async def make_client(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        await client.aclose()


def anthropic_config(**overrides: Any) -> TeacherConfig:
    data: dict[str, Any] = {
        "model": "claude-test",
        "base_url": "https://anthropic.test/v1",
        "api_key_env": "ANTHROPIC_API_KEY",
        "provider": "anthropic",
    }
    data.update(overrides)
    return TeacherConfig(**data)


def gemini_config(**overrides: Any) -> TeacherConfig:
    data: dict[str, Any] = {
        "model": "gemini-test",
        "base_url": "https://gemini.test/v1beta",
        "api_key_env": "GEMINI_API_KEY",
        "provider": "gemini",
    }
    data.update(overrides)
    return TeacherConfig(**data)


def anthropic_payload(
    content: str | list[dict[str, Any]] = "ok",
    *,
    model: str = "claude-returned",
    input_tokens: int = 1000,
    output_tokens: int = 500,
    stop_reason: str | None = "end_turn",
) -> dict[str, Any]:
    blocks = (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else content
    )
    payload: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
    if stop_reason is not None:
        payload["stop_reason"] = stop_reason
    return payload


def anthropic_response(
    content: str | list[dict[str, Any]] = "ok",
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    **kwargs: Any,
):
    return httpx.Response(
        status_code,
        json=anthropic_payload(content, **kwargs),
        headers=headers,
    )


def gemini_payload(
    content: str = "ok",
    *,
    model: str = "gemini-returned",
    prompt_tokens: int = 1000,
    candidate_tokens: int = 500,
    total_tokens: int = 1500,
    finish_reason: str | None = "STOP",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": content}]},
                "finishReason": finish_reason,
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": candidate_tokens,
            "totalTokenCount": total_tokens,
        },
        "modelVersion": model,
    }
    return payload


def gemini_response(
    content: str = "ok",
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    **kwargs: Any,
):
    return httpx.Response(status_code, json=gemini_payload(content, **kwargs), headers=headers)


def provider_response(kind: str, content: str = "ok", **kwargs: Any):
    if kind == "anthropic":
        return anthropic_response(content, **kwargs)
    if kind == "gemini":
        return gemini_response(content, **kwargs)
    raise AssertionError(kind)


def provider_payload(kind: str, content: str = "ok", **kwargs: Any) -> dict[str, Any]:
    if kind == "anthropic":
        return anthropic_payload(content, **kwargs)
    if kind == "gemini":
        return gemini_payload(content, **kwargs)
    raise AssertionError(kind)


def provider_config(kind: str, **overrides: Any) -> TeacherConfig:
    if kind == "openai":
        data: dict[str, Any] = {
            "model": "openai-test",
            "base_url": "https://openai.test/v1",
            "api_key_env": "OPENAI_API_KEY",
            "provider": "openai-compatible",
        }
        data.update(overrides)
        return TeacherConfig(**data)
    if kind == "anthropic":
        return anthropic_config(**overrides)
    if kind == "gemini":
        return gemini_config(**overrides)
    raise AssertionError(kind)


def provider_class(kind: str):
    if kind == "openai":
        return OpenAICompatibleTeacher
    if kind == "anthropic":
        return AnthropicTeacher
    if kind == "gemini":
        return GeminiTeacher
    raise AssertionError(kind)


def provider_secret(kind: str) -> str:
    return {
        "openai": OPENAI_SECRET,
        "anthropic": SECRET,
        "gemini": GEMINI_SECRET,
    }[kind]


def provider_env(kind: str) -> dict[str, str]:
    return {
        "openai": {"OPENAI_API_KEY": OPENAI_SECRET},
        "anthropic": {"ANTHROPIC_API_KEY": SECRET},
        "gemini": {"GEMINI_API_KEY": GEMINI_SECRET},
    }[kind]


def provider_success_response(kind: str, content: str = "ok", **kwargs: Any):
    if kind == "openai":
        payload = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": kwargs.get("model", "openai-returned"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": kwargs.get("finish_reason", "stop"),
                }
            ],
            "usage": kwargs.get("usage", dict(USAGE)),
        }
        return httpx.Response(kwargs.get("status_code", 200), json=payload, headers=kwargs.get("headers"))
    return provider_response(kind, content, **kwargs)


def make_provider_teacher(
    kind: str,
    config: TeacherConfig,
    *,
    ledger: Any = None,
    run_id: str | None = None,
    node_name: str | None = None,
    client: Any = None,
    environ: Any = _UNSET,
    sleeps: list[float] | None = None,
    jitter: Any = None,
    budget: Any = None,
):
    cls = provider_class(kind)
    sleep_calls = sleeps if sleeps is not None else []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    env = provider_env(kind) if environ is _UNSET else environ
    teacher = cls(
        config,
        ledger=ledger,
        run_id=run_id,
        node_name=node_name,
        client=client,
        sleep=fake_sleep,
        jitter=(lambda: 0.0) if jitter is None else jitter,
        environ=env,
        budget=budget,
    )
    return teacher, sleep_calls


class FakeLedger:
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


# ---------------------------------------------------------------------------
# Exports and lazy imports
# ---------------------------------------------------------------------------


def test_teacher_exports_include_native_providers_and_budget():
    import struaxis.adapters.teacher as teacher_pkg

    expected = {
        "OpenAICompatibleTeacher",
        "AnthropicTeacher",
        "GeminiTeacher",
        "TeacherBudgetDecision",
        "TeacherBudgetError",
        "TeacherBudgetGuard",
        "TeacherBudgetPolicy",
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
    assert issubclass(TeacherBudgetError, TeacherError)


def test_native_providers_import_lazily_without_httpx():
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "src"
    code = "\n".join(
        [
            "import sys",
            "sys.modules['httpx'] = None",
            "from struaxis.adapters.teacher import AnthropicTeacher, GeminiTeacher, TeacherConfig",
            "from struaxis.adapters.teacher import TeacherBudgetGuard, TeacherBudgetPolicy",
            "a = AnthropicTeacher(TeacherConfig(model='claude-m'), environ={})",
            "g = GeminiTeacher(TeacherConfig(model='gemini-m'), environ={})",
            "assert a.config.base_url == 'https://api.anthropic.com/v1'",
            "assert a.config.api_key_env == 'ANTHROPIC_API_KEY'",
            "assert g.config.base_url == 'https://generativelanguage.googleapis.com/v1beta'",
            "assert g.config.api_key_env == 'GEMINI_API_KEY'",
            "assert TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1)).preflight().allowed",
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


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------


def test_provider_defaults_and_explicit_overrides():
    anthropic = AnthropicTeacher(TeacherConfig(model="claude-m"), environ={})
    assert anthropic.config.base_url == "https://api.anthropic.com/v1"
    assert anthropic.config.api_key_env == "ANTHROPIC_API_KEY"
    assert anthropic.config.provider == "anthropic"

    gemini = GeminiTeacher(TeacherConfig(model="gemini-m"), environ={})
    assert gemini.config.base_url == "https://generativelanguage.googleapis.com/v1beta"
    assert gemini.config.api_key_env == "GEMINI_API_KEY"
    assert gemini.config.provider == "gemini"

    for cls, default_base, default_env, default_provider in (
        (AnthropicTeacher, "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", "anthropic"),
        (
            GeminiTeacher,
            "https://generativelanguage.googleapis.com/v1beta",
            "GEMINI_API_KEY",
            "gemini",
        ),
    ):
        config = TeacherConfig(
            model="m",
            base_url="https://custom.test/api",
            api_key_env="CUSTOM_KEY",
            provider="custom-provider",
        )
        teacher = cls(config, environ={})
        assert teacher.config.base_url == "https://custom.test/api"
        assert teacher.config.api_key_env == "CUSTOM_KEY"
        assert teacher.config.provider == "custom-provider"
        assert default_base != "https://custom.test/api"
        assert default_env != "CUSTOM_KEY"
        assert default_provider != "custom-provider"


def test_provider_constructors_reject_invalid_config_and_budget():
    for cls in (AnthropicTeacher, GeminiTeacher):
        with pytest.raises(TeacherConfigError):
            cls(object())  # type: ignore[arg-type]
        with pytest.raises(TeacherConfigError):
            cls(TeacherConfig(model="m"), budget=object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Anthropic Messages API
# ---------------------------------------------------------------------------


def test_anthropic_request_shape_headers_system_mapping_and_response_mapping():
    async def scenario():
        seen: list[Any] = []

        def handler(request):
            seen.append(request)
            return anthropic_response(
                [
                    {"type": "thinking", "thinking": "hidden"},
                    {"type": "text", "text": "Hel"},
                    {"type": "text", "text": "lo"},
                ],
                model="claude-returned",
                input_tokens=1000,
                output_tokens=500,
                stop_reason="end_turn",
            )

        messages = [
            {"role": "system", "content": "Be precise."},
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Question"},
        ]
        config = anthropic_config(
            base_url="https://anthropic.test/v1/",
            default_params={"temperature": 0.2, "max_tokens": 512},
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
            provider="custom-anthropic",
        )
        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher(
                "anthropic", config, client=client
            )
            resp = await teacher.complete(
                messages,
                params={"max_tokens": 64, "metadata": {"user_id": "u1"}},
                request_id="req-a",
            )

        assert len(seen) == 1
        req = seen[0]
        assert req.method == "POST"
        assert str(req.url) == "https://anthropic.test/v1/messages"
        assert req.headers["x-api-key"] == SECRET
        assert req.headers["anthropic-version"] == "2026-10-21"
        assert req.headers["content-type"] == "application/json"
        assert "authorization" not in req.headers

        body = json.loads(req.content)
        assert body == {
            "model": "claude-test",
            "max_tokens": 64,
            "temperature": 0.2,
            "metadata": {"user_id": "u1"},
            "system": "Be precise.\n\nAnswer briefly.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Question"},
            ],
        }
        merged = {"temperature": 0.2, "max_tokens": 64, "metadata": {"user_id": "u1"}}
        expected_hash = request_hash(
            messages,
            merged,
            model=config.model,
            base_url=config.base_url,
        )
        assert resp.request_hash == expected_hash
        assert resp.request_id == "req-a"
        assert resp.content == "Hello"
        assert resp.model == "claude-returned"
        assert resp.usage == USAGE
        assert resp.cost_usd == pytest.approx(0.004)
        assert resp.finish_reason == "end_turn"
        assert resp.cached is False
        assert sleeps == []
        assert config.default_params == {"temperature": 0.2, "max_tokens": 512}
        assert messages[0]["content"] == "Be precise."

    asyncio.run(scenario())


def test_anthropic_adds_default_max_tokens_and_omits_absent_system():
    async def scenario():
        bodies: list[dict[str, Any]] = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return anthropic_response("ok")

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("anthropic", anthropic_config(), client=client)
            first = await teacher.complete(MESSAGES)
            second = await teacher.complete(MESSAGES, params={"max_tokens": 7})

        assert bodies[0]["max_tokens"] == 1024
        assert "system" not in bodies[0]
        assert bodies[1]["max_tokens"] == 7
        assert first.content == "ok"
        assert second.content == "ok"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "tool", "content": "x"}],
        [{"role": "developer", "content": "x"}],
        [{"role": "system", "content": "only system"}],
        [{"role": "system", "content": 123}, {"role": "user", "content": "hi"}],
    ],
)
def test_anthropic_rejects_unsupported_roles_content_and_empty_dialogue(messages):
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return anthropic_response()

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("anthropic", anthropic_config(), client=client)
            with pytest.raises(TeacherError) as excinfo:
                await teacher.complete(messages)
            assert isinstance(excinfo.value, ValueError)
        assert calls == []

    asyncio.run(scenario())


def test_anthropic_missing_api_key_env_mentions_name_only_and_sends_no_request():
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return anthropic_response()

        env: dict[str, str] = {}
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                "anthropic", anthropic_config(), client=client, environ=env
            )
            with pytest.raises(TeacherConfigError) as excinfo:
                await teacher.complete(MESSAGES)
            message = str(excinfo.value)
            assert "ANTHROPIC_API_KEY" in message
            assert SECRET not in message
            assert SECRET not in repr(excinfo.value)
            env["ANTHROPIC_API_KEY"] = "sk-first"
            await teacher.complete(MESSAGES)
            env["ANTHROPIC_API_KEY"] = "sk-second"
            await teacher.complete(MESSAGES)
        assert len(calls) == 2
        assert calls[0].headers["x-api-key"] == "sk-first"
        assert calls[1].headers["x-api-key"] == "sk-second"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"content": None},
        {"content": "text"},
        {"content": []},
        {"content": [{"type": "text", "text": 123}]},
        {"content": [{"type": "text"}]},
        {"content": [{"type": "tool_use", "name": "x"}]},
    ],
)
def test_anthropic_malformed_200_raises_response_error_without_cache_or_ledger(
    payload: dict[str, Any],
):
    async def scenario():
        ledger = FakeLedger()
        budget = TeacherBudgetGuard(TeacherBudgetPolicy())
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=payload)

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                "anthropic",
                anthropic_config(),
                client=client,
                ledger=ledger,
                run_id="run-x",
                budget=budget,
            )
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            assert SECRET not in str(excinfo.value)
            assert SECRET not in repr(excinfo.value)
        assert len(calls) == 1
        assert ledger.puts == []
        assert ledger.usage == []
        assert budget.requests == 0
        assert budget.spend_usd == 0.0

    asyncio.run(scenario())


def test_anthropic_invalid_json_response_is_redacted_and_raises_response_error():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                text='{"error": "bad json ' + SECRET,
                headers={"content-type": "application/json"},
            )

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("anthropic", anthropic_config(), client=client)
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert SECRET not in str(exc)
            assert SECRET not in repr(exc)
            assert REDACTED in str(exc)

    asyncio.run(scenario())


def test_anthropic_success_defaults_usage_and_model_metadata():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "plain"}]},
            )

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("anthropic", anthropic_config(), client=client)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "plain"
        assert resp.model == "claude-test"
        assert resp.usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        assert resp.finish_reason is None
        assert resp.cost_usd == 0.0

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Gemini generateContent API
# ---------------------------------------------------------------------------


def test_gemini_request_shape_headers_system_mapping_and_response_mapping():
    async def scenario():
        seen: list[Any] = []

        def handler(request):
            seen.append(request)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Hel"}, {"text": "lo"}],
                            },
                            "finishReason": "STOP",
                            "index": 0,
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 500,
                        "totalTokenCount": 1500,
                    },
                    "modelVersion": "gemini-returned",
                },
            )

        messages = [
            {"role": "system", "content": "Follow rules."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Question"},
        ]
        config = gemini_config(
            base_url="https://gemini.test/v1beta/",
            default_params={"temperature": 0.2, "max_tokens": 128, "top_p": 0.9},
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
            provider="custom-gemini",
        )
        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher("gemini", config, client=client)
            resp = await teacher.complete(
                messages,
                params={"temperature": 0.7, "top_k": 5, "stop": ["STOP"]},
                request_id="req-g",
            )

        assert len(seen) == 1
        req = seen[0]
        assert req.method == "POST"
        assert str(req.url) == "https://gemini.test/v1beta/models/gemini-test:generateContent"
        assert SECRET not in str(req.url)
        assert GEMINI_SECRET not in str(req.url)
        assert req.headers["x-goog-api-key"] == GEMINI_SECRET
        assert req.headers["content-type"] == "application/json"
        assert "key=" not in str(req.url)
        assert "authorization" not in req.headers

        body = json.loads(req.content)
        assert body == {
            "contents": [
                {"role": "user", "parts": [{"text": "Hello"}]},
                {"role": "model", "parts": [{"text": "Hi"}]},
                {"role": "user", "parts": [{"text": "Question"}]},
            ],
            "systemInstruction": {"parts": [{"text": "Follow rules."}]},
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 128,
                "topP": 0.9,
                "topK": 5,
                "stopSequences": ["STOP"],
            },
        }
        merged = {
            "temperature": 0.7,
            "max_tokens": 128,
            "top_p": 0.9,
            "top_k": 5,
            "stop": ["STOP"],
        }
        expected_hash = request_hash(
            messages,
            merged,
            model=config.model,
            base_url=config.base_url,
        )
        assert resp.request_hash == expected_hash
        assert resp.request_id == "req-g"
        assert resp.content == "Hello"
        assert resp.model == "gemini-returned"
        assert resp.usage == USAGE
        assert resp.cost_usd == pytest.approx(0.004)
        assert resp.finish_reason == "STOP"
        assert resp.cached is False
        assert sleeps == []
        assert config.default_params == {"temperature": 0.2, "max_tokens": 128, "top_p": 0.9}
        assert messages[0]["content"] == "Follow rules."

    asyncio.run(scenario())


def test_gemini_omits_generation_config_when_no_params_and_strips_models_prefix():
    async def scenario():
        bodies: list[dict[str, Any]] = []
        urls: list[str] = []

        def handler(request):
            urls.append(str(request.url))
            bodies.append(json.loads(request.content))
            return gemini_response("ok")

        async with make_client(handler) as client:
            config = gemini_config(model="models/gemini-prefixed")
            teacher, _ = make_provider_teacher("gemini", config, client=client)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "ok"
        assert urls == [
            "https://gemini.test/v1beta/models/gemini-prefixed:generateContent"
        ]
        assert bodies == [{"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        {"candidates": None},
        {"candidates": ["bad"]},
        {"candidates": [{}]},
        {"candidates": [{"content": {}}]},
        {"candidates": [{"content": {"parts": []}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": {}}]}}]},
        {"candidates": [{"content": {"parts": [{"text": ""}]}, "finishReason": "SAFETY"}]},
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"blockReason": "BLOCKLIST"},
    ],
)
def test_gemini_blocked_or_empty_candidates_raise_response_error_safely(payload: dict[str, Any]):
    async def scenario():
        ledger = FakeLedger()
        budget = TeacherBudgetGuard(TeacherBudgetPolicy())
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=payload)

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                "gemini",
                gemini_config(),
                client=client,
                ledger=ledger,
                run_id="run-g",
                budget=budget,
            )
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert GEMINI_SECRET not in str(exc)
            assert GEMINI_SECRET not in repr(exc)
        assert len(calls) == 1
        assert ledger.puts == []
        assert ledger.usage == []
        assert budget.requests == 0
        assert budget.spend_usd == 0.0

    asyncio.run(scenario())


def test_gemini_blocked_reason_is_included_without_leaking_secret():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                json={"promptFeedback": {"blockReason": f"SAFETY {GEMINI_SECRET}"}},
            )

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("gemini", gemini_config(), client=client)
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
        message = str(excinfo.value)
        assert "SAFETY" in message
        assert GEMINI_SECRET not in message
        assert GEMINI_SECRET not in repr(excinfo.value)
        assert REDACTED in message

    asyncio.run(scenario())


def test_gemini_invalid_json_response_is_redacted_and_raises_response_error():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                text='{"error": "bad json ' + GEMINI_SECRET,
                headers={"content-type": "application/json"},
            )

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("gemini", gemini_config(), client=client)
            with pytest.raises(TeacherResponseError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert GEMINI_SECRET not in str(exc)
            assert GEMINI_SECRET not in repr(exc)
            assert REDACTED in str(exc)

    asyncio.run(scenario())


def test_gemini_usage_fallbacks_and_model_alias():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "plain"}]},
                            "finishReason": 99,
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 3,
                        "candidatesTokenCount": -1,
                        "totalTokenCount": "bad",
                    },
                    "model": "gemini-model-field",
                },
            )

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("gemini", gemini_config(), client=client)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "plain"
        assert resp.model == "gemini-model-field"
        assert resp.usage == {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 0}
        assert resp.finish_reason is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "tool", "content": "x"}],
        [{"role": "system", "content": "only system"}],
        [{"role": "user", "content": 123}],
        [{"role": "user", "content": []}],
        [{"role": "user", "content": [{"not_text": "x"}]}],
        [{"role": "system", "content": 123}, {"role": "user", "content": "hi"}],
    ],
)
def test_gemini_rejects_unsupported_roles_and_content_shapes(messages):
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return gemini_response()

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher("gemini", gemini_config(), client=client)
            with pytest.raises(TeacherError) as excinfo:
                await teacher.complete(messages)
            assert isinstance(excinfo.value, ValueError)
        assert calls == []

    asyncio.run(scenario())


def test_gemini_missing_api_key_env_mentions_name_only_and_sends_no_request():
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return gemini_response()

        env: dict[str, str] = {}
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                "gemini", gemini_config(), client=client, environ=env
            )
            with pytest.raises(TeacherConfigError) as excinfo:
                await teacher.complete(MESSAGES)
            message = str(excinfo.value)
            assert "GEMINI_API_KEY" in message
            assert GEMINI_SECRET not in message
            assert GEMINI_SECRET not in repr(excinfo.value)
            env["GEMINI_API_KEY"] = "gm-first"
            await teacher.complete(MESSAGES)
            env["GEMINI_API_KEY"] = "gm-second"
            await teacher.complete(MESSAGES)
        assert len(calls) == 2
        assert calls[0].headers["x-goog-api-key"] == "gm-first"
        assert calls[1].headers["x-goog-api-key"] == "gm-second"

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Retries and redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_non_retryable_400_is_redacted_and_not_retried(kind: str, caplog):
    caplog.set_level(logging.DEBUG, logger="struaxis.teacher")

    async def scenario():
        config = provider_config(kind, max_retries=3)
        secret = provider_secret(kind)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(
                400,
                json={"error": f"bad request with key {secret}"},
            )

        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher(kind, config, client=client)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert exc.status_code == 400
            message = str(exc)
            assert "HTTP" in message
            assert "400" in message
            assert secret not in message
            assert secret not in repr(exc)
            assert REDACTED in message
            assert "bad request" in message
            assert len(calls) == 1
            assert sleeps == []

    asyncio.run(scenario())
    log_text = "\n".join(
        record.getMessage() for record in caplog.records if record.name == "struaxis.teacher"
    )
    assert provider_secret(kind) not in log_text


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_retryable_statuses_honor_numeric_retry_after_then_succeed(kind: str):
    async def scenario():
        config = provider_config(
            kind,
            max_retries=2,
            backoff_base=0.5,
            backoff_max=8.0,
        )
        responses = [
            httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "slow"}),
            httpx.Response(503, json={"error": "unavailable"}),
            provider_response(kind, "recovered"),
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
            teacher, sleeps = make_provider_teacher(kind, config, client=client, jitter=jitter)
            resp = await teacher.complete(MESSAGES)
        assert resp.content == "recovered"
        assert len(calls) == 3
        assert sleeps == [1.5, pytest.approx(1.75)]
        assert jitter_calls == [1]

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
@pytest.mark.parametrize("status", [408, 425, 429, 500, 503])
def test_provider_all_retryable_statuses_retry_until_exhausted(kind: str, status: int):
    async def scenario():
        config = provider_config(kind, max_retries=1, backoff_base=0.25, backoff_max=1.0)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return httpx.Response(status, json={"error": "retry me"})

        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher(kind, config, client=client)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)
            assert excinfo.value.status_code == status
            assert len(calls) == 2
            assert sleeps == [0.25]

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_transport_error_retries_then_raises_redacted_http_error(kind: str):
    async def scenario():
        config = provider_config(kind, max_retries=1, backoff_base=0.5, backoff_max=2.0)
        secret = provider_secret(kind)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            raise httpx.ConnectError(f"cannot connect with key {secret}")

        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher(kind, config, client=client)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await teacher.complete(MESSAGES)
            exc = excinfo.value
            assert exc.status_code is None
            assert secret not in str(exc)
            assert secret not in repr(exc)
            assert REDACTED in str(exc)
            assert len(calls) == 2
            assert sleeps == [0.5]

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Cache, ledger, request hashes and provider pricing
# ---------------------------------------------------------------------------


def test_provider_request_hash_differs_by_default_base_url():
    anthropic = AnthropicTeacher(TeacherConfig(model="same-model"), environ={})
    gemini = GeminiTeacher(TeacherConfig(model="same-model"), environ={})
    an_hash = request_hash(MESSAGES, {}, model="same-model", base_url=anthropic.config.base_url)
    gm_hash = request_hash(MESSAGES, {}, model="same-model", base_url=gemini.config.base_url)
    assert anthropic.config.base_url != gemini.config.base_url
    assert an_hash != gm_hash


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_cache_miss_records_spend_and_cache_hit_skips_http_key_and_budget(kind: str):
    async def scenario():
        ledger = FakeLedger()
        budget = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=2))
        config = provider_config(
            kind,
            base_url=(
                "https://anthropic.test/v1"
                if kind == "anthropic"
                else "https://gemini.test/v1beta"
            ),
            provider=f"custom-{kind}",
            default_params={"temperature": 0.1},
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_success_response(kind, "fresh", model=f"{kind}-returned")

        env = provider_env(kind)
        merged = {"temperature": 0.7}
        expected_hash = request_hash(
            MESSAGES,
            merged,
            model=config.model,
            base_url=config.base_url,
        )
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                kind,
                config,
                ledger=ledger,
                run_id="run-1",
                node_name="teacher",
                client=client,
                environ=env,
                budget=budget,
            )
            first = await teacher.complete(
                MESSAGES, params={"temperature": 0.7}, request_id="id-a"
            )
            assert first.cached is False
            assert first.content == "fresh"
            assert first.model == f"{kind}-returned"
            assert first.usage == USAGE
            assert first.cost_usd == pytest.approx(0.004)
            assert first.request_hash == expected_hash
            assert len(calls) == 1
            assert len(ledger.puts) == 1
            put = ledger.puts[0]
            assert put["request_hash"] == expected_hash
            assert put["provider"] == f"custom-{kind}"
            assert put["model"] == f"{kind}-returned"
            assert put["response"] == {
                "content": "fresh",
                "finish_reason": "end_turn" if kind == "anthropic" else "STOP",
                "usage": USAGE,
            }
            assert put["usage"] == USAGE
            assert put["cost_usd"] == pytest.approx(0.004)
            assert len(ledger.usage) == 1
            recorded = ledger.usage[0]
            assert recorded["run_id"] == "run-1"
            assert recorded["provider"] == f"custom-{kind}"
            assert recorded["model"] == f"{kind}-returned"
            assert recorded["prompt_tokens"] == 1000
            assert recorded["completion_tokens"] == 500
            assert recorded["cost_usd"] == pytest.approx(0.004)
            assert recorded["node_name"] == "teacher"
            assert recorded["cached"] is False
            assert recorded["metadata"] == {"request_hash": expected_hash}
            assert budget.snapshot() == {
                "spend_usd": pytest.approx(0.004),
                "requests": 1,
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
            }

            # Cache hit must not need credentials, touch HTTP, or charge budget again.
            env.clear()
            hit = await teacher.complete(
                MESSAGES, params={"temperature": 0.7}, request_id="id-b"
            )
            assert hit.cached is True
            assert hit.request_id == "id-b"
            assert hit.content == "fresh"
            assert hit.model == f"{kind}-returned"
            assert hit.usage == USAGE
            assert hit.cost_usd == 0.0
            assert hit.request_hash == expected_hash
            assert len(calls) == 1
            assert len(ledger.puts) == 1
            assert len(ledger.usage) == 2
            assert ledger.usage[1]["cached"] is True
            assert ledger.usage[1]["prompt_tokens"] == 0
            assert ledger.usage[1]["completion_tokens"] == 0
            assert ledger.usage[1]["cost_usd"] == 0.0
            assert budget.requests == 1
            assert budget.spend_usd == pytest.approx(0.004)

            env[config.api_key_env] = provider_secret(kind)
            third = await teacher.complete(
                MESSAGES, params={"temperature": 0.8}, request_id="id-c"
            )
            assert third.cached is False
            assert len(calls) == 2
            assert budget.requests == 2
            assert budget.spend_usd == pytest.approx(0.008)
            with pytest.raises(TeacherBudgetError, match="max_requests"):
                await teacher.complete(MESSAGES, params={"temperature": 0.9})
            assert len(calls) == 2
            assert budget.requests == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_malformed_cache_entry_raises_without_http(kind: str):
    async def scenario():
        config = provider_config(kind)
        expected_hash = request_hash(
            MESSAGES, {}, model=config.model, base_url=config.base_url
        )
        ledger = FakeLedger({expected_hash: {"response": {"content": None}, "usage": {}}})
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_response(kind)

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(kind, config, client=client, ledger=ledger)
            with pytest.raises(TeacherResponseError):
                await teacher.complete(MESSAGES)
        assert calls == []
        assert ledger.puts == []

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Budget integration across providers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini"])
def test_teacher_budget_denies_before_http_and_records_after_success(kind: str):
    async def scenario():
        guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1))
        config = provider_config(
            kind,
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_success_response(kind, "fresh", model=f"{kind}-returned")

        async with make_client(handler) as client:
            teacher, sleeps = make_provider_teacher(
                kind, config, client=client, budget=guard
            )
            first = await teacher.complete(MESSAGES)
            assert first.content == "fresh"
            assert first.cost_usd == pytest.approx(0.004)
            assert len(calls) == 1
            assert sleeps == []
            assert guard.requests == 1
            assert guard.spend_usd == pytest.approx(0.004)
            assert guard.input_tokens == 1000
            assert guard.output_tokens == 500
            assert guard.total_tokens == 1500

            with pytest.raises(TeacherBudgetError, match="max_requests") as excinfo:
                await teacher.complete([{"role": "user", "content": "second"}])
            assert len(calls) == 1
            assert guard.requests == 1
            assert excinfo.value.decision is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["openai", "anthropic", "gemini"])
def test_teacher_budget_denial_happens_before_key_lookup_client_or_http(kind: str):
    async def scenario():
        guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_spend_usd=1.0))
        config = provider_config(kind)
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_success_response(kind)

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(
                kind,
                config,
                client=client,
                environ={},
                budget=guard,
            )
            with pytest.raises(TeacherBudgetError) as excinfo:
                await teacher.complete(MESSAGES)
            message = str(excinfo.value)
            assert "cost" in message.lower()
            assert "max_spend_usd" in message
            assert provider_secret(kind) not in message
            assert calls == []
            assert guard.requests == 0
            assert guard.spend_usd == 0.0

        # Denial must not even lazily create a real client.
        teacher2 = provider_class(kind)(
            provider_config(kind),
            environ={},
            budget=guard,
        )
        with pytest.raises(TeacherBudgetError):
            await teacher2.complete(MESSAGES)
        assert teacher2.client is None

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Batch completion
# ---------------------------------------------------------------------------


def _extract_last_user_content(kind: str, body: dict[str, Any]) -> str:
    if kind == "anthropic":
        return body["messages"][-1]["content"]
    return body["contents"][-1]["parts"][0]["text"]


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_complete_many_bounds_concurrency_and_preserves_order(kind: str):
    async def scenario():
        active = 0
        peak = 0
        seen: list[str] = []

        async def handler(request):
            nonlocal active, peak
            body = json.loads(request.content)
            content = _extract_last_user_content(kind, body)
            seen.append(content)
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
            finally:
                active -= 1
            return provider_response(kind, f"answer:{content}")

        config = provider_config(kind, concurrency=2)
        items: list[Any] = [
            TeacherRequest(messages=[{"role": "user", "content": "q0"}], request_id="id-0"),
            [{"role": "user", "content": "q1"}],
            TeacherRequest(messages=[{"role": "user", "content": "q2"}], request_id="id-2"),
            [{"role": "user", "content": "q3"}],
            [{"role": "user", "content": "q4"}],
            [{"role": "user", "content": "q5"}],
        ]
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(kind, config, client=client)
            results = await teacher.complete_many(items)

        assert [r.content for r in results] == [f"answer:q{i}" for i in range(6)]
        assert [r.request_id for r in results] == ["id-0", None, "id-2", None, None, None]
        assert peak == 2
        assert sorted(seen) == [f"q{i}" for i in range(6)]

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_complete_many_override_invalid_concurrency_and_empty(kind: str):
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_response(kind)

        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(kind, provider_config(kind), client=client)
            assert await teacher.complete_many([]) == []
            assert await teacher.complete_many(iter(())) == []
            for bad in (0, -1, 1.5, True):
                with pytest.raises(TeacherConfigError):
                    await teacher.complete_many([MESSAGES], concurrency=bad)
        assert calls == []

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_complete_many_fail_fast_cancels_pending_and_leaves_no_tasks(kind: str):
    async def scenario():
        loop = asyncio.get_running_loop()
        loop_errors: list[dict[str, Any]] = []
        loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))
        cancelled: list[str] = []

        async def handler(request):
            body = json.loads(request.content)
            content = _extract_last_user_content(kind, body)
            if content == "fail":
                return httpx.Response(400, json={"error": "nope"})
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(content)
                raise
            return provider_response(kind, f"done:{content}")

        items: list[Any] = [
            [{"role": "user", "content": "slow-1"}],
            [{"role": "user", "content": "fail"}],
            [{"role": "user", "content": "slow-2"}],
            [{"role": "user", "content": "slow-3"}],
            [{"role": "user", "content": "slow-4"}],
        ]
        config = provider_config(kind, concurrency=3)
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(kind, config, client=client)
            with pytest.raises(TeacherHTTPError) as excinfo:
                await asyncio.wait_for(teacher.complete_many(items), timeout=1.0)
            assert excinfo.value.status_code == 400
            await asyncio.sleep(0)
            current = asyncio.current_task()
            leftovers = [
                t for t in asyncio.all_tasks() if t is not current and not t.done()
            ]
            assert leftovers == []
            assert len(cancelled) >= 1
            assert set(cancelled) <= {"slow-1", "slow-2", "slow-3", "slow-4"}
        await asyncio.sleep(0)
        assert loop_errors == []

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_complete_many_return_exceptions_preserves_order(kind: str):
    async def scenario():
        async def handler(request):
            await asyncio.sleep(0.005)
            body = json.loads(request.content)
            content = _extract_last_user_content(kind, body)
            if content == "bad-http":
                return httpx.Response(400, json={"error": f"rejected {provider_secret(kind)}"})
            return provider_response(kind, f"ok:{content}")

        items: list[Any] = [
            [{"role": "user", "content": "one"}],
            [{"role": "user", "content": "bad-http"}],
            [{"role": "user", "content": "two"}],
            [],
            [{"role": "user", "content": "three"}],
        ]
        config = provider_config(kind, concurrency=2)
        async with make_client(handler) as client:
            teacher, _ = make_provider_teacher(kind, config, client=client)
            results = await teacher.complete_many(items, return_exceptions=True)

        assert len(results) == 5
        assert isinstance(results[0], TeacherResponse)
        assert results[0].content == "ok:one"
        assert isinstance(results[1], TeacherHTTPError)
        assert results[1].status_code == 400
        assert provider_secret(kind) not in str(results[1])
        assert isinstance(results[2], TeacherResponse)
        assert results[2].content == "ok:two"
        assert isinstance(results[3], TeacherError)
        assert isinstance(results[3], ValueError)
        assert isinstance(results[4], TeacherResponse)
        assert results[4].content == "ok:three"

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Context management, ownership and httpx absence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_injected_client_is_not_closed(kind: str):
    async def scenario():
        calls: list[Any] = []

        def handler(request):
            calls.append(request)
            return provider_response(kind, "ok")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            teacher, _ = make_provider_teacher(kind, provider_config(kind), client=client)
            async with teacher as entered:
                assert entered is teacher
                assert teacher.client is client
                first = await teacher.complete(MESSAGES)
            assert first.content == "ok"
            assert client.is_closed is False
            await teacher.aclose()
            await teacher.close()
            assert client.is_closed is False
            assert teacher.client is client
            second = await teacher.complete(MESSAGES)
            assert second.content == "ok"
            assert len(calls) == 2
        finally:
            await client.aclose()
        assert client.is_closed is True

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_owned_client_is_lazy_configured_and_closed(kind: str, monkeypatch):
    async def scenario():
        created: list[dict[str, Any]] = []
        real_async_client = httpx.AsyncClient

        def handler(request):
            return provider_response(kind, "owned")

        def factory(*args: Any, **kwargs: Any):
            created.append({"args": args, "kwargs": kwargs})
            client = real_async_client(*args, transport=httpx.MockTransport(handler), **kwargs)
            created[-1]["client"] = client
            return client

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        config = provider_config(kind, base_url="https://provider.test/api/", timeout=12.5, concurrency=3)
        teacher, _ = make_provider_teacher(kind, config, client=None)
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
        assert created[0]["kwargs"]["base_url"] == "https://provider.test/api"
        assert created[0]["kwargs"]["timeout"] == 12.5
        limits = created[0]["kwargs"]["limits"]
        assert limits.max_connections == 3
        assert limits.max_keepalive_connections == 3
        assert client_obj.is_closed is True
        assert teacher.client is None
        await teacher.aclose()
        await teacher.close()
        assert teacher.client is None

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_missing_httpx_raises_adapter_unavailable(kind: str, monkeypatch):
    async def scenario():
        teacher, _ = make_provider_teacher(kind, provider_config(kind), client=None)
        monkeypatch.setitem(sys.modules, "httpx", None)
        with pytest.raises(AdapterUnavailableError) as excinfo:
            await teacher.complete(MESSAGES)
        message = str(excinfo.value)
        assert "pip install 'struaxis[http]'" in message
        assert provider_secret(kind) not in message
        assert teacher.client is None

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_provider_cache_hit_works_without_httpx(kind: str, monkeypatch):
    config = provider_config(kind)
    expected_hash = request_hash(MESSAGES, {}, model=config.model, base_url=config.base_url)
    usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    entry = {
        "provider": config.provider,
        "model": "cached-model",
        "response": {"content": "cached", "finish_reason": "stop", "usage": usage},
        "usage": usage,
        "cost_usd": 0.2,
    }
    ledger = FakeLedger({expected_hash: entry})
    budget = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1))

    async def scenario():
        teacher = provider_class(kind)(
            config,
            ledger=ledger,
            environ={},
            budget=budget,
        )
        monkeypatch.setitem(sys.modules, "httpx", None)
        resp = await teacher.complete(MESSAGES)
        assert resp.cached is True
        assert resp.content == "cached"
        assert resp.cost_usd == 0.0
        assert teacher.client is None
        assert budget.requests == 0
        assert budget.spend_usd == 0.0

    asyncio.run(scenario())


def test_provider_repr_never_contains_environment_secret():
    for kind, cls in (
        ("anthropic", AnthropicTeacher),
        ("gemini", GeminiTeacher),
    ):
        env = provider_env(kind)
        teacher = cls(provider_config(kind), environ=env)
        text = repr(teacher)
        assert provider_secret(kind) not in text
        assert provider_config(kind).model in text
        assert kind in text
