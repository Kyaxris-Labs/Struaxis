"""Tests for provider prompt-cache usage passthrough and local cache marking."""

from __future__ import annotations

import asyncio
import copy
from contextlib import asynccontextmanager
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from struaxis.adapters.teacher import (  # noqa: E402
    AnthropicTeacher,
    GeminiTeacher,
    OpenAICompatibleTeacher,
    TeacherBudgetGuard,
    TeacherBudgetPolicy,
    TeacherConfig,
    request_hash,
)

OPENAI_SECRET = "sk-openai-cache-secret"
ANTHROPIC_SECRET = "sk-anthropic-cache-secret"
GEMINI_SECRET = "gm-gemini-cache-secret"
MESSAGES = [{"role": "user", "content": "hello"}]


@asynccontextmanager
async def make_client(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        await client.aclose()


class FakeLedger:
    def __init__(self, entries: dict[str, Any] | None = None) -> None:
        self.entries = copy.deepcopy(entries) if entries is not None else {}
        self.puts: list[dict[str, Any]] = []
        self.usage: list[dict[str, Any]] = []

    def get_llm_response(self, request_hash_value: str) -> Any:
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


def test_openai_prompt_cache_tokens_are_passed_through_to_usage_and_ledger():
    async def scenario():
        ledger = FakeLedger()
        config = TeacherConfig(
            model="gpt-test",
            base_url="https://openai.test/v1",
            provider="openai-compatible",
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "model": "gpt-returned",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 500,
                        "total_tokens": 1500,
                        "prompt_tokens_details": {"cached_tokens": 300},
                    },
                },
            )

        async with make_client(handler) as client:
            teacher = OpenAICompatibleTeacher(
                config,
                ledger=ledger,
                run_id="run-cache",
                client=client,
                environ={"OPENAI_API_KEY": OPENAI_SECRET},
            )
            resp = await teacher.complete(MESSAGES)

        expected_usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "total_tokens": 1500,
            "cached_tokens": 300,
        }
        assert resp.usage == expected_usage
        assert resp.cached_tokens == 300
        assert resp.cache_creation_tokens is None
        assert resp.cached is False
        assert resp.cost_usd == pytest.approx(0.004)
        assert ledger.puts[0]["usage"] == expected_usage
        assert ledger.puts[0]["response"]["usage"] == expected_usage
        recorded = ledger.usage[0]
        assert recorded["prompt_tokens"] == 1000
        assert recorded["completion_tokens"] == 500
        assert recorded["cost_usd"] == pytest.approx(0.004)
        assert recorded["metadata"] == {
            "request_hash": resp.request_hash,
            "cached_tokens": 300,
        }

    asyncio.run(scenario())


def test_anthropic_prompt_cache_tokens_and_cost_creation_are_passed_through():
    async def scenario():
        ledger = FakeLedger()
        config = TeacherConfig(
            model="claude-test",
            base_url="https://anthropic.test/v1",
            api_key_env="ANTHROPIC_API_KEY",
            provider="anthropic",
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "model": "claude-returned",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 1000,
                        "output_tokens": 500,
                        "cache_read_input_tokens": 200,
                        "cache_creation_input_tokens": 50,
                    },
                },
            )

        async with make_client(handler) as client:
            teacher = AnthropicTeacher(
                config,
                ledger=ledger,
                run_id="run-anthropic-cache",
                client=client,
                environ={"ANTHROPIC_API_KEY": ANTHROPIC_SECRET},
            )
            resp = await teacher.complete(MESSAGES)

        expected_usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "total_tokens": 1500,
            "cached_tokens": 200,
            "cache_creation_tokens": 50,
        }
        assert resp.usage == expected_usage
        assert resp.cached_tokens == 200
        assert resp.cache_creation_tokens == 50
        assert resp.cached is False
        assert ledger.puts[0]["usage"] == expected_usage
        assert ledger.usage[0]["metadata"] == {
            "request_hash": resp.request_hash,
            "cached_tokens": 200,
            "cache_creation_tokens": 50,
        }

    asyncio.run(scenario())


def test_gemini_cached_content_tokens_are_passed_through():
    async def scenario():
        ledger = FakeLedger()
        config = TeacherConfig(
            model="gemini-test",
            base_url="https://gemini.test/v1beta",
            api_key_env="GEMINI_API_KEY",
            provider="gemini",
            input_cost_per_million=2.0,
            output_cost_per_million=4.0,
        )

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "ok"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1000,
                        "candidatesTokenCount": 500,
                        "totalTokenCount": 1500,
                        "cachedContentTokenCount": 400,
                    },
                    "modelVersion": "gemini-returned",
                },
            )

        async with make_client(handler) as client:
            teacher = GeminiTeacher(
                config,
                ledger=ledger,
                run_id="run-gemini-cache",
                client=client,
                environ={"GEMINI_API_KEY": GEMINI_SECRET},
            )
            resp = await teacher.complete(MESSAGES)

        expected_usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "total_tokens": 1500,
            "cached_tokens": 400,
        }
        assert resp.usage == expected_usage
        assert resp.cached_tokens == 400
        assert resp.cache_creation_tokens is None
        assert ledger.puts[0]["usage"] == expected_usage
        assert ledger.usage[0]["metadata"] == {
            "request_hash": resp.request_hash,
            "cached_tokens": 400,
        }

    asyncio.run(scenario())


def test_local_cache_hit_stays_marked_cached_and_does_not_consume_budget():
    config = TeacherConfig(model="gpt-test")
    expected_hash = request_hash(
        MESSAGES, {}, model=config.model, base_url=config.base_url
    )
    cached_usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "cached_tokens": 300,
    }
    ledger = FakeLedger(
        {
            expected_hash: {
                "provider": config.provider,
                "model": "cached-model",
                "response": {"content": "from cache", "usage": cached_usage},
                "usage": cached_usage,
                "cost_usd": 0.99,
            }
        }
    )
    budget = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1))

    async def scenario():
        def handler(request):
            raise AssertionError("HTTP must not be called for a local cache hit")

        async with make_client(handler) as client:
            teacher = OpenAICompatibleTeacher(
                config,
                ledger=ledger,
                run_id="run-hit",
                client=client,
                environ={},
                budget=budget,
            )
            resp = await teacher.complete(MESSAGES)

        assert resp.cached is True
        assert resp.cached_tokens == 300
        assert resp.usage == cached_usage
        assert resp.cost_usd == 0.0
        assert budget.requests == 0
        assert budget.spend_usd == 0.0
        assert budget.total_tokens == 0
        recorded = ledger.usage[0]
        assert recorded["cached"] is True
        assert recorded["prompt_tokens"] == 0
        assert recorded["completion_tokens"] == 0
        assert recorded["cost_usd"] == 0.0
        assert recorded["metadata"]["cached_tokens"] == 300

    asyncio.run(scenario())


def test_local_cache_hit_normalizes_legacy_provider_cache_usage_keys():
    config = TeacherConfig(model="gpt-test")
    expected_hash = request_hash(
        MESSAGES, {}, model=config.model, base_url=config.base_url
    )
    legacy_usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 2,
    }
    ledger = FakeLedger(
        {
            expected_hash: {
                "provider": config.provider,
                "model": "cached-model",
                "response": {"content": "legacy", "usage": legacy_usage},
                "usage": legacy_usage,
                "cost_usd": 0.5,
            }
        }
    )

    async def scenario():
        def handler(request):
            raise AssertionError("HTTP must not be called")

        async with make_client(handler) as client:
            teacher = OpenAICompatibleTeacher(config, ledger=ledger, client=client, environ={})
            resp = await teacher.complete(MESSAGES)

        assert resp.cached is True
        assert resp.usage == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cached_tokens": 4,
            "cache_creation_tokens": 2,
        }
        assert resp.cached_tokens == 4
        assert resp.cache_creation_tokens == 2

    asyncio.run(scenario())


def test_invalid_optional_cache_fields_are_ignored():
    async def scenario():
        def handler(request):
            return httpx.Response(
                200,
                json={
                    "model": "gpt-returned",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 2,
                        "total_tokens": 6,
                        "prompt_tokens_details": {"cached_tokens": -3},
                    },
                },
            )

        config = TeacherConfig(model="gpt-test")
        async with make_client(handler) as client:
            teacher = OpenAICompatibleTeacher(
                config,
                client=client,
                environ={"OPENAI_API_KEY": OPENAI_SECRET},
            )
            resp = await teacher.complete(MESSAGES)

        assert resp.usage == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        assert resp.cached_tokens is None
        assert resp.cache_creation_tokens is None

    asyncio.run(scenario())
