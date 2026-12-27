"""Tests for the offline teacher budget guard."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import pytest

from struaxis.adapters.teacher import (
    PersistentTeacherBudgetGuard,
    TeacherBudgetDecision,
    TeacherBudgetError,
    TeacherBudgetGuard,
    TeacherBudgetPolicy,
    TeacherConfigError,
    TeacherError,
    TeacherResponse,
)


def test_budget_policy_defaults_are_frozen_and_none():
    policy = TeacherBudgetPolicy()
    assert policy.max_spend_usd is None
    assert policy.max_requests is None
    assert policy.max_input_tokens is None
    assert policy.max_output_tokens is None
    assert policy.max_total_tokens is None

    with pytest.raises(FrozenInstanceError):
        policy.max_requests = 1  # type: ignore[misc]


def test_budget_policy_accepts_valid_limits():
    policy = TeacherBudgetPolicy(
        max_spend_usd=0,
        max_requests=1,
        max_input_tokens=10,
        max_output_tokens=20,
        max_total_tokens=30,
    )
    assert policy.max_spend_usd == 0
    assert policy.max_requests == 1
    assert policy.max_input_tokens == 10
    assert policy.max_output_tokens == 20
    assert policy.max_total_tokens == 30


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("max_spend_usd", -0.01),
        ("max_spend_usd", True),
        ("max_spend_usd", False),
        ("max_spend_usd", float("nan")),
        ("max_spend_usd", float("inf")),
        ("max_spend_usd", "1.0"),
        ("max_requests", 0),
        ("max_requests", -1),
        ("max_requests", True),
        ("max_requests", 1.5),
        ("max_requests", "1"),
        ("max_input_tokens", 0),
        ("max_input_tokens", -1),
        ("max_input_tokens", True),
        ("max_input_tokens", 2.5),
        ("max_output_tokens", 0),
        ("max_output_tokens", -1),
        ("max_output_tokens", False),
        ("max_output_tokens", 2.5),
        ("max_total_tokens", 0),
        ("max_total_tokens", -1),
        ("max_total_tokens", True),
        ("max_total_tokens", 2.5),
    ],
)
def test_budget_policy_rejects_invalid_limits(field_name: str, value: Any):
    with pytest.raises(ValueError, match=field_name):
        TeacherBudgetPolicy(**{field_name: value})


def test_guard_validates_policy_pricing_and_initial_counters():
    policy = TeacherBudgetPolicy()
    with pytest.raises(TeacherConfigError):
        TeacherBudgetGuard(object())  # type: ignore[arg-type]

    for field_name in ("input_cost_per_million", "output_cost_per_million"):
        for bad in (-0.1, True, float("nan"), float("inf"), "1"):
            with pytest.raises(ValueError, match=field_name):
                TeacherBudgetGuard(policy, **{field_name: bad})  # type: ignore[arg-type]

    bad_initials: list[dict[str, Any]] = [
        {"spend_usd": -0.1},
        {"spend_usd": True},
        {"spend_usd": float("nan")},
        {"spend_usd": float("inf")},
        {"requests": -1},
        {"requests": True},
        {"requests": 1.5},
        {"input_tokens": -1},
        {"input_tokens": True},
        {"output_tokens": -1},
        {"output_tokens": True},
    ]
    for kwargs in bad_initials:
        with pytest.raises(ValueError):
            TeacherBudgetGuard(policy, **kwargs)


def test_empty_policy_allows_and_preflight_does_not_mutate_counters():
    guard = TeacherBudgetGuard(TeacherBudgetPolicy())
    decision = guard.preflight(
        estimated_cost_usd=0.25,
        requests=2,
        prompt_tokens=10,
        completion_tokens=5,
    )
    assert isinstance(decision, TeacherBudgetDecision)
    assert decision.allowed is True
    assert decision.reasons == ()
    assert decision.spend_usd == 0.0
    assert decision.requests == 0
    assert decision.input_tokens == 0
    assert decision.output_tokens == 0
    assert decision.total_tokens == 0
    assert decision.estimated_cost_usd == 0.25
    assert guard.snapshot() == {
        "spend_usd": 0.0,
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def test_record_updates_thread_safe_counters_and_reset_clears_them():
    guard = TeacherBudgetGuard(
        TeacherBudgetPolicy(),
        spend_usd=0.5,
        requests=2,
        input_tokens=10,
        output_tokens=4,
    )
    assert guard.spend_usd == 0.5
    assert guard.requests == 2
    assert guard.input_tokens == 10
    assert guard.output_tokens == 4
    assert guard.total_tokens == 14

    guard.record(requests=1, prompt_tokens=3, completion_tokens=2, cost_usd=0.125)
    assert guard.snapshot() == {
        "spend_usd": 0.625,
        "requests": 3,
        "input_tokens": 13,
        "output_tokens": 6,
        "total_tokens": 19,
    }

    def worker(_: int) -> None:
        for _ in range(50):
            guard.record(requests=1, prompt_tokens=2, completion_tokens=1, cost_usd=0.001)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    assert guard.requests == 3 + 400
    assert guard.input_tokens == 13 + 800
    assert guard.output_tokens == 6 + 400
    assert guard.total_tokens == 19 + 1200
    assert guard.spend_usd == pytest.approx(0.625 + 0.4)

    guard.reset()
    assert guard.snapshot() == {
        "spend_usd": 0.0,
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"requests": -1}, "requests"),
        ({"requests": True}, "requests"),
        ({"requests": 1.5}, "requests"),
        ({"prompt_tokens": -1}, "prompt_tokens"),
        ({"prompt_tokens": True}, "prompt_tokens"),
        ({"completion_tokens": -1}, "completion_tokens"),
        ({"completion_tokens": False}, "completion_tokens"),
        ({"cost_usd": -0.1}, "cost_usd"),
        ({"cost_usd": True}, "cost_usd"),
        ({"cost_usd": float("nan")}, "cost_usd"),
        ({"cost_usd": float("inf")}, "cost_usd"),
    ],
)
def test_record_rejects_invalid_arguments(kwargs: dict[str, Any], needle: str):
    guard = TeacherBudgetGuard(TeacherBudgetPolicy())
    with pytest.raises(ValueError, match=needle):
        guard.record(**kwargs)


def test_max_requests_denies_with_require_preflight_and_attaches_decision():
    guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=2))
    guard.record(requests=2)
    decision = guard.preflight()
    assert decision.allowed is False
    assert any("max_requests" in reason for reason in decision.reasons)
    assert decision.requests == 2

    with pytest.raises(TeacherBudgetError) as excinfo:
        guard.require_preflight()
    assert isinstance(excinfo.value, TeacherError)
    assert isinstance(excinfo.value, ValueError) is False
    assert excinfo.value.decision is decision or excinfo.value.decision is not None
    assert excinfo.value.decision.allowed is False
    assert "max_requests" in str(excinfo.value)
    assert guard.requests == 2  # denied preflight did not mutate

    allowed = guard.require_preflight(requests=0)
    assert allowed.allowed is True


def test_token_caps_check_projected_input_output_and_total_tokens():
    guard = TeacherBudgetGuard(
        TeacherBudgetPolicy(
            max_input_tokens=10,
            max_output_tokens=5,
            max_total_tokens=12,
        )
    )
    guard.record(prompt_tokens=8, completion_tokens=3)  # 8 input, 3 output, 11 total

    decision = guard.preflight(prompt_tokens=2, completion_tokens=1)  # 10/4/13 total
    assert decision.allowed is False
    assert any("max_total_tokens" in reason for reason in decision.reasons)
    assert not any("max_input_tokens" in reason for reason in decision.reasons)
    assert not any("max_output_tokens" in reason for reason in decision.reasons)

    input_denied = guard.preflight(prompt_tokens=3, completion_tokens=0)
    assert input_denied.allowed is False
    assert any("max_input_tokens" in r for r in input_denied.reasons)
    assert any("max_total_tokens" in r for r in input_denied.reasons)

    output_denied = guard.preflight(prompt_tokens=0, completion_tokens=3)
    assert output_denied.allowed is False
    assert any("max_output_tokens" in r for r in output_denied.reasons)
    assert any("max_total_tokens" in r for r in output_denied.reasons)

    boundary = guard.preflight(prompt_tokens=0, completion_tokens=1)  # 8/4/12 -> allowed
    assert boundary.allowed is True


def test_spend_cap_allows_boundary_and_denies_excess():
    guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_spend_usd=0.01))
    guard.record(cost_usd=0.004)
    allowed = guard.preflight(estimated_cost_usd=0.006)
    assert allowed.allowed is True
    assert allowed.spend_usd == pytest.approx(0.004)
    assert allowed.estimated_cost_usd == pytest.approx(0.006)

    denied = guard.preflight(estimated_cost_usd=0.0061)
    assert denied.allowed is False
    assert any("max_spend_usd" in reason for reason in denied.reasons)
    assert denied.spend_usd == pytest.approx(0.004)
    with pytest.raises(TeacherBudgetError, match="max_spend_usd"):
        guard.require_preflight(estimated_cost_usd=0.0061)


def test_hard_spend_cap_denies_unknown_cost_safely():
    guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_spend_usd=100.0))
    decision = guard.preflight()
    assert decision.allowed is False
    assert decision.estimated_cost_usd is None
    assert any("cost" in reason.lower() for reason in decision.reasons)
    assert any("max_spend_usd" in reason for reason in decision.reasons)
    with pytest.raises(TeacherBudgetError) as excinfo:
        guard.require_preflight()
    assert "cost" in str(excinfo.value).lower()

    # Without a spend cap, an unknown estimate is fine.
    unlimited = TeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1))
    assert unlimited.preflight().allowed is True


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"estimated_cost_usd": -0.01}, "estimated_cost_usd"),
        ({"estimated_cost_usd": True}, "estimated_cost_usd"),
        ({"estimated_cost_usd": float("nan")}, "estimated_cost_usd"),
        ({"estimated_cost_usd": float("inf")}, "estimated_cost_usd"),
        ({"requests": -1}, "requests"),
        ({"requests": True}, "requests"),
        ({"requests": 1.5}, "requests"),
        ({"prompt_tokens": -1}, "prompt_tokens"),
        ({"prompt_tokens": True}, "prompt_tokens"),
        ({"completion_tokens": -1}, "completion_tokens"),
        ({"completion_tokens": True}, "completion_tokens"),
    ],
)
def test_preflight_rejects_invalid_arguments(kwargs: dict[str, Any], needle: str):
    guard = TeacherBudgetGuard(TeacherBudgetPolicy())
    with pytest.raises(ValueError, match=needle):
        guard.preflight(**kwargs)


def test_record_response_reads_teacher_response_object_and_usage_mapping():
    policy = TeacherBudgetPolicy()
    guard = TeacherBudgetGuard(policy)
    response = TeacherResponse(
        request_id="r1",
        content="ok",
        model="m",
        usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        cost_usd=0.003,
        request_hash="h",
    )
    guard.record_response(response)
    assert guard.requests == 1
    assert guard.input_tokens == 100
    assert guard.output_tokens == 50
    assert guard.total_tokens == 150
    assert guard.spend_usd == pytest.approx(0.003)

    priced = TeacherBudgetGuard(
        policy,
        input_cost_per_million=2.0,
        output_cost_per_million=4.0,
    )
    priced.record_response({"prompt_tokens": 1000, "completion_tokens": 500})
    assert priced.requests == 1
    assert priced.spend_usd == pytest.approx(0.004)

    anthropic_style = TeacherBudgetGuard(
        policy,
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )
    anthropic_style.record_response({"input_tokens": 100, "output_tokens": 50})
    assert anthropic_style.input_tokens == 100
    assert anthropic_style.output_tokens == 50
    assert anthropic_style.total_tokens == 150
    assert anthropic_style.spend_usd == pytest.approx(0.0002)


def test_record_response_prefers_explicit_or_response_cost_and_supports_nested_usage():
    guard = TeacherBudgetGuard(
        TeacherBudgetPolicy(),
        input_cost_per_million=100.0,
        output_cost_per_million=100.0,
    )
    guard.record_response(
        SimpleNamespace(
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            cost_usd=0.042,
        )
    )
    assert guard.spend_usd == pytest.approx(0.042)
    assert guard.input_tokens == 10

    guard.record_response(
        {"usage": {"prompt_tokens": 10, "completion_tokens": 5}, "cost_usd": 0.0},
        cost_usd=0.007,
    )
    assert guard.spend_usd == pytest.approx(0.049)
    assert guard.requests == 2

    # Mapping with no cost computes from guard pricing.
    guard.record_response({"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    assert guard.spend_usd == pytest.approx(0.049 + 0.0002)


def test_guard_has_no_network_or_provider_dependency():
    # The guard is purely local and must work with httpx unavailable.
    import inspect

    from struaxis.adapters.teacher import budget

    source = inspect.getsource(budget)
    assert "httpx" not in source
    assert not any(
        name in source for name in ("OpenAICompatibleTeacher", "AnthropicTeacher", "GeminiTeacher")
    )
    guard = TeacherBudgetGuard(TeacherBudgetPolicy(max_spend_usd=1.0))
    decision = guard.preflight(estimated_cost_usd=0.5)
    assert decision.allowed is True
    assert not math.isnan(decision.spend_usd)


def test_budget_decision_defaults_and_repr():
    decision = TeacherBudgetDecision(allowed=True)
    assert decision.reasons == ()
    assert decision.spend_usd == 0.0
    assert decision.requests == 0
    assert decision.input_tokens == 0
    assert decision.output_tokens == 0
    assert decision.total_tokens == 0
    assert decision.estimated_cost_usd is None
    assert "TeacherBudgetDecision" in repr(decision)


class _UsageLedger:
    """Minimal ledger double supporting record_usage/list_usage."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record_usage(
        self,
        run_id: str | None,
        *,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        cached: bool = False,
        **_: Any,
    ) -> None:
        self.rows.append(
            {
                "run_id": run_id,
                "provider": provider,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
                "cached": cached,
            }
        )

    def list_usage(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is None:
            return list(self.rows)
        return [row for row in self.rows if row["run_id"] == run_id]


class _SumOnlyLedger:
    def __init__(self, summary: dict[str, Any]) -> None:
        self.summary = summary
        self.calls: list[str | None] = []

    def sum_usage(self, run_id: str | None = None) -> dict[str, Any]:
        self.calls.append(run_id)
        return dict(self.summary)


def test_persistent_budget_guard_seeds_from_ledger_filters_and_denies(tmp_path):
    from struaxis.ledger import Ledger

    ledger = Ledger(tmp_path / "ledger.sqlite")
    try:
        ledger.create_run("run-1", "pipe")
        ledger.create_run("run-2", "pipe")
        ledger.record_usage(
            "run-1",
            provider="openai",
            model="gpt-a",
            prompt_tokens=100,
            completion_tokens=50,
            cost_usd=0.004,
        )
        # Cached local response rows never consume budget, even if they carry tokens.
        ledger.record_usage(
            "run-1",
            provider="openai",
            model="gpt-a",
            prompt_tokens=999,
            completion_tokens=999,
            cost_usd=5.0,
            cached=True,
        )
        ledger.record_usage(
            "run-2",
            provider="anthropic",
            model="claude-b",
            prompt_tokens=200,
            completion_tokens=100,
            cost_usd=0.01,
        )

        guard = PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(
                max_requests=1,
                max_input_tokens=100,
                max_output_tokens=50,
                max_total_tokens=150,
            ),
            ledger=ledger,
            run_id="run-1",
        )
        assert guard.snapshot() == {
            "spend_usd": pytest.approx(0.004),
            "requests": 1,
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }
        decision = guard.preflight()
        assert decision.allowed is False
        assert any("max_requests" in reason for reason in decision.reasons)
        with pytest.raises(TeacherBudgetError):
            guard.require_preflight()

        all_runs = PersistentTeacherBudgetGuard(TeacherBudgetPolicy(), ledger=ledger)
        assert all_runs.snapshot() == {
            "spend_usd": pytest.approx(0.014),
            "requests": 2,
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450,
        }

        filtered = PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(max_requests=2),
            ledger=ledger,
            provider="anthropic",
            model="claude-b",
        )
        assert filtered.snapshot() == {
            "spend_usd": pytest.approx(0.01),
            "requests": 1,
            "input_tokens": 200,
            "output_tokens": 100,
            "total_tokens": 300,
        }
        assert filtered.preflight(requests=1).allowed is True
        assert filtered.preflight(requests=2).allowed is False

        by_run = PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(max_requests=2), ledger=ledger, run_id="run-2"
        )
        assert by_run.requests == 1
        assert by_run.input_tokens == 200
        ledger.record_usage(
            "run-2",
            provider="anthropic",
            model="claude-b",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.002,
        )
        assert by_run.requests == 1  # no automatic ledger polling
        refreshed = by_run.refresh_from_ledger()
        assert refreshed["requests"] == 2
        assert refreshed["input_tokens"] == 201
        assert refreshed["output_tokens"] == 101
        assert refreshed["total_tokens"] == 302
        assert refreshed["spend_usd"] == pytest.approx(0.012)

        no_match = PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(), ledger=ledger, provider="missing"
        )
        assert no_match.snapshot()["requests"] == 0

        spend_guard = PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(max_spend_usd=0.004),
            ledger=ledger,
            provider="openai",
            model="gpt-a",
        )
        assert spend_guard.preflight(estimated_cost_usd=0.0).allowed is True
        assert spend_guard.preflight(estimated_cost_usd=0.001).allowed is False
        with pytest.raises(TeacherBudgetError, match="max_spend_usd"):
            spend_guard.require_preflight(estimated_cost_usd=0.001)
    finally:
        ledger.close()


def test_persistent_budget_guard_does_not_double_count_shared_teacher_ledger():
    from struaxis.adapters.teacher import (
        LedgerTeacherBudgetGuard,
        PersistentTeacherBudgetGuard,
    )

    assert LedgerTeacherBudgetGuard is PersistentTeacherBudgetGuard
    ledger = _UsageLedger()
    policy = TeacherBudgetPolicy(max_requests=5)
    guard = PersistentTeacherBudgetGuard(policy, ledger=ledger)
    response = TeacherResponse(
        request_id="r1",
        content="ok",
        model="m",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        cost_usd=0.002,
        request_hash="h",
    )
    # Simulate a teacher client recording locally and persisting to the same ledger.
    guard.record_response(response)
    ledger.record_usage(
        "run-1",
        provider="openai",
        model="m",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.002,
    )
    assert guard.snapshot() == {
        "spend_usd": pytest.approx(0.002),
        "requests": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }
    # Explicit refresh is a replace, so it stays consistent rather than doubling.
    refreshed = guard.refresh_from_ledger()
    assert refreshed == guard.snapshot()
    assert guard.requests == 1
    assert guard.total_tokens == 15

    second_process_guard = PersistentTeacherBudgetGuard(policy, ledger=ledger)
    assert second_process_guard.requests == 1
    assert second_process_guard.spend_usd == pytest.approx(0.002)


def test_persistent_budget_guard_sum_only_fallback_local_mode_and_validation():
    ledger = _SumOnlyLedger(
        {
            "prompt_tokens": 40,
            "completion_tokens": 10,
            "total_tokens": 50,
            "cost_usd": 0.25,
            "calls": 3,
            "cache_hits": 1,
        }
    )
    guard = PersistentTeacherBudgetGuard(
        TeacherBudgetPolicy(max_requests=2), ledger=ledger, run_id="r1"
    )
    assert guard.snapshot() == {
        "spend_usd": pytest.approx(0.25),
        "requests": 2,
        "input_tokens": 40,
        "output_tokens": 10,
        "total_tokens": 50,
    }
    assert ledger.calls == ["r1"]
    with pytest.raises(TeacherBudgetError, match="max_requests"):
        guard.require_preflight()
    with pytest.raises(TeacherConfigError, match="list_usage"):
        PersistentTeacherBudgetGuard(
            TeacherBudgetPolicy(), ledger=ledger, provider="openai"
        )

    local = PersistentTeacherBudgetGuard(TeacherBudgetPolicy(max_requests=1))
    assert local.ledger is None
    local.record(requests=1, prompt_tokens=2, completion_tokens=1, cost_usd=0.01)
    assert local.requests == 1
    with pytest.raises(TeacherBudgetError):
        local.require_preflight()

    with pytest.raises(TeacherConfigError):
        PersistentTeacherBudgetGuard(TeacherBudgetPolicy(), ledger=object())
    for kwargs in ({"run_id": ""}, {"provider": "  "}, {"model": 5}):
        with pytest.raises(TeacherConfigError):
            PersistentTeacherBudgetGuard(TeacherBudgetPolicy(), **kwargs)  # type: ignore[arg-type]

    class BadLedger:
        def list_usage(self, run_id: str | None = None) -> list[dict[str, Any]]:
            return [{"prompt_tokens": -1}]

    with pytest.raises(TeacherConfigError):
        PersistentTeacherBudgetGuard(TeacherBudgetPolicy(), ledger=BadLedger())

    class BadSumLedger:
        def sum_usage(self, run_id: str | None = None) -> dict[str, Any]:
            return {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": "bad"}

    with pytest.raises(TeacherConfigError):
        PersistentTeacherBudgetGuard(TeacherBudgetPolicy(), ledger=BadSumLedger())
