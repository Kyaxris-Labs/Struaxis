"""Local, provider-agnostic budget guardrails for teacher model requests."""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from struaxis.adapters.teacher.openai_compatible import TeacherConfigError, TeacherError

_UNSET = object()


def _valid_non_negative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _valid_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _valid_non_negative_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _validate_non_negative_number(value: Any, name: str) -> float:
    if not _valid_non_negative_number(value):
        raise TeacherConfigError(f"{name} must be a non-negative finite number")
    return float(value)


def _validate_non_negative_int(value: Any, name: str) -> int:
    if not _valid_non_negative_int(value):
        raise TeacherConfigError(f"{name} must be an integer >= 0")
    return int(value)


@dataclass(frozen=True)
class TeacherBudgetPolicy:
    """Spend, request and token caps enforced by :class:`TeacherBudgetGuard`.

    All caps are optional. ``max_spend_usd`` must be a finite non-negative
    number; the remaining caps must be positive integers. Booleans are rejected
    because they are integer subclasses in Python.
    """

    max_spend_usd: float | None = None
    max_requests: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.max_spend_usd is not None and not _valid_non_negative_number(self.max_spend_usd):
            raise TeacherConfigError(
                "max_spend_usd must be a non-negative finite number or None"
            )
        for name in (
            "max_requests",
            "max_input_tokens",
            "max_output_tokens",
            "max_total_tokens",
        ):
            value = getattr(self, name)
            if value is not None and not _valid_positive_int(value):
                raise TeacherConfigError(f"{name} must be a positive integer (>= 1) or None")


@dataclass(frozen=True)
class TeacherBudgetDecision:
    """Result of a teacher budget preflight with all denial reasons preserved.

    ``spend_usd``, ``requests``, ``input_tokens``, ``output_tokens`` and
    ``total_tokens`` are the current recorded counters before the proposed
    request. ``estimated_cost_usd`` is the caller-provided estimate for that
    request, or ``None`` when no cost estimate was supplied.
    """

    allowed: bool
    reasons: tuple[str, ...] = ()
    spend_usd: float = 0.0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None


class TeacherBudgetError(TeacherError):
    """A teacher budget guardrail denied a request before it was sent."""

    def __init__(
        self,
        message: str,
        *,
        decision: TeacherBudgetDecision | None = None,
    ) -> None:
        self.decision = decision
        super().__init__(message)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(message={str(self)!r}, "
            f"decision={self.decision!r})"
        )


class TeacherBudgetGuard:
    """Thread-safe local preflight and accounting guard for teacher calls.

    The guard never contacts a provider or performs I/O. Callers preflight
    before making a request and record actual usage afterwards. If a hard
    ``max_spend_usd`` cap is configured, preflight requires a known
    ``estimated_cost_usd`` and denies safely when the cost is unknown.
    """

    def __init__(
        self,
        policy: TeacherBudgetPolicy,
        *,
        input_cost_per_million: float | None = None,
        output_cost_per_million: float | None = None,
        spend_usd: float = 0.0,
        requests: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int | None = None,
        initial_spend_usd: float | None = None,
        initial_requests: int | None = None,
        initial_input_tokens: int | None = None,
        initial_output_tokens: int | None = None,
        initial_total_tokens: int | None = None,
    ) -> None:
        if not isinstance(policy, TeacherBudgetPolicy):
            raise TeacherConfigError("policy must be a TeacherBudgetPolicy instance")
        self.policy = policy
        if input_cost_per_million is not None:
            self.input_cost_per_million: float | None = _validate_non_negative_number(
                input_cost_per_million, "input_cost_per_million"
            )
        else:
            self.input_cost_per_million = None
        if output_cost_per_million is not None:
            self.output_cost_per_million: float | None = _validate_non_negative_number(
                output_cost_per_million, "output_cost_per_million"
            )
        else:
            self.output_cost_per_million = None

        if initial_spend_usd is not None:
            spend_usd = initial_spend_usd
        if initial_requests is not None:
            requests = initial_requests
        if initial_input_tokens is not None:
            input_tokens = initial_input_tokens
        if initial_output_tokens is not None:
            output_tokens = initial_output_tokens
        if initial_total_tokens is not None:
            total_tokens = initial_total_tokens

        self._lock = threading.Lock()
        self._spend_usd = _validate_non_negative_number(spend_usd, "spend_usd")
        self._requests = _validate_non_negative_int(requests, "requests")
        self._input_tokens = _validate_non_negative_int(input_tokens, "input_tokens")
        self._output_tokens = _validate_non_negative_int(output_tokens, "output_tokens")
        if total_tokens is None:
            self._total_tokens = self._input_tokens + self._output_tokens
        else:
            self._total_tokens = _validate_non_negative_int(total_tokens, "total_tokens")

    @property
    def spend_usd(self) -> float:
        with self._lock:
            return self._spend_usd

    @property
    def requests(self) -> int:
        with self._lock:
            return self._requests

    @property
    def input_tokens(self) -> int:
        with self._lock:
            return self._input_tokens

    @property
    def output_tokens(self) -> int:
        with self._lock:
            return self._output_tokens

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self._total_tokens

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent copy of the accumulated counters."""

        with self._lock:
            return {
                "spend_usd": self._spend_usd,
                "requests": self._requests,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._total_tokens,
            }

    def reset(self) -> None:
        """Reset all counters to zero without changing policy or pricing."""

        with self._lock:
            self._spend_usd = 0.0
            self._requests = 0
            self._input_tokens = 0
            self._output_tokens = 0
            self._total_tokens = 0

    def _validate_preflight_args(
        self,
        *,
        estimated_cost_usd: Any,
        requests: Any,
        prompt_tokens: Any,
        completion_tokens: Any,
    ) -> tuple[float | None, int, int, int]:
        if estimated_cost_usd is not None:
            if not _valid_non_negative_number(estimated_cost_usd):
                raise TeacherConfigError(
                    "estimated_cost_usd must be a non-negative finite number or None"
                )
            estimated = float(estimated_cost_usd)
        else:
            estimated = None
        request_count = _validate_non_negative_int(requests, "requests")
        prompt = _validate_non_negative_int(prompt_tokens, "prompt_tokens")
        completion = _validate_non_negative_int(completion_tokens, "completion_tokens")
        return estimated, request_count, prompt, completion

    def preflight(
        self,
        estimated_cost_usd: float | None = None,
        requests: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> TeacherBudgetDecision:
        """Evaluate a proposed request against all configured caps without mutating state."""

        estimated, new_requests, prompt, completion = self._validate_preflight_args(
            estimated_cost_usd=estimated_cost_usd,
            requests=requests,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        policy = self.policy
        with self._lock:
            spend = self._spend_usd
            request_count = self._requests
            input_count = self._input_tokens
            output_count = self._output_tokens
            total_count = self._total_tokens

        reasons: list[str] = []
        if policy.max_spend_usd is not None:
            if estimated is None:
                reasons.append(
                    "Estimated cost is unknown; cannot verify "
                    f"max_spend_usd budget ${policy.max_spend_usd:.6f}"
                )
            else:
                projected_spend = spend + estimated
                if projected_spend > policy.max_spend_usd:
                    reasons.append(
                        f"Projected spend ${projected_spend:.6f} exceeds "
                        f"max_spend_usd budget ${policy.max_spend_usd:.6f}"
                    )
        if policy.max_requests is not None:
            projected_requests = request_count + new_requests
            if projected_requests > policy.max_requests:
                reasons.append(
                    f"Projected requests {projected_requests} exceeds "
                    f"max_requests {policy.max_requests}"
                )
        projected_input = input_count + prompt
        projected_output = output_count + completion
        projected_total = total_count + prompt + completion
        if policy.max_input_tokens is not None and projected_input > policy.max_input_tokens:
            reasons.append(
                f"Projected input tokens {projected_input} exceeds "
                f"max_input_tokens {policy.max_input_tokens}"
            )
        if policy.max_output_tokens is not None and projected_output > policy.max_output_tokens:
            reasons.append(
                f"Projected output tokens {projected_output} exceeds "
                f"max_output_tokens {policy.max_output_tokens}"
            )
        if policy.max_total_tokens is not None and projected_total > policy.max_total_tokens:
            reasons.append(
                f"Projected total tokens {projected_total} exceeds "
                f"max_total_tokens {policy.max_total_tokens}"
            )
        return TeacherBudgetDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            spend_usd=spend,
            requests=request_count,
            input_tokens=input_count,
            output_tokens=output_count,
            total_tokens=total_count,
            estimated_cost_usd=estimated,
        )

    def require_preflight(
        self,
        estimated_cost_usd: float | None = None,
        requests: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> TeacherBudgetDecision:
        """Like :meth:`preflight` but raise ``TeacherBudgetError`` when denied."""

        decision = self.preflight(
            estimated_cost_usd=estimated_cost_usd,
            requests=requests,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        if not decision.allowed:
            message = "; ".join(decision.reasons) or "Teacher budget denied the request"
            raise TeacherBudgetError(message, decision=decision)
        return decision

    def _validate_record_args(
        self,
        *,
        requests: Any,
        prompt_tokens: Any,
        completion_tokens: Any,
        cost_usd: Any,
    ) -> tuple[int, int, int, float]:
        return (
            _validate_non_negative_int(requests, "requests"),
            _validate_non_negative_int(prompt_tokens, "prompt_tokens"),
            _validate_non_negative_int(completion_tokens, "completion_tokens"),
            _validate_non_negative_number(cost_usd, "cost_usd"),
        )

    def record(
        self,
        requests: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Atomically add one or more completed requests to the counters."""

        new_requests, prompt, completion, cost = self._validate_record_args(
            requests=requests,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )
        with self._lock:
            self._spend_usd += cost
            self._requests += new_requests
            self._input_tokens += prompt
            self._output_tokens += completion
            self._total_tokens += prompt + completion

    @staticmethod
    def _usage_token(usage: Any, keys: tuple[str, ...]) -> int:
        raw: Any = None
        found = False
        for key in keys:
            if isinstance(usage, Mapping):
                if key in usage:
                    raw = usage.get(key)
                    found = True
                    break
            elif hasattr(usage, key):
                raw = getattr(usage, key)
                found = True
                break
        if not found:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            return 0
        return raw

    def _cost_for_tokens(self, prompt_tokens: int, completion_tokens: int) -> float:
        input_price = self.input_cost_per_million
        output_price = self.output_cost_per_million
        if input_price is None or output_price is None:
            return 0.0
        return (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000

    def record_response(
        self,
        usage_or_response: Any = _UNSET,
        *,
        usage: Any = _UNSET,
        response: Any = _UNSET,
        cost_usd: float | None = None,
    ) -> None:
        """Record a response or usage mapping, including tokens and cost when available."""

        if response is not _UNSET:
            if usage_or_response is not _UNSET or usage is not _UNSET:
                raise TeacherConfigError(
                    "record_response accepts either a positional usage/response object or "
                    "one keyword ('usage' or 'response'), not both"
                )
            usage_or_response = response
        elif usage is not _UNSET:
            if usage_or_response is not _UNSET:
                raise TeacherConfigError(
                    "record_response accepts either a positional usage/response object or "
                    "one keyword ('usage' or 'response'), not both"
                )
            usage_or_response = usage
        if usage_or_response is _UNSET:
            raise TeacherConfigError("record_response requires a usage mapping or response")
        usage_obj = usage_or_response
        response_cost: Any = _UNSET
        if isinstance(usage_obj, Mapping):
            if "usage" in usage_obj:
                usage = usage_obj.get("usage")
                if "cost_usd" in usage_obj:
                    response_cost = usage_obj.get("cost_usd")
            else:
                usage = usage_obj
                if "cost_usd" in usage_obj:
                    response_cost = usage_obj.get("cost_usd")
        else:
            usage = getattr(usage_obj, "usage", None)
            if usage is None and hasattr(usage_obj, "prompt_tokens"):
                usage = usage_obj
            if hasattr(usage_obj, "cost_usd"):
                response_cost = usage_obj.cost_usd

        if usage is None:
            usage = {}
        prompt = self._usage_token(usage, ("prompt_tokens", "input_tokens"))
        completion = self._usage_token(usage, ("completion_tokens", "output_tokens"))

        if cost_usd is not None:
            cost = _validate_non_negative_number(cost_usd, "cost_usd")
        elif response_cost is not _UNSET and response_cost is not None:
            cost = _validate_non_negative_number(response_cost, "cost_usd")
        else:
            cost = self._cost_for_tokens(prompt, completion)
        self.record(
            requests=1,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cost_usd=cost,
        )


__all__ = [
    "TeacherBudgetDecision",
    "TeacherBudgetError",
    "TeacherBudgetGuard",
    "TeacherBudgetPolicy",
]
