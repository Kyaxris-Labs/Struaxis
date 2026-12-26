"""Credit, hourly-cost, and runtime budget guardrails for Vast.ai jobs."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from struaxis.core.errors import StruaxisError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BudgetPolicy:
    """Credit and spend limits enforced before and during Vast.ai jobs."""

    min_credit_usd: float = 5.0
    max_hourly_usd: float = 2.0
    max_runtime_hours: float = 6.0
    max_total_usd: float | None = None

    def __post_init__(self) -> None:
        for name in ("min_credit_usd", "max_hourly_usd", "max_runtime_hours", "max_total_usd"):
            value = getattr(self, name)
            if value is None:
                if name == "max_total_usd":
                    continue
                raise ValueError(f"{name} must be a finite non-negative number")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite non-negative number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class GuardDecision:
    """Result of a guardrail evaluation with all denial reasons preserved."""

    allowed: bool
    reasons: tuple[str, ...] = ()
    credit_usd: float | None = None
    hourly_cost_usd: float | None = None
    estimated_max_cost_usd: float | None = None


class VastGuardError(StruaxisError):
    """A Vast.ai credit, runtime, or spend guardrail rejected an operation."""


class VastCreditError(VastGuardError):
    """Preflight or runtime guardrails denied a Vast.ai operation."""

    def __init__(self, message: str, *, decision: GuardDecision | None = None) -> None:
        super().__init__(message)
        self.decision = decision


_DEFAULT_POLICY = BudgetPolicy()


class VastCreditGuard:
    """Enforce credit and budget policy around a Vast.ai lifecycle client.

    Preflight checks always run before starting an instance; a denied preflight
    never mutates instance state. Runtime checks are local and stop the instance
    only when a configured limit is exceeded.
    """

    def __init__(
        self,
        client: Any,
        policy: BudgetPolicy = _DEFAULT_POLICY,
        *,
        ledger: Any = None,
    ) -> None:
        self.client = client
        self.policy = policy
        self.ledger = ledger

    def _evaluate_credit(self) -> tuple[float | None, list[str]]:
        get_credit = getattr(self.client, "get_credit", None)
        if callable(get_credit):
            raw_credit = get_credit()
        else:
            account = self.client.account()
            raw_credit = getattr(account, "credit", None)
        if raw_credit is None or isinstance(raw_credit, bool):
            return None, ["Vast.ai account credit is unavailable or invalid"]
        try:
            credit = float(raw_credit)
        except (TypeError, ValueError):
            return None, ["Vast.ai account credit is unavailable or invalid"]
        if not math.isfinite(credit):
            return None, ["Vast.ai account credit is unavailable or invalid"]
        reasons: list[str] = []
        if credit < self.policy.min_credit_usd:
            reasons.append(
                f"Vast.ai credit ${credit:.4f} is below minimum required credit "
                f"${self.policy.min_credit_usd:.2f}"
            )
        return credit, reasons

    def _evaluate_hourly_cost(
        self,
        *,
        instance_id: int | None,
        hourly_cost: float | None,
    ) -> tuple[float | None, list[str]]:
        if hourly_cost is None and instance_id is None:
            return None, []
        raw_cost: Any = hourly_cost
        if raw_cost is None and instance_id is not None:
            instance = self.client.get_instance(instance_id)
            raw_cost = getattr(instance, "hourly_cost", None)
        if raw_cost is None or isinstance(raw_cost, bool):
            return None, ["Hourly cost is unavailable; cannot verify the Vast.ai budget"]
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError):
            return None, ["Hourly cost is invalid; cannot verify the Vast.ai budget"]
        if not math.isfinite(cost):
            return None, ["Hourly cost is invalid; cannot verify the Vast.ai budget"]
        reasons: list[str] = []
        if cost < 0:
            reasons.append("Hourly cost must be non-negative")
        elif cost > self.policy.max_hourly_usd:
            reasons.append(
                f"Hourly cost ${cost:.4f}/h exceeds maximum ${self.policy.max_hourly_usd:.2f}/h"
            )
        return cost, reasons

    def preflight(
        self,
        *,
        instance_id: int | None = None,
        hourly_cost: float | None = None,
    ) -> GuardDecision:
        """Check credit and budget before starting or selecting an instance.

        This method only reads state; it never starts, stops, or mutates an
        instance. API and configuration errors propagate to the caller.
        """

        credit, credit_reasons = self._evaluate_credit()
        cost, cost_reasons = self._evaluate_hourly_cost(
            instance_id=instance_id, hourly_cost=hourly_cost
        )
        reasons = [*credit_reasons, *cost_reasons]
        estimated: float | None = None
        if cost is not None and cost >= 0:
            estimated = cost * self.policy.max_runtime_hours
            if self.policy.max_total_usd is not None and estimated > self.policy.max_total_usd:
                reasons.append(
                    f"Estimated maximum cost ${estimated:.4f} exceeds total budget "
                    f"${self.policy.max_total_usd:.2f}"
                )
        return GuardDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            credit_usd=credit,
            hourly_cost_usd=cost,
            estimated_max_cost_usd=estimated,
        )

    def require_preflight(
        self,
        *,
        instance_id: int | None = None,
        hourly_cost: float | None = None,
    ) -> GuardDecision:
        """Like :meth:`preflight` but raise ``VastCreditError`` when denied."""

        decision = self.preflight(instance_id=instance_id, hourly_cost=hourly_cost)
        if not decision.allowed:
            message = "; ".join(decision.reasons) or "Vast.ai preflight check denied the operation"
            raise VastCreditError(message, decision=decision)
        return decision

    def _record_active(self, instance_id: Any) -> None:
        if self.ledger is None:
            return
        upsert = getattr(self.ledger, "upsert_lease", None)
        if callable(upsert):
            upsert(
                f"vast:{instance_id}",
                provider="vast",
                instance_id=str(instance_id),
                status="active",
            )

    def _record_stopped(self, instance_id: Any) -> None:
        if self.ledger is None:
            return
        release = getattr(self.ledger, "release_lease", None)
        if callable(release):
            release(f"vast:{instance_id}", status="stopped")

    def safe_start(
        self,
        instance_id: int,
        *,
        hourly_cost: float | None = None,
    ) -> GuardDecision:
        """Start an instance only when preflight allows it."""

        decision = self.preflight(instance_id=instance_id, hourly_cost=hourly_cost)
        if not decision.allowed:
            logger.info(
                "vast.start_denied instance_id=%s reasons=%s",
                instance_id,
                "; ".join(decision.reasons),
            )
            return decision
        self.client.start_instance(instance_id)
        self._record_active(instance_id)
        logger.info(
            "vast.start_allowed instance_id=%s hourly_cost_usd=%s estimated_max_cost_usd=%s",
            instance_id,
            decision.hourly_cost_usd,
            decision.estimated_max_cost_usd,
        )
        return decision

    def runtime_check(
        self,
        *,
        elapsed_hours: float,
        hourly_cost: float,
        max_spend_usd: float | None = None,
    ) -> GuardDecision:
        """Evaluate runtime elapsed time and spend without side effects."""

        try:
            elapsed = float(elapsed_hours)
            cost = float(hourly_cost)
        except (TypeError, ValueError):
            return GuardDecision(
                allowed=False,
                reasons=("elapsed_hours and hourly_cost must be numbers",),
            )
        if not math.isfinite(elapsed) or not math.isfinite(cost):
            return GuardDecision(
                allowed=False,
                reasons=("elapsed_hours and hourly_cost must be finite numbers",),
                hourly_cost_usd=cost if math.isfinite(cost) else None,
            )
        spent = elapsed * cost
        reasons: list[str] = []
        if elapsed < 0:
            reasons.append("Elapsed hours must be non-negative")
        if cost < 0:
            reasons.append("Hourly cost must be non-negative")
        if elapsed > self.policy.max_runtime_hours:
            reasons.append(
                f"Runtime {elapsed:.2f}h exceeds maximum {self.policy.max_runtime_hours:.2f}h"
            )
        if self.policy.max_total_usd is not None and spent > self.policy.max_total_usd:
            reasons.append(
                f"Runtime spend ${spent:.4f} exceeds total budget "
                f"${self.policy.max_total_usd:.2f}"
            )
        if max_spend_usd is not None:
            try:
                spend_limit = float(max_spend_usd)
            except (TypeError, ValueError):
                reasons.append("max_spend_usd must be a finite number")
            else:
                if not math.isfinite(spend_limit):
                    reasons.append("max_spend_usd must be a finite number")
                elif spent > spend_limit:
                    reasons.append(
                        f"Runtime spend ${spent:.4f} exceeds max_spend_usd ${spend_limit:.2f}"
                    )
        return GuardDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            hourly_cost_usd=cost,
            estimated_max_cost_usd=spent,
        )

    def enforce_runtime(
        self,
        instance_id: int,
        *,
        elapsed_hours: float,
        hourly_cost: float,
        max_spend_usd: float | None = None,
    ) -> GuardDecision:
        """Check runtime limits and stop the instance on any violation."""

        decision = self.runtime_check(
            elapsed_hours=elapsed_hours,
            hourly_cost=hourly_cost,
            max_spend_usd=max_spend_usd,
        )
        if decision.allowed:
            return decision
        logger.warning(
            "vast.runtime_violation instance_id=%s reasons=%s",
            instance_id,
            "; ".join(decision.reasons),
        )
        self.client.stop_instance(instance_id)
        self._record_stopped(instance_id)
        logger.info("vast.runtime_stopped instance_id=%s", instance_id)
        return decision

    def safe_stop(self, instance_id: int) -> dict[str, Any]:
        """Stop an instance and release its lease when a ledger is configured."""

        result = self.client.stop_instance(instance_id)
        self._record_stopped(instance_id)
        logger.info("vast.stop_completed instance_id=%s", instance_id)
        return result


__all__ = [
    "BudgetPolicy",
    "GuardDecision",
    "VastCreditError",
    "VastCreditGuard",
    "VastGuardError",
]
