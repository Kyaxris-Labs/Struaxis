"""Balance, hourly-cost, and runtime budget guardrails for Runpod pods."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from struaxis.adapters.lifecycle import (
    LeasePolicy,
    LeaseRecord,
    RemoteLeaseError,
    RemoteLeaseManager,
)
from struaxis.adapters.runpod.client import RunpodAccount
from struaxis.core.errors import StruaxisError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunpodGuardPolicy:
    """Balance and spend limits enforced before and during Runpod pod lifecycles."""

    min_balance_usd: float = 5.0
    max_hourly_usd: float = 2.0
    max_runtime_hours: float = 6.0
    max_total_usd: float | None = None
    require_balance_when_postpaid: bool = False

    def __post_init__(self) -> None:
        for name in ("min_balance_usd", "max_hourly_usd", "max_runtime_hours", "max_total_usd"):
            value = getattr(self, name)
            if value is None:
                if name == "max_total_usd":
                    continue
                raise ValueError(f"{name} must be a finite non-negative number")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite non-negative number")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if not isinstance(self.require_balance_when_postpaid, bool):
            raise ValueError("require_balance_when_postpaid must be a boolean")


@dataclass(frozen=True)
class RunpodGuardDecision:
    """Result of a Runpod guardrail evaluation with all denial reasons preserved."""

    allowed: bool
    reasons: tuple[str, ...] = ()
    balance_usd: float | None = None
    hourly_cost_usd: float | None = None
    estimated_max_cost_usd: float | None = None
    billing_mode: str | None = None


class RunpodGuardError(StruaxisError):
    """A Runpod balance, runtime, or spend guardrail rejected an operation."""

    def __init__(self, message: str, *, decision: RunpodGuardDecision | None = None) -> None:
        super().__init__(message)
        self.decision = decision


_DEFAULT_POLICY = RunpodGuardPolicy()


class RunpodBalanceGuard:
    """Enforce balance and budget policy around a Runpod lifecycle client.

    Preflight checks always run before starting a pod; a denied preflight never
    mutates pod state. Runtime checks are local and stop the pod only when a
    configured limit is exceeded.
    """

    def __init__(
        self,
        client: Any,
        policy: RunpodGuardPolicy = _DEFAULT_POLICY,
        *,
        ledger: Any = None,
    ) -> None:
        self.client = client
        self.policy = policy
        self.ledger = ledger

    def _evaluate_account(self) -> tuple[float | None, str | None, list[str]]:
        get_account = getattr(self.client, "account", None)
        if callable(get_account):
            account = get_account()
        else:
            account = RunpodAccount(balance=self.client.get_balance(), billing_mode=None)

        raw_balance = getattr(account, "balance", None)
        raw_mode = getattr(account, "billing_mode", None)
        billing_mode: str | None = None
        if isinstance(raw_mode, str):
            stripped = raw_mode.strip()
            if stripped:
                billing_mode = stripped.upper()

        balance: float | None = None
        balance_valid = False
        if raw_balance is not None and not isinstance(raw_balance, bool):
            try:
                parsed_balance = float(raw_balance)
            except (TypeError, ValueError):
                parsed_balance = None
            if parsed_balance is not None and math.isfinite(parsed_balance):
                balance = parsed_balance
                balance_valid = True

        reasons: list[str] = []
        postpaid = billing_mode == "POSTPAID"
        requires_balance = (not postpaid) or self.policy.require_balance_when_postpaid
        if requires_balance:
            if not balance_valid or balance is None:
                reasons.append("Runpod account balance is unavailable or invalid")
            elif balance < self.policy.min_balance_usd:
                if postpaid:
                    reasons.append(
                        f"Runpod POSTPAID account balance ${balance:.4f} is below minimum "
                        f"required balance ${self.policy.min_balance_usd:.2f} "
                        "(require_balance_when_postpaid is enabled)"
                    )
                else:
                    mode_label = billing_mode or "UNKNOWN"
                    reasons.append(
                        f"Runpod account balance ${balance:.4f} ({mode_label}) is below "
                        f"minimum required balance ${self.policy.min_balance_usd:.2f}"
                    )
        return balance, billing_mode, reasons

    def _evaluate_hourly_cost(
        self,
        *,
        pod_id: str | None,
        hourly_cost: float | None,
    ) -> tuple[float | None, list[str]]:
        if hourly_cost is None and pod_id is None:
            return None, []
        raw_cost: Any = hourly_cost
        if raw_cost is None and pod_id is not None:
            pod = self.client.get_pod(pod_id)
            raw_cost = getattr(pod, "hourly_cost", None)
        if raw_cost is None or isinstance(raw_cost, bool):
            return None, ["Hourly cost is unavailable; cannot verify the Runpod budget"]
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError):
            return None, ["Hourly cost is invalid; cannot verify the Runpod budget"]
        if not math.isfinite(cost):
            return None, ["Hourly cost is invalid; cannot verify the Runpod budget"]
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
        pod_id: str | None = None,
        hourly_cost: float | None = None,
    ) -> RunpodGuardDecision:
        """Check balance and budget before starting or selecting a pod.

        This method only reads state; it never starts, stops, or mutates a pod.
        API and configuration errors propagate to the caller.
        """

        balance, billing_mode, balance_reasons = self._evaluate_account()
        cost, cost_reasons = self._evaluate_hourly_cost(
            pod_id=pod_id, hourly_cost=hourly_cost
        )
        reasons = [*balance_reasons, *cost_reasons]
        estimated: float | None = None
        if cost is not None and cost >= 0:
            estimated = cost * self.policy.max_runtime_hours
            if self.policy.max_total_usd is not None and estimated > self.policy.max_total_usd:
                reasons.append(
                    f"Estimated maximum cost ${estimated:.4f} exceeds total budget "
                    f"${self.policy.max_total_usd:.2f}"
                )
        return RunpodGuardDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            balance_usd=balance,
            hourly_cost_usd=cost,
            estimated_max_cost_usd=estimated,
            billing_mode=billing_mode,
        )

    def require_preflight(
        self,
        pod_id: str | None = None,
        hourly_cost: float | None = None,
    ) -> RunpodGuardDecision:
        """Like :meth:`preflight` but raise ``RunpodGuardError`` when denied."""

        decision = self.preflight(pod_id=pod_id, hourly_cost=hourly_cost)
        if not decision.allowed:
            message = "; ".join(decision.reasons) or "Runpod preflight check denied the operation"
            raise RunpodGuardError(message, decision=decision)
        return decision

    def _record_active(self, pod_id: Any) -> None:
        if self.ledger is None:
            return
        upsert = getattr(self.ledger, "upsert_lease", None)
        if callable(upsert):
            upsert(
                f"runpod:{pod_id}",
                provider="runpod",
                instance_id=str(pod_id),
                status="active",
            )

    def _record_stopped(self, pod_id: Any) -> None:
        if self.ledger is None:
            return
        release = getattr(self.ledger, "release_lease", None)
        if callable(release):
            release(f"runpod:{pod_id}", status="stopped")

    def safe_start(
        self,
        pod_id: str,
        hourly_cost: float | None = None,
    ) -> RunpodGuardDecision:
        """Start a pod only when preflight allows it."""

        decision = self.preflight(pod_id=pod_id, hourly_cost=hourly_cost)
        if not decision.allowed:
            logger.info(
                "runpod.start_denied pod_id=%s reasons=%s",
                pod_id,
                "; ".join(decision.reasons),
            )
            return decision
        self.client.start_pod(pod_id)
        self._record_active(pod_id)
        logger.info(
            "runpod.start_allowed pod_id=%s hourly_cost_usd=%s estimated_max_cost_usd=%s",
            pod_id,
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
    ) -> RunpodGuardDecision:
        """Evaluate runtime elapsed time and spend without side effects."""

        try:
            elapsed = float(elapsed_hours)
            cost = float(hourly_cost)
        except (TypeError, ValueError):
            return RunpodGuardDecision(
                allowed=False,
                reasons=("elapsed_hours and hourly_cost must be numbers",),
            )
        if not math.isfinite(elapsed) or not math.isfinite(cost):
            return RunpodGuardDecision(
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
            if isinstance(max_spend_usd, bool):
                reasons.append("max_spend_usd must be a finite number")
            else:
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
        return RunpodGuardDecision(
            allowed=not reasons,
            reasons=tuple(reasons),
            hourly_cost_usd=cost,
            estimated_max_cost_usd=spent,
        )

    def enforce_runtime(
        self,
        pod_id: str,
        *,
        elapsed_hours: float,
        hourly_cost: float,
        max_spend_usd: float | None = None,
    ) -> RunpodGuardDecision:
        """Check runtime limits and stop the pod on any violation."""

        decision = self.runtime_check(
            elapsed_hours=elapsed_hours,
            hourly_cost=hourly_cost,
            max_spend_usd=max_spend_usd,
        )
        if decision.allowed:
            return decision
        logger.warning(
            "runpod.runtime_violation pod_id=%s reasons=%s",
            pod_id,
            "; ".join(decision.reasons),
        )
        self.client.stop_pod(pod_id)
        self._record_stopped(pod_id)
        logger.info("runpod.runtime_stopped pod_id=%s", pod_id)
        return decision

    def safe_stop(self, pod_id: str) -> Any:
        """Stop a pod and release its lease when a ledger is configured."""

        result = self.client.stop_pod(pod_id)
        self._record_stopped(pod_id)
        logger.info("runpod.stop_completed pod_id=%s", pod_id)
        return result

    def lease_manager(
        self,
        *,
        policy: LeasePolicy | None = None,
        manager: RemoteLeaseManager | None = None,
    ) -> RemoteLeaseManager:
        """Return a lease manager wired to ``safe_stop`` for Runpod leases."""

        if manager is not None:
            return manager
        if self.ledger is None:
            raise RemoteLeaseError(
                "managed lifecycle requires a ledger or an explicit RemoteLeaseManager"
            )
        return RemoteLeaseManager(
            self.ledger,
            {"runpod": lambda pod_id: self.safe_stop(pod_id)},
            policy=policy,
        )

    @contextmanager
    def managed_start(
        self,
        pod_id: str,
        *,
        hourly_cost: float | None = None,
        ttl_seconds: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        lease_id: str | None = None,
        policy: LeasePolicy | None = None,
        manager: RemoteLeaseManager | None = None,
    ) -> Iterator[LeaseRecord]:
        """Start a pod under a managed lease that always stops on exit.

        Preflight runs before any mutation. On normal exit the pod is stopped
        and the lease released with reason ``finished``; on exception or
        cancellation it is stopped and released with reason ``error`` or
        ``cancelled`` before the original exception is re-raised.
        """

        lease_manager = self.lease_manager(policy=policy, manager=manager)
        decision = self.require_preflight(pod_id=pod_id, hourly_cost=hourly_cost)
        if not lease_manager.has_stop_callback("runpod"):
            raise RemoteLeaseError(
                "no stop callback registered for provider 'runpod'; cannot manage pod"
            )
        effective_cost = (
            decision.hourly_cost_usd if decision.hourly_cost_usd is not None else hourly_cost
        )
        self.client.start_pod(pod_id)
        opened = False
        try:
            with lease_manager.managed_lease(
                "runpod",
                str(pod_id),
                hourly_cost=effective_cost,
                ttl_seconds=ttl_seconds,
                metadata=metadata,
                lease_id=lease_id or f"runpod:{pod_id}",
            ) as lease:
                opened = True
                yield lease
        except BaseException:
            if not opened:
                try:
                    self.client.stop_pod(pod_id)
                except Exception:
                    logger.warning("runpod.start_cleanup_failed pod_id=%s", pod_id)
            raise


__all__ = [
    "RunpodBalanceGuard",
    "RunpodGuardDecision",
    "RunpodGuardError",
    "RunpodGuardPolicy",
]
