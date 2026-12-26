"""Shared result type and helpers for admission gates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from struaxis.core.errors import GateRejected


@dataclass
class GateResult:
    """Outcome of an admission gate check."""

    gate: str
    accepted: bool
    errors: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def require(self) -> GateResult:
        """Raise ``GateRejected`` when rejected; otherwise return ``self``."""
        if not self.accepted:
            detail = "; ".join(self.errors) if self.errors else "rejected"
            raise GateRejected(f"{self.gate} gate rejected: {detail}")
        return self


def result(
    gate: str,
    errors: Iterable[str] = (),
    stats: Mapping[str, Any] | None = None,
) -> GateResult:
    """Build a ``GateResult`` that is accepted exactly when ``errors`` is empty."""
    error_list = [str(error) for error in errors]
    return GateResult(
        gate=gate,
        accepted=not error_list,
        errors=error_list,
        stats=dict(stats) if stats else {},
    )
