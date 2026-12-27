"""Ordered secret backend chain with missing-only fallthrough."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from struaxis.adapters.secrets.base import (
    BaseSecrets,
    SecretNotFoundError,
    SecretProviderError,
    validate_secret_name,
)


def _is_backend(candidate: Any) -> bool:
    return callable(getattr(candidate, "maybe_get", None)) or callable(
        getattr(candidate, "get", None)
    )


class ChainedSecrets(BaseSecrets):
    """Try backends in order and return the first non-``None`` value.

    Only ``SecretNotFoundError`` (or a ``None`` result from ``maybe_get``) moves
    on to the next backend. ``SecretProviderError`` propagates so malformed files
    or failing commands are not silently masked by later backends.
    """

    def __init__(self, backends: Iterable[Any]) -> None:
        if isinstance(backends, (str, bytes, bytearray, Mapping)) or not isinstance(
            backends, Iterable
        ):
            raise ValueError("backends must be a non-empty iterable of secret backends")
        items = tuple(backends)
        if not items:
            raise ValueError("ChainedSecrets requires at least one backend")
        for index, backend in enumerate(items):
            if not _is_backend(backend):
                raise ValueError(
                    f"backend at index {index} must implement get() or maybe_get()"
                )
        self.backends = items

    def __repr__(self) -> str:
        names = ", ".join(type(backend).__name__ for backend in self.backends)
        return f"ChainedSecrets(backends=[{names}])"

    def get(self, name: str) -> str:
        cleaned = validate_secret_name(name)
        for backend in self.backends:
            maybe = getattr(backend, "maybe_get", None)
            value: Any
            if callable(maybe):
                try:
                    value = maybe(cleaned)
                except SecretNotFoundError:
                    value = None
            else:
                try:
                    value = backend.get(cleaned)
                except SecretNotFoundError:
                    value = None
            if value is None:
                continue
            if not isinstance(value, str):
                raise SecretProviderError(
                    f"Secret backend {type(backend).__name__} returned a non-string "
                    f"value for {cleaned!r}"
                )
            return value
        raise SecretNotFoundError(
            f"Secret {cleaned!r} was not found in any of {len(self.backends)} chained backends"
        )


__all__ = ["ChainedSecrets"]
