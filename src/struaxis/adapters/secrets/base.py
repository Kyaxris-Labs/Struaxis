"""Shared protocol, errors and validation for secret backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from struaxis.core.errors import StruaxisError
from struaxis.redaction import redact_text


class SecretError(StruaxisError):
    """Base class for secret backend failures; messages are redacted."""

    def __init__(self, message: str, *, secrets: Iterable[str] = ()) -> None:
        self.message = redact_text(str(message), secrets)
        super().__init__(self.message)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(message={self.message!r})"


class SecretNotFoundError(SecretError):
    """The requested secret is absent from a backend."""


class SecretProviderError(SecretError):
    """A secret backend could not be read or returned an unusable result."""


def validate_secret_name(name: object) -> str:
    """Validate a secret name and return it stripped, or raise ``ValueError``."""

    if not isinstance(name, str):
        raise ValueError("secret name must be a non-empty string")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("secret name must be a non-empty string")
    return cleaned


@runtime_checkable
class SecretBackend(Protocol):
    """Duck-typed interface implemented by every secret backend."""

    def get(self, name: str) -> str:
        """Return the named secret or raise ``SecretNotFoundError``."""

    def maybe_get(self, name: str) -> str | None:
        """Return the named secret or ``None`` when it is not present."""

    def has(self, name: str) -> bool:
        """Return whether the named secret is present."""


SecretProvider = SecretBackend


class BaseSecrets(ABC):
    """Base class that derives ``maybe_get`` and ``has`` from ``get``."""

    @abstractmethod
    def get(self, name: str) -> str:
        """Return the named secret or raise ``SecretNotFoundError``."""

    def maybe_get(self, name: str) -> str | None:
        try:
            return self.get(name)
        except SecretNotFoundError:
            return None

    def has(self, name: str) -> bool:
        return self.maybe_get(name) is not None


__all__ = [
    "BaseSecrets",
    "SecretBackend",
    "SecretError",
    "SecretNotFoundError",
    "SecretProvider",
    "SecretProviderError",
    "validate_secret_name",
]
