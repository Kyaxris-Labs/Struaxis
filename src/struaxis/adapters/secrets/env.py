"""Environment-variable secret backend."""

from __future__ import annotations

import os
from collections.abc import Mapping

from struaxis.adapters.secrets.base import BaseSecrets, SecretNotFoundError, validate_secret_name


def _validate_environ(environ: object) -> Mapping[str, str] | None:
    if environ is None:
        return None
    if not isinstance(environ, Mapping):
        raise ValueError("environ must be a mapping of strings or None")
    for key, value in environ.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("environ must map string names to string values")
    return environ


class EnvSecrets(BaseSecrets):
    """Read secrets from environment variables at call time.

    ``environ=None`` reads ``os.environ`` on every lookup. An injected mapping is
    also read at call time, so mutating it between calls is observed. The value
    is returned verbatim (not stripped); missing, empty or whitespace-only values
    raise ``SecretNotFoundError`` naming only the environment variable.
    """

    def __init__(self, prefix: str = "", environ: Mapping[str, str] | None = None) -> None:
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")
        self.prefix = prefix
        self.environ = _validate_environ(environ)

    def __repr__(self) -> str:
        source = "os.environ" if self.environ is None else "injected"
        return f"EnvSecrets(prefix={self.prefix!r}, environ={source})"

    def _source(self) -> Mapping[str, str]:
        return os.environ if self.environ is None else self.environ

    def get(self, name: str) -> str:
        cleaned = validate_secret_name(name)
        variable = f"{self.prefix}{cleaned}"
        raw = self._source().get(variable)
        if not isinstance(raw, str) or not raw.strip():
            raise SecretNotFoundError(
                f"Environment variable {variable!r} is not set or is empty"
            )
        return raw


__all__ = ["EnvSecrets"]
