"""Subprocess-based secret backend with an injectable runner for offline tests."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from struaxis.adapters.secrets.base import (
    BaseSecrets,
    SecretProviderError,
    validate_secret_name,
)


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


class CommandSecrets(BaseSecrets):
    """Run an argv template without a shell and return its trimmed stdout.

    Every occurrence of the literal ``{name}`` placeholder in ``argv`` is
    replaced with the requested secret name. The subprocess is invoked with
    ``capture_output=True``, ``text=True``, ``shell=False`` and ``check=False``.
    A non-zero exit status, timeout or empty output (unless ``allow_empty=True``)
    raises ``SecretProviderError``. Error messages include only a status code or
    timeout duration, never the resolved argv, stdout or stderr.

    ``env=None`` inherits the parent environment; a mapping is snapshotted and
    passed as the complete subprocess environment. ``prefix`` does not apply.
    """

    def __init__(
        self,
        argv: Sequence[str],
        timeout: float = 10.0,
        env: Mapping[str, str] | None = None,
        runner: Callable[..., Any] | None = None,
        allow_empty: bool = False,
    ) -> None:
        if isinstance(argv, (str, bytes, bytearray)) or not isinstance(argv, Sequence):
            raise ValueError("argv must be a non-empty sequence of strings")
        argv_tuple = tuple(argv)
        if not argv_tuple or any(not isinstance(arg, str) for arg in argv_tuple):
            raise ValueError("argv must be a non-empty sequence of strings")
        if not any("{name}" in arg for arg in argv_tuple):
            raise ValueError("argv must contain the '{name}' placeholder in at least one argument")
        self.argv = argv_tuple
        self.timeout = _validate_positive_float(timeout, "timeout")

        if env is not None and not isinstance(env, Mapping):
            raise ValueError("env must be a mapping of strings or None")
        if env is not None:
            for key, value in env.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError("env must map string names to string values")
            self.env: dict[str, str] | None = dict(env)
        else:
            self.env = None

        if runner is not None and not callable(runner):
            raise ValueError("runner must be callable or None")
        self._runner: Callable[..., Any] | None = runner
        if not isinstance(allow_empty, bool):
            raise ValueError("allow_empty must be a bool")
        self.allow_empty = allow_empty

    def __repr__(self) -> str:
        env_text = "None" if self.env is None else "injected"
        return (
            f"CommandSecrets(argv={self.argv!r}, timeout={self.timeout!r}, "
            f"env={env_text}, allow_empty={self.allow_empty!r})"
        )

    def get(self, name: str) -> str:
        cleaned = validate_secret_name(name)
        resolved = [arg.replace("{name}", cleaned) for arg in self.argv]
        runner = self._runner if self._runner is not None else subprocess.run
        env_copy = dict(self.env) if self.env is not None else None

        completed: Any = None
        failure: str | None = None
        try:
            completed = runner(
                resolved,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env_copy,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            failure = f"Secret command timed out after {self.timeout} seconds"
        except TimeoutError:
            failure = f"Secret command timed out after {self.timeout} seconds"
        except OSError as exc:
            failure = f"Secret command failed to start ({type(exc).__name__})"
        if failure is not None:
            raise SecretProviderError(failure)

        returncode = getattr(completed, "returncode", None)
        if returncode != 0:
            raise SecretProviderError(f"Secret command exited with status {returncode}")

        stdout = getattr(completed, "stdout", "")
        if isinstance(stdout, bytes):
            text = stdout.decode("utf-8", errors="replace")
        elif stdout is None:
            text = ""
        elif isinstance(stdout, str):
            text = stdout
        else:
            text = str(stdout)
        value = text.strip()
        if not value and not self.allow_empty:
            raise SecretProviderError("Secret command produced empty output")
        return value


__all__ = ["CommandSecrets"]
