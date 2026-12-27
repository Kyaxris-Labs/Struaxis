"""File-backed secret backend for JSON objects and dotenv-style files."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from struaxis.adapters.secrets.base import (
    BaseSecrets,
    SecretNotFoundError,
    SecretProviderError,
    validate_secret_name,
)

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_PATH_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_DOUBLE_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "$": "$",
}
_UNQUOTED_ESCAPES = {
    " ": " ",
    "#": "#",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "$": "$",
}


def _validate_environ(environ: object) -> Mapping[str, str]:
    if environ is None:
        return {}
    if not isinstance(environ, Mapping):
        raise ValueError("environ must be a mapping of strings or None")
    for key, value in environ.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("environ must map string names to string values")
    return environ


def _expand_path(raw_path: object, environ: Mapping[str, str] | None) -> Path:
    try:
        text = os.fspath(cast(Any, raw_path))
    except TypeError:
        raise ValueError("path must be a string or PathLike[str]") from None
    if not isinstance(text, str):
        raise ValueError("path must be a string or PathLike[str]")
    if not text.strip():
        raise ValueError("path must be a non-empty string")
    env = os.environ if environ is None else environ
    if text == "~" or text.startswith("~/") or text.startswith("~\\"):
        home = env.get("HOME") or env.get("USERPROFILE")
        if home:
            text = home + text[1:]

    def _replace(match: re.Match[str]) -> str:
        variable = match.group(1) or match.group(2)
        return env.get(variable, match.group(0))

    text = _PATH_VAR_RE.sub(_replace, text)
    return Path(text)


def _resolve_format(path: Path, file_format: object) -> str:
    if file_format is None:
        name = path.name.lower()
        suffix = path.suffix.lower()
        if suffix == ".json" or name.endswith(".json"):
            return "json"
        if suffix == ".env" or name == ".env" or name.endswith(".env"):
            return "env"
        raise ValueError(
            "format must be provided when the file suffix is not '.json' or '.env'"
        )
    if not isinstance(file_format, str):
        raise ValueError("format must be 'json', 'env' or None")
    normalized = file_format.strip().lower()
    if normalized not in ("json", "env"):
        raise ValueError("format must be 'json', 'env' or None")
    return normalized


class FileSecrets(BaseSecrets):
    """Read secrets from a JSON object or dotenv-style file on every call.

    ``format=None`` infers ``json`` from a ``.json`` suffix and ``env`` from a
    ``.env`` suffix. ``environ`` supplies variables for ``$VAR`` / ``${VAR}``
    expansion (and ``~``) in ``path``; it defaults to ``os.environ``. The file is
    re-read and re-parsed on each call so rotations are observed without
    reconstructing the backend. Errors and reprs never include file contents.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        format: str | None = None,
        environ: Mapping[str, str] | None = None,
        prefix: str = "",
    ) -> None:
        env = _validate_environ(environ)
        resolved_path = _expand_path(path, None if environ is None else env)
        self.path = resolved_path
        self.format = _resolve_format(resolved_path, format)
        if not isinstance(prefix, str):
            raise ValueError("prefix must be a string")
        self.prefix = prefix

    def __repr__(self) -> str:
        return (
            f"FileSecrets(path={str(self.path)!r}, format={self.format!r}, "
            f"prefix={self.prefix!r})"
        )

    def _env_error(self, lineno: int, reason: str) -> SecretProviderError:
        return SecretProviderError(
            f"Malformed .env secret file {self.path}: line {lineno}: {reason}"
        )

    def _parse_json(self, text: str) -> dict[str, str]:
        data: Any = None
        error_detail: str | None = None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            error_detail = f"{exc.msg} at line {exc.lineno} column {exc.colno}"
        if error_detail is not None:
            raise SecretProviderError(
                f"Malformed JSON secret file {self.path}: {error_detail}"
            )
        if not isinstance(data, dict):
            raise SecretProviderError(
                f"JSON secret file {self.path} must contain a JSON object"
            )
        values: dict[str, str] = {}
        for key, value in data.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SecretProviderError(
                    f"JSON secret file {self.path} must map string names to string values"
                )
            values[key] = value
        return values

    def _parse_quoted(self, text: str, lineno: int, quote_char: str) -> str:
        chars: list[str] = []
        index = 1
        closed = False
        while index < len(text):
            char = text[index]
            if quote_char == '"' and char == "\\":
                if index + 1 >= len(text):
                    raise self._env_error(lineno, "dangling escape in double-quoted value")
                nxt = text[index + 1]
                replacement = _DOUBLE_ESCAPES.get(nxt)
                chars.append("\\" + nxt if replacement is None else replacement)
                index += 2
                continue
            if char == quote_char:
                closed = True
                index += 1
                break
            chars.append(char)
            index += 1
        if not closed:
            raise self._env_error(lineno, "unterminated quoted value")
        tail = text[index:].strip()
        if tail and not tail.startswith("#"):
            raise self._env_error(lineno, "unexpected characters after closing quote")
        return "".join(chars)

    def _parse_env_value(self, raw_value: str, lineno: int) -> str:
        start = raw_value.lstrip()
        if start.startswith('"'):
            return self._parse_quoted(start, lineno, '"')
        if start.startswith("'"):
            return self._parse_quoted(start, lineno, "'")
        chars: list[str] = []
        index = 0
        while index < len(raw_value):
            char = raw_value[index]
            if char == "\\" and index + 1 < len(raw_value):
                nxt = raw_value[index + 1]
                chars.append(_UNQUOTED_ESCAPES.get(nxt, "\\" + nxt))
                index += 2
                continue
            if char == "#" and (index == 0 or raw_value[index - 1].isspace()):
                break
            chars.append(char)
            index += 1
        return "".join(chars).strip()

    def _parse_env(self, text: str) -> dict[str, str]:
        values: dict[str, str] = {}
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "export" or (
                line.startswith("export") and len(line) > 6 and line[6].isspace()
            ):
                line = line[6:].lstrip()
                if not line:
                    raise self._env_error(lineno, "missing assignment after 'export'")
            if "=" not in line:
                raise self._env_error(lineno, "expected KEY=VALUE")
            raw_key, _, raw_value = line.partition("=")
            key = raw_key.strip()
            if not key or not _ENV_KEY_RE.fullmatch(key):
                raise self._env_error(lineno, "invalid key name")
            values[key] = self._parse_env_value(raw_value, lineno)
        return values

    def _load(self) -> dict[str, str]:
        raw: bytes | None = None
        read_error: str | None = None
        try:
            raw = self.path.read_bytes()
        except OSError as exc:
            read_error = type(exc).__name__
        if read_error is not None or raw is None:
            raise SecretProviderError(
                f"Could not read secret file {self.path} ({read_error or 'OSError'})"
            )

        text: str | None = None
        decode_failed = False
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            decode_failed = True
        if decode_failed or text is None:
            raise SecretProviderError(f"Secret file {self.path} is not valid UTF-8")
        if self.format == "json":
            return self._parse_json(text)
        return self._parse_env(text)

    def get(self, name: str) -> str:
        cleaned = validate_secret_name(name)
        key = f"{self.prefix}{cleaned}"
        values = self._load()
        if key not in values:
            raise SecretNotFoundError(f"Secret {key!r} was not found in file {self.path}")
        return values[key]


__all__ = ["FileSecrets"]
