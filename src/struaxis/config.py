"""Configuration loading and CLI input helpers (stdlib only)."""

from __future__ import annotations

import copy
import json
import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from struaxis.core.errors import StruaxisError

_MISSING = object()


class ConfigError(StruaxisError):
    """A TOML/JSON configuration file is missing, invalid or unsupported."""


def load_config(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load a TOML (``.toml``) or JSON (``.json``) mapping, or copy a mapping."""

    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source))
    if not isinstance(source, (str, os.PathLike)):
        raise ConfigError("config source must be a path or mapping")
    path = Path(source)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    suffix = path.suffix.lower()
    try:
        raw = path.read_bytes()
        if suffix == ".toml":
            data = tomllib.loads(raw.decode("utf-8"))
        elif suffix == ".json":
            data = json.loads(raw.decode("utf-8"))
        else:
            raise ConfigError(f"unsupported config extension {suffix!r}; use .toml or .json")
    except ConfigError:
        raise
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"could not parse config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep-merged copy of two mappings without mutating either input."""

    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def get_dotted(config: Mapping[str, Any], dotted: str, default: Any = _MISSING) -> Any:
    """Look up a dotted path, preferring a literal top-level key when present."""

    if dotted in config:
        return config[dotted]
    current: Any = config
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            if default is _MISSING:
                raise KeyError(dotted)
            return default
        current = current[part]
    return current


def select_config(config: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """Select the declared key subset used in a node's cache key."""

    selected: dict[str, Any] = {}
    for key in keys:
        value = get_dotted(config, key, None)
        selected[str(key)] = value
    return selected


def parse_input_value(raw: str, *, base_dir: str | Path | None = None) -> Any:
    """Parse a CLI input value.

    ``@path`` passes a path string (resolved against ``base_dir`` when relative),
    ``:=json`` explicitly parses JSON, and bare values parse as JSON when valid
    (numbers, booleans, null, arrays/objects) or fall back to text.
    """

    text = str(raw)
    if text.startswith("@"):
        path = Path(text[1:])
        if base_dir is not None and not path.is_absolute():
            path = Path(base_dir) / path
        return str(path)
    if text.startswith(":="):
        payload = text[2:]
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return payload
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_inputs(
    assignments: Sequence[str],
    *,
    base: Mapping[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Merge ``name=value`` CLI assignments over an input mapping."""

    result = copy.deepcopy(dict(base or {}))
    for assignment in assignments:
        if "=" not in assignment:
            raise ValueError(f"input must be name=value: {assignment!r}")
        key, raw = assignment.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"input name cannot be empty: {assignment!r}")
        if raw == "":
            raise ValueError(f"input value cannot be empty: {assignment!r}")
        result[key] = parse_input_value(raw, base_dir=base_dir)
    return result
