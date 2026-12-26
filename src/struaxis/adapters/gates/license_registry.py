"""Source license and provenance registry admission gate."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from struaxis.adapters.gates.base import GateResult, result

_DEFAULT_ALLOWED = ("MIT", "Apache-2.0")
_DEFAULT_REQUIRED = ("id", "url", "license", "commit")
_DEFAULT_STATUSES = ("active",)

_LICENSE_ALIASES = {
    "apache-2": "apache-2.0",
    "apache-2.0": "apache-2.0",
    "apache-license-2.0": "apache-2.0",
    "apache-license-version-2.0": "apache-2.0",
    "mit": "mit",
    "mit-license": "mit",
}


def _normalize_license(value: str) -> str:
    text = value.strip().lower().replace(",", "")
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return _LICENSE_ALIASES.get(text, text)


def _as_str_tuple(value: Iterable[str] | str, label: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (bytes, bytearray)):
        raise TypeError(f"{label} must be an iterable of strings")
    return tuple(str(item) for item in value)


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return bool(value)
    return True


def _coerce_entry(entry: Any, *, key: str | None = None) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError(
            f"license registry source must be a mapping, got {type(entry).__name__}"
        )
    normalized = dict(entry)
    if key is not None and "id" not in normalized:
        normalized["id"] = key
    return normalized


def _normalize_sources(sources: Any) -> list[dict[str, Any]]:
    if isinstance(sources, (str, bytes, bytearray)):
        raise ValueError("sources must be a mapping or iterable of source mappings")
    if isinstance(sources, Mapping):
        if "sources" in sources:
            inner = sources["sources"]
            if isinstance(inner, Mapping):
                return [
                    _coerce_entry(entry, key=str(key))
                    for key, entry in inner.items()
                ]
            if isinstance(inner, (str, bytes, bytearray)) or not isinstance(inner, Iterable):
                raise ValueError(
                    "registry 'sources' must be a list or mapping of source entries"
                )
            return [_coerce_entry(entry) for entry in inner]
        if not sources:
            return []
        entries: list[dict[str, Any]] = []
        for key, entry in sources.items():
            if not isinstance(entry, Mapping):
                raise ValueError(
                    "source registry mapping must map ids to source mappings"
                )
            entries.append(_coerce_entry(entry, key=str(key)))
        return entries
    if isinstance(sources, Iterable):
        return [_coerce_entry(entry) for entry in sources]
    raise ValueError("sources must be a mapping or iterable of source mappings")


def _entry_status(entry: Mapping[str, Any]) -> str:
    raw = entry.get("status")
    if raw is None:
        return "active"
    text = str(raw).strip().lower()
    return text or "active"


def _source_label(entry: Mapping[str, Any], index: int) -> str:
    for field in ("id", "name"):
        value = entry.get(field)
        if _is_non_empty(value):
            return f"source {str(value).strip()!r}"
    return f"source[{index}]"


class LicenseRegistryGate:
    """Validate active data sources carry allowed licenses and provenance."""

    def __init__(
        self,
        sources: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        allowed: Iterable[str] | str = _DEFAULT_ALLOWED,
        required_fields: Iterable[str] | str = _DEFAULT_REQUIRED,
        statuses: Iterable[str] | str = _DEFAULT_STATUSES,
        name: str = "license_registry",
    ) -> None:
        self.sources = _normalize_sources(sources)
        self.allowed = _as_str_tuple(allowed, "allowed")
        self.required_fields = tuple(
            dict.fromkeys(_as_str_tuple(required_fields, "required_fields"))
        )
        self.statuses = _as_str_tuple(statuses, "statuses")
        self._statuses_normalized = frozenset(
            item.strip().lower() for item in self.statuses
        )
        self.name = name

    def check(
        self,
        sources: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
        allowed: Iterable[str] | str | None = None,
    ) -> GateResult:
        entries = self.sources if sources is None else _normalize_sources(sources)
        allowed_raw = self.allowed if allowed is None else _as_str_tuple(allowed, "allowed")
        allowed_display = [str(item) for item in allowed_raw]
        allowed_normalized = {
            _normalize_license(item) for item in allowed_display
        }
        allowed_text = ", ".join(allowed_display) if allowed_display else "(none)"

        active: list[tuple[int, dict[str, Any]]] = [
            (index, entry)
            for index, entry in enumerate(entries)
            if _entry_status(entry) in self._statuses_normalized
        ]

        errors: list[str] = []
        if not active:
            errors.append("no active sources in license registry")

        for index, entry in active:
            label = _source_label(entry, index)
            for field in self.required_fields:
                if field == "id":
                    present = _is_non_empty(entry.get("id")) or _is_non_empty(entry.get("name"))
                    if not present:
                        errors.append(
                            f"{label}: missing required field 'id' (or 'name')"
                        )
                elif not _is_non_empty(entry.get(field)):
                    errors.append(f"{label}: missing required field '{field}'")

            license_raw = entry.get("license")
            if not _is_non_empty(license_raw):
                if "license" not in self.required_fields:
                    errors.append(f"{label}: missing required field 'license'")
                continue
            if isinstance(license_raw, str):
                normalized_license = _normalize_license(license_raw)
                if normalized_license not in allowed_normalized:
                    errors.append(
                        f"{label}: license {license_raw!r} is not allowed "
                        f"(allowed: {allowed_text})"
                    )
            else:
                errors.append(
                    f"{label}: license {license_raw!r} is not allowed "
                    f"(allowed: {allowed_text})"
                )

        stats = {
            "total_sources": len(entries),
            "active_sources": len(active),
            "allowed": allowed_display,
            "errors": len(errors),
        }
        return result(self.name, errors, stats)

    def __call__(
        self,
        sources: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
        allowed: Iterable[str] | str | None = None,
    ) -> GateResult:
        return self.check(sources=sources, allowed=allowed)

    def require(
        self,
        sources: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
        allowed: Iterable[str] | str | None = None,
    ) -> GateResult:
        return self.check(sources=sources, allowed=allowed).require()
