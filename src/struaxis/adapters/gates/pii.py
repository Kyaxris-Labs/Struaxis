"""Dependency-free PII detection and admission gate."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from struaxis.adapters.gates.base import GateResult, result

DEFAULT_PII_TYPES: tuple[str, ...] = (
    "email",
    "phone",
    "ssn",
    "credit_card",
    "ip_address",
)
_PLAIN_FIELD = "text"

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9-])"
)
_PHONE_RE = re.compile(
    r"(?<![\w+-])(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"
)
_SSN_RE = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_CARD_RE = re.compile(
    r"(?<![\d-])(?<!\d[ -])(?:"
    r"\d{13,19}"
    r"|\d{4}([ -])\d{4}\1\d{4}\1\d{4}"
    r"|\d{4}([ -])\d{6}\2\d{5}"
    r"|\d{4}([ -])\d{4}\3\d{4}\3\d{4}\3\d{3}"
    r")(?![\d-])(?![ -]\d)"
)
_IPV4_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)(?![\d.])"
)
_IPV6_CANDIDATE_RE = re.compile(r"(?<![0-9A-Za-z:])[0-9A-Fa-f:]{2,45}(?![0-9A-Za-z:])")


@dataclass(frozen=True)
class PiiFinding:
    """One PII match with a safe, masked preview."""

    kind: str
    start: int
    end: int
    masked: str


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _luhn_card_candidate(raw: str) -> bool:
    digits = re.sub(r"[ -]", "", raw)
    if not 13 <= len(digits) <= 19:
        return False
    if len(set(digits)) == 1:
        return False
    if " " in raw and "-" in raw:
        return False
    return _luhn_valid(digits)


def _valid_ipv6(token: str) -> bool:
    if token.count(":") < 2 or ":::" in token:
        return False
    try:
        ipaddress.IPv6Address(token)
    except ValueError:
        return False
    return True


def _mask_email(value: str) -> str:
    local, _, domain = value.partition("@")
    local_head = local[:1].lower() or "*"
    domain_head = domain[:1].lower() or "*"
    return f"{local_head}***@{domain_head}***"


def _mask_phone(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) < 4:
        return "***"
    return f"***-***-{digits[-4:]}"


def _mask_ssn(value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) < 4:
        return "***"
    return f"***-**-{digits[-4:]}"


def _mask_card(value: str) -> str:
    digits = re.sub(r"[ -]", "", value)
    if len(digits) < 4:
        return "***"
    return f"****-****-****-{digits[-4:]}"


def _mask_ipv4(value: str) -> str:
    first = value.split(".", 1)[0]
    return f"{first}.***.***.***"


def _mask_ipv6(value: str) -> str:
    return "***:***:***" if ":" in value else "***"


def _mask_custom(value: str) -> str:
    if len(value) < 8:
        return "***"
    return "***" + value[-2:]


def _compile_custom_patterns(
    custom_patterns: Mapping[str, str] | None,
) -> dict[str, re.Pattern[str]]:
    if custom_patterns is None:
        return {}
    if not isinstance(custom_patterns, Mapping):
        raise TypeError("custom_patterns must be a mapping of type names to regex strings")
    compiled: dict[str, re.Pattern[str]] = {}
    for raw_name, pattern in custom_patterns.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("custom pattern names must be non-empty strings")
        name = raw_name.strip()
        if name in DEFAULT_PII_TYPES:
            raise ValueError(f"custom pattern name {name!r} conflicts with a built-in PII type")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"custom pattern for {name!r} must be a non-empty regex string")
        try:
            compiled[name] = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regex for custom PII type {name!r}: {exc}") from None
    return compiled


def _resolve_types(
    types: Iterable[str] | str | None,
    custom: Mapping[str, re.Pattern[str]],
) -> tuple[str, ...]:
    if types is None:
        return tuple(dict.fromkeys((*DEFAULT_PII_TYPES, *custom)))
    if isinstance(types, str):
        raw: Iterable[Any] = (types,)
    elif isinstance(types, (bytes, bytearray)):
        raise ValueError("types must be an iterable of PII type names")
    else:
        try:
            raw = tuple(types)
        except TypeError:
            raise ValueError("types must be an iterable of PII type names") from None
    if not raw:
        raise ValueError("types must not be empty")
    resolved: list[str] = []
    known = tuple(dict.fromkeys((*DEFAULT_PII_TYPES, *custom)))
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"PII types must be non-empty strings, got {item!r}")
        name = item.strip()
        if name not in DEFAULT_PII_TYPES and name not in custom:
            raise ValueError(
                f"unknown PII type {name!r}; known types: {', '.join(known)}"
            )
        if name not in resolved:
            resolved.append(name)
    return tuple(resolved)


def _builtin_findings(kind: str, text: str) -> list[PiiFinding]:
    findings: list[PiiFinding] = []
    if kind == "email":
        for match in _EMAIL_RE.finditer(text):
            findings.append(
                PiiFinding("email", match.start(), match.end(), _mask_email(match.group(0)))
            )
    elif kind == "phone":
        for match in _PHONE_RE.finditer(text):
            findings.append(
                PiiFinding("phone", match.start(), match.end(), _mask_phone(match.group(0)))
            )
    elif kind == "ssn":
        for match in _SSN_RE.finditer(text):
            findings.append(
                PiiFinding("ssn", match.start(), match.end(), _mask_ssn(match.group(0)))
            )
    elif kind == "credit_card":
        for match in _CARD_RE.finditer(text):
            raw = match.group(0)
            if _luhn_card_candidate(raw):
                findings.append(
                    PiiFinding("credit_card", match.start(), match.end(), _mask_card(raw))
                )
    elif kind == "ip_address":
        for match in _IPV4_RE.finditer(text):
            raw = match.group(0)
            findings.append(
                PiiFinding("ip_address", match.start(), match.end(), _mask_ipv4(raw))
            )
        for match in _IPV6_CANDIDATE_RE.finditer(text):
            raw = match.group(0)
            if _valid_ipv6(raw):
                findings.append(
                    PiiFinding("ip_address", match.start(), match.end(), _mask_ipv6(raw))
                )
    return findings


def _scan_compiled(
    text: str,
    types: tuple[str, ...],
    custom: Mapping[str, re.Pattern[str]],
) -> list[PiiFinding]:
    priority = {kind: index for index, kind in enumerate(types)}
    candidates: list[tuple[PiiFinding, int]] = []
    for kind in types:
        if kind in custom:
            for match in custom[kind].finditer(text):
                if match.start() == match.end():
                    continue
                candidates.append(
                    (
                        PiiFinding(
                            kind,
                            match.start(),
                            match.end(),
                            _mask_custom(match.group(0)),
                        ),
                        priority[kind],
                    )
                )
        else:
            for finding in _builtin_findings(kind, text):
                candidates.append((finding, priority[kind]))

    candidates.sort(
        key=lambda item: (
            item[0].start,
            -(item[0].end - item[0].start),
            item[1],
            item[0].kind,
        )
    )
    selected: list[PiiFinding] = []
    last_end = -1
    for finding, _ in candidates:
        if finding.start < last_end:
            continue
        selected.append(finding)
        last_end = finding.end
    return selected


def scan_pii(
    text: str,
    types: Iterable[str] | str | None = None,
    custom_patterns: Mapping[str, str] | None = None,
) -> list[PiiFinding]:
    """Scan ``text`` for PII and return deterministic, non-overlapping findings.

    ``types`` defaults to all built-in types plus any custom pattern names.
    Custom patterns are supplied as a mapping of type name to regular expression.
    Every finding carries only a masked preview, never the raw value.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    custom = _compile_custom_patterns(custom_patterns)
    resolved = _resolve_types(types, custom)
    if not text:
        return []
    return _scan_compiled(text, resolved, custom)


def _as_fields(fields: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(fields, str):
        raw: Iterable[Any] = (fields,)
    elif isinstance(fields, (bytes, bytearray)):
        raise ValueError("text_fields must be a string or sequence of strings")
    else:
        try:
            raw = tuple(fields)
        except TypeError:
            raise ValueError("text_fields must be a string or sequence of strings") from None
    result_fields = tuple(str(field) for field in raw)
    if not result_fields or any(not field.strip() for field in result_fields):
        raise ValueError("text_fields must contain at least one non-empty field name")
    return result_fields


def _record_id(record: Mapping[str, Any], index: int, id_field: str) -> str:
    value = record.get(id_field)
    if value is None:
        return str(index)
    text = str(value).strip()
    return text or str(index)


def _iter_record_texts(
    record: Any,
    index: int,
    text_fields: tuple[str, ...],
    id_field: str,
) -> list[tuple[str, str, str]]:
    if isinstance(record, Mapping):
        record_id = _record_id(record, index, id_field)
        entries: list[tuple[str, str, str]] = []
        for field in text_fields:
            if field not in record:
                continue
            raw = record[field]
            if raw is None:
                continue
            text = raw if isinstance(raw, str) else str(raw)
            if not text:
                continue
            entries.append((record_id, field, text))
        return entries
    if record is None:
        return []
    text = record if isinstance(record, str) else str(record)
    if not text:
        return []
    return [(str(index), _PLAIN_FIELD, text)]


class PiiGate:
    """Reject records containing personally identifiable information.

    Records are mappings with configured ``text_fields``; plain string records
    are also accepted and use index-based ids and the ``"text"`` field. Built-in
    detectors cover email addresses, conservative phone numbers, formatted SSNs,
    Luhn-validated payment card numbers and IPv4/IPv6 addresses. Custom regex
    patterns may be supplied by name.

    Error messages and stats never include raw field text or raw PII, only
    record ids/indexes, field names, finding kinds and masked previews.
    """

    def __init__(
        self,
        types: Iterable[str] | str | None = None,
        *,
        text_fields: Sequence[str] | str = ("text",),
        id_field: str = "id",
        custom_patterns: Mapping[str, str] | None = None,
        name: str = "pii",
    ) -> None:
        self._custom_compiled = _compile_custom_patterns(custom_patterns)
        self.types = _resolve_types(types, self._custom_compiled)
        self.custom_patterns = (
            {key: value.pattern for key, value in self._custom_compiled.items()}
            if custom_patterns is not None
            else {}
        )
        self.text_fields = _as_fields(text_fields)
        if not isinstance(id_field, str) or not id_field.strip():
            raise ValueError("id_field must be a non-empty string")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        self.id_field = id_field
        self.name = name

    def scan(self, text: str) -> list[PiiFinding]:
        """Scan one text value using this gate's configured types and patterns."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return []
        return _scan_compiled(text, self.types, self._custom_compiled)

    def check(self, records: Iterable[Any]) -> GateResult:
        record_list = list(records)
        errors: list[str] = []
        counts: dict[str, int] = {}
        total_findings = 0
        for index, record in enumerate(record_list):
            for record_id, field, text in _iter_record_texts(
                record, index, self.text_fields, self.id_field
            ):
                for finding in self.scan(text):
                    total_findings += 1
                    counts[finding.kind] = counts.get(finding.kind, 0) + 1
                    errors.append(
                        f"record {record_id!r} field {field!r}: "
                        f"{finding.kind} detected ({finding.masked})"
                    )

        by_type = {kind: counts[kind] for kind in self.types if kind in counts}
        stats = {
            "records": len(record_list),
            "findings": total_findings,
            "by_type": by_type,
        }
        return result(self.name, errors, stats)

    def __call__(self, records: Iterable[Any]) -> GateResult:
        return self.check(records)

    def require(self, records: Iterable[Any]) -> GateResult:
        return self.check(records).require()


__all__ = [
    "DEFAULT_PII_TYPES",
    "PiiFinding",
    "PiiGate",
    "scan_pii",
]
