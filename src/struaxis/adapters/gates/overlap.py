"""Normalized text overlap admission gate against forbidden records."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from struaxis.adapters.gates.base import GateResult, result

_WORD_RE = re.compile(r"\w+")
_PLAIN_FIELD = "text"


def normalize_text(text: str) -> str:
    """NFKC-normalize, lowercase and collapse whitespace to single spaces."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(value.split())


def text_sha256(text: str) -> str:
    """Return the SHA-256 hex digest of the normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _as_fields(fields: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(fields, str):
        return (fields,)
    return tuple(str(field) for field in fields)


def _word_ngrams(normalized: str, n: int) -> frozenset[tuple[str, ...]]:
    tokens = _WORD_RE.findall(normalized)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(
        tuple(tokens[index : index + n])
        for index in range(len(tokens) - n + 1)
    )


def _jaccard(
    left: frozenset[tuple[str, ...]],
    right: frozenset[tuple[str, ...]],
) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _record_id(record: Mapping[str, Any], index: int, id_field: str) -> str:
    value = record.get(id_field)
    if value is None:
        return str(index)
    text = str(value).strip()
    return text or str(index)


def _extract_texts(
    record: Any,
    index: int,
    text_fields: tuple[str, ...],
    id_field: str,
) -> list[tuple[str, str, str]]:
    """Return ``(record_id, field_name, normalized_text)`` for non-empty texts."""
    if isinstance(record, Mapping):
        record_id = _record_id(record, index, id_field)
        entries: list[tuple[str, str, str]] = []
        for field in text_fields:
            if field not in record:
                continue
            raw = record[field]
            if raw is None:
                continue
            normalized = normalize_text(raw if isinstance(raw, str) else str(raw))
            if normalized:
                entries.append((record_id, field, normalized))
        return entries
    if record is None:
        return []
    normalized = normalize_text(record if isinstance(record, str) else str(record))
    if not normalized:
        return []
    return [(str(index), _PLAIN_FIELD, normalized)]


class OverlapGate:
    """Reject candidate records whose normalized text overlaps forbidden sets.

    Exact normalized text matches are always checked. Optional near-duplicate
    detection uses word n-gram Jaccard similarity when ``jaccard_threshold`` is
    provided. Text fields are normalized with :func:`normalize_text`.
    """

    def __init__(
        self,
        forbidden_records: Iterable[Any],
        *,
        candidate_text_fields: Sequence[str] | str = ("text",),
        forbidden_text_fields: Sequence[str] | str | None = None,
        id_field: str = "id",
        ngram_size: int = 5,
        jaccard_threshold: float | None = None,
        name: str = "overlap",
    ) -> None:
        if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
            raise ValueError(f"ngram_size must be an integer >= 1, got {ngram_size!r}")
        if jaccard_threshold is not None and (
            isinstance(jaccard_threshold, bool)
            or not isinstance(jaccard_threshold, (int, float))
            or not (0.0 < float(jaccard_threshold) <= 1.0)
        ):
            raise ValueError(
                f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}"
            )

        self.candidate_text_fields = _as_fields(candidate_text_fields)
        self.forbidden_text_fields = (
            self.candidate_text_fields
            if forbidden_text_fields is None
            else _as_fields(forbidden_text_fields)
        )
        self.id_field = id_field
        self.ngram_size = ngram_size
        self.jaccard_threshold = (
            None if jaccard_threshold is None else float(jaccard_threshold)
        )
        self.name = name

        forbidden_list = list(forbidden_records)
        self._forbidden_count = len(forbidden_list)
        self._forbidden_entries: list[tuple[str, str, str]] = []
        for index, record in enumerate(forbidden_list):
            self._forbidden_entries.extend(
                _extract_texts(
                    record,
                    index,
                    self.forbidden_text_fields,
                    self.id_field,
                )
            )
        self._forbidden_by_text: dict[str, list[tuple[str, str]]] = {}
        for record_id, field, text in self._forbidden_entries:
            self._forbidden_by_text.setdefault(text, []).append((record_id, field))
        self._ngram_cache: dict[str, frozenset[tuple[str, ...]]] = {}

    def _ngrams(self, normalized: str) -> frozenset[tuple[str, ...]]:
        cached = self._ngram_cache.get(normalized)
        if cached is None:
            cached = _word_ngrams(normalized, self.ngram_size)
            self._ngram_cache[normalized] = cached
        return cached

    def check(self, candidates: Iterable[Any]) -> GateResult:
        candidate_list = list(candidates)
        candidate_entries: list[tuple[str, str, str]] = []
        for index, record in enumerate(candidate_list):
            candidate_entries.extend(
                _extract_texts(
                    record,
                    index,
                    self.candidate_text_fields,
                    self.id_field,
                )
            )

        errors: list[str] = []
        exact_overlaps = 0
        near_overlaps = 0
        max_jaccard = 0.0

        for candidate_id, candidate_field, candidate_text in candidate_entries:
            matches = self._forbidden_by_text.get(candidate_text, ())
            for forbidden_id, forbidden_field in matches:
                exact_overlaps += 1
                errors.append(
                    f"exact overlap: candidate {candidate_id!r} "
                    f"field {candidate_field!r} matches forbidden "
                    f"{forbidden_id!r} field {forbidden_field!r}"
                )

        threshold = self.jaccard_threshold
        if threshold is not None and candidate_entries and self._forbidden_entries:
            for candidate_id, candidate_field, candidate_text in candidate_entries:
                candidate_ngrams = self._ngrams(candidate_text)
                for forbidden_id, forbidden_field, forbidden_text in self._forbidden_entries:
                    if candidate_text == forbidden_text:
                        similarity = 1.0
                    else:
                        similarity = _jaccard(
                            candidate_ngrams,
                            self._ngrams(forbidden_text),
                        )
                    if similarity > max_jaccard:
                        max_jaccard = similarity
                    if candidate_text == forbidden_text:
                        # Already counted as an exact overlap.
                        continue
                    if similarity >= threshold:
                        near_overlaps += 1
                        errors.append(
                            f"near overlap (jaccard={similarity:.3f}): "
                            f"candidate {candidate_id!r} "
                            f"field {candidate_field!r} vs forbidden "
                            f"{forbidden_id!r} field {forbidden_field!r}"
                        )

        stats = {
            "max_jaccard": max_jaccard,
            "exact_overlaps": exact_overlaps,
            "near_overlaps": near_overlaps,
            "candidate_count": len(candidate_list),
            "forbidden_count": self._forbidden_count,
        }
        return result(self.name, errors, stats)

    def __call__(self, candidates: Iterable[Any]) -> GateResult:
        return self.check(candidates)

    def require(self, candidates: Iterable[Any]) -> GateResult:
        return self.check(candidates).require()
