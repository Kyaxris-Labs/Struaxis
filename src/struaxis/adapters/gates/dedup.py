"""Near-duplicate and exact-duplicate admission gate."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from struaxis.adapters.gates.base import GateResult, result
from struaxis.adapters.gates.overlap import normalize_text

_WORD_RE = re.compile(r"\w+")
_PLAIN_FIELD = "text"


@dataclass(frozen=True)
class _Entry:
    record_index: int
    record_id: str
    field: str
    text: str
    shingles: frozenset[tuple[str, ...]]


def _as_text_fields(fields: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(fields, str):
        raw: Iterable[Any] = (fields,)
    elif isinstance(fields, (bytes, bytearray)):
        raise ValueError("text_fields must be a string or sequence of strings")
    else:
        try:
            raw = tuple(fields)
        except TypeError:
            raise ValueError("text_fields must be a string or sequence of strings") from None
    resolved = tuple(str(field) for field in raw)
    if not resolved or any(not field.strip() for field in resolved):
        raise ValueError("text_fields must contain at least one non-empty field name")
    return resolved


def _record_id(record: Mapping[str, Any], index: int, id_field: str) -> str:
    value = record.get(id_field)
    if value is None:
        return str(index)
    text = str(value).strip()
    return text or str(index)


def _prepare_text(raw: str, normalize: bool) -> str | None:
    if not raw or not raw.strip():
        return None
    if not normalize:
        return raw
    normalized = normalize_text(raw)
    return normalized or None


def _word_ngrams(text: str, size: int) -> frozenset[tuple[str, ...]]:
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({tuple(tokens)})
    return frozenset(
        tuple(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    )


def _jaccard(
    left: frozenset[tuple[str, ...]],
    right: frozenset[tuple[str, ...]],
) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    union = len(left) + len(right) - intersection
    return intersection / union


def _extract_entries(
    records: Sequence[Any],
    *,
    text_fields: tuple[str, ...],
    id_field: str,
    normalize: bool,
    min_chars: int,
    ngram_size: int,
) -> list[_Entry]:
    entries: list[_Entry] = []
    for record_index, record in enumerate(records):
        if isinstance(record, Mapping):
            record_id = _record_id(record, record_index, id_field)
            raw_values: list[tuple[str, str]] = []
            for field in text_fields:
                if field not in record:
                    continue
                raw = record[field]
                if raw is None:
                    continue
                raw_text = raw if isinstance(raw, str) else str(raw)
                raw_values.append((field, raw_text))
        elif record is None:
            continue
        else:
            raw_text = record if isinstance(record, str) else str(record)
            record_id = str(record_index)
            raw_values = [(_PLAIN_FIELD, raw_text)]

        for field, raw_text in raw_values:
            prepared = _prepare_text(raw_text, normalize)
            if prepared is None or len(prepared) < min_chars:
                continue
            entries.append(
                _Entry(
                    record_index=record_index,
                    record_id=record_id,
                    field=field,
                    text=prepared,
                    shingles=_word_ngrams(prepared, ngram_size),
                )
            )
    return entries


class DedupGate:
    """Reject exact and near-duplicate records in a batch.

    Text fields are normalized with :func:`normalize_text` when ``normalize`` is
    true (NFKC, lowercase, whitespace collapse); otherwise exact comparison uses
    the raw text. Duplicate detection uses normalized/raw text equality for exact
    duplicates and word n-gram Jaccard similarity for near duplicates. A shingle
    index prunes candidate pairs, then exact Jaccard is verified against
    ``jaccard_threshold``; no approximate similarity is ever reported.

    Missing, empty or whitespace-only texts are ignored. Texts shorter than
    ``min_chars`` (after optional normalization) are ignored. Records with
    multiple configured text fields are compared with other records, never with
    themselves. Optional ``reference_records`` are compared against candidates
    but not reported against each other.

    Error messages include record ids/indexes, field names and similarity scores
    only; raw text is never included.
    """

    def __init__(
        self,
        reference_records: Iterable[Any] | None = None,
        *,
        text_fields: Sequence[str] | str = ("text",),
        id_field: str = "id",
        ngram_size: int = 5,
        jaccard_threshold: float = 0.8,
        normalize: bool = True,
        min_chars: int = 1,
        name: str = "dedup",
    ) -> None:
        if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
            raise ValueError(f"ngram_size must be an integer >= 1, got {ngram_size!r}")
        if (
            isinstance(jaccard_threshold, bool)
            or not isinstance(jaccard_threshold, (int, float))
            or not (0.0 < float(jaccard_threshold) <= 1.0)
        ):
            raise ValueError(
                f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}"
            )
        if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
            raise ValueError(f"min_chars must be an integer >= 0, got {min_chars!r}")
        if not isinstance(normalize, bool):
            raise ValueError(f"normalize must be a bool, got {normalize!r}")
        if not isinstance(id_field, str) or not id_field.strip():
            raise ValueError("id_field must be a non-empty string")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")

        self.text_fields = _as_text_fields(text_fields)
        self.id_field = id_field
        self.ngram_size = ngram_size
        self.jaccard_threshold = float(jaccard_threshold)
        self.normalize = normalize
        self.min_chars = min_chars
        self.name = name

        if reference_records is None:
            reference_list: list[Any] = []
        elif isinstance(reference_records, (str, bytes, bytearray)):
            raise TypeError("reference_records must be an iterable of records")
        else:
            try:
                reference_list = list(reference_records)
            except TypeError:
                raise TypeError("reference_records must be an iterable of records") from None
        self.reference_count = len(reference_list)
        self._reference_entries = _extract_entries(
            reference_list,
            text_fields=self.text_fields,
            id_field=self.id_field,
            normalize=self.normalize,
            min_chars=self.min_chars,
            ngram_size=self.ngram_size,
        )
        self._reference_exact: dict[str, list[int]] = {}
        self._reference_index: dict[tuple[str, ...], list[int]] = {}
        for entry_index, entry in enumerate(self._reference_entries):
            self._reference_exact.setdefault(entry.text, []).append(entry_index)
            for shingle in entry.shingles:
                self._reference_index.setdefault(shingle, []).append(entry_index)

    @staticmethod
    def _error_message(
        label: str,
        similarity: float,
        entry: _Entry,
        other: _Entry,
        *,
        reference: bool,
    ) -> str:
        if reference:
            return (
                f"{label} (jaccard={similarity:.3f}): record {entry.record_id!r} "
                f"field {entry.field!r} matches reference {other.record_id!r} "
                f"field {other.field!r}"
            )
        return (
            f"{label} (jaccard={similarity:.3f}): record {other.record_id!r} "
            f"field {other.field!r} and record {entry.record_id!r} "
            f"field {entry.field!r}"
        )

    def _match_references(self, entry: _Entry) -> dict[int, tuple[bool, float]]:
        matches: dict[int, tuple[bool, float]] = {}
        for ref_index in self._reference_exact.get(entry.text, ()):
            matches[ref_index] = (True, 1.0)
        if entry.shingles:
            candidate_indices: set[int] = set()
            for shingle in entry.shingles:
                postings = self._reference_index.get(shingle)
                if postings:
                    candidate_indices.update(postings)
            entry_shingles = len(entry.shingles)
            for ref_index in candidate_indices:
                if ref_index in matches:
                    continue
                other = self._reference_entries[ref_index]
                if not other.shingles or other.text == entry.text:
                    continue
                other_shingles = len(other.shingles)
                if min(entry_shingles, other_shingles) / max(entry_shingles, other_shingles) < self.jaccard_threshold:
                    continue
                similarity = _jaccard(entry.shingles, other.shingles)
                if similarity >= self.jaccard_threshold:
                    matches[ref_index] = (False, similarity)
        return matches

    def _prefix_shingles(
        self,
        shingles: frozenset[tuple[str, ...]],
        document_frequency: Mapping[tuple[str, ...], int],
    ) -> tuple[tuple[str, ...], ...]:
        """Return a deterministic Jaccard-safe index prefix for a shingle set."""
        if not shingles:
            return ()
        ordered = sorted(
            shingles,
            key=lambda item: (document_frequency.get(item, 0), item),
        )
        count = len(ordered)
        prefix_length = count - math.floor(self.jaccard_threshold * count) + 1
        if prefix_length < 1:
            prefix_length = 1
        elif prefix_length > count:
            prefix_length = count
        return tuple(ordered[:prefix_length])

    def check(self, candidates: Iterable[Any]) -> GateResult:
        candidate_list = list(candidates)
        entries = _extract_entries(
            candidate_list,
            text_fields=self.text_fields,
            id_field=self.id_field,
            normalize=self.normalize,
            min_chars=self.min_chars,
            ngram_size=self.ngram_size,
        )

        # Global shingle frequencies make prefix filtering deterministic and
        # Jaccard-safe: any pair at or above the threshold shares a prefix shingle.
        document_frequency: dict[tuple[str, ...], int] = {}
        for entry in entries:
            for shingle in entry.shingles:
                document_frequency[shingle] = document_frequency.get(shingle, 0) + 1

        errors: list[str] = []
        exact_count = 0
        near_count = 0
        prior_entries: list[_Entry] = []
        prior_exact: dict[str, list[int]] = {}
        prior_index: dict[tuple[str, ...], list[int]] = {}

        for entry in entries:
            matches: dict[int, tuple[bool, float]] = {}
            for prior_index_number in prior_exact.get(entry.text, ()):
                other = prior_entries[prior_index_number]
                if other.record_index == entry.record_index:
                    continue
                matches[prior_index_number] = (True, 1.0)

            entry_prefix = self._prefix_shingles(entry.shingles, document_frequency)
            if entry_prefix:
                candidate_indices: set[int] = set()
                for shingle in entry_prefix:
                    postings = prior_index.get(shingle)
                    if postings:
                        candidate_indices.update(postings)
                entry_shingles = len(entry.shingles)
                for prior_index_number in candidate_indices:
                    if prior_index_number in matches:
                        continue
                    other = prior_entries[prior_index_number]
                    if other.record_index == entry.record_index:
                        continue
                    if not other.shingles or other.text == entry.text:
                        continue
                    other_shingles = len(other.shingles)
                    if (
                        min(entry_shingles, other_shingles) / max(entry_shingles, other_shingles)
                        < self.jaccard_threshold
                    ):
                        continue
                    similarity = _jaccard(entry.shingles, other.shingles)
                    if similarity >= self.jaccard_threshold:
                        matches[prior_index_number] = (False, similarity)

            for prior_index_number in sorted(matches):
                is_exact, similarity = matches[prior_index_number]
                other = prior_entries[prior_index_number]
                if is_exact:
                    exact_count += 1
                    errors.append(
                        self._error_message(
                            "exact duplicate", 1.0, entry, other, reference=False
                        )
                    )
                else:
                    near_count += 1
                    errors.append(
                        self._error_message(
                            "near duplicate", similarity, entry, other, reference=False
                        )
                    )

            reference_matches = self._match_references(entry)
            for ref_index in sorted(reference_matches):
                is_exact, similarity = reference_matches[ref_index]
                other = self._reference_entries[ref_index]
                if is_exact:
                    exact_count += 1
                    errors.append(
                        self._error_message(
                            "exact duplicate", 1.0, entry, other, reference=True
                        )
                    )
                else:
                    near_count += 1
                    errors.append(
                        self._error_message(
                            "near duplicate", similarity, entry, other, reference=True
                        )
                    )

            current_index = len(prior_entries)
            prior_entries.append(entry)
            prior_exact.setdefault(entry.text, []).append(current_index)
            for shingle in entry_prefix:
                prior_index.setdefault(shingle, []).append(current_index)

        stats = {
            "records": len(candidate_list),
            "duplicate_pairs": exact_count + near_count,
            "exact_duplicates": exact_count,
            "near_duplicates": near_count,
        }
        return result(self.name, errors, stats)

    def __call__(self, candidates: Iterable[Any]) -> GateResult:
        return self.check(candidates)

    def require(self, candidates: Iterable[Any]) -> GateResult:
        return self.check(candidates).require()


NearDuplicateGate = DedupGate

__all__ = [
    "DedupGate",
    "NearDuplicateGate",
]
