"""Frozen-file SHA-256 hash lock gate."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from struaxis.adapters.gates.base import GateResult, result

_HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path | str) -> str:
    """Return the lowercase SHA-256 hex digest of a file, streaming its bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_manifest_entry(path: Any, expected_hash: Any) -> tuple[str, str]:
    if not isinstance(path, str) or not path:
        raise ValueError(f"hash lock path must be a non-empty string, got {path!r}")
    if not isinstance(expected_hash, str) or not _HASH_RE.fullmatch(expected_hash):
        raise ValueError(
            f"hash lock for {path!r} must be a 64-character hex sha256, got {expected_hash!r}"
        )
    return path, expected_hash.lower()


def _normalize_expected(
    expected: Mapping[str, str] | Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    if isinstance(expected, Mapping):
        raw_items: list[Any] = list(expected.items())
    elif isinstance(expected, (str, bytes, bytearray)):
        raise TypeError("expected must be a mapping or sequence of (path, sha256) pairs")
    else:
        try:
            raw_items = list(expected)
        except TypeError as exc:
            raise TypeError(
                "expected must be a mapping or sequence of (path, sha256) pairs"
            ) from exc
        normalized_items: list[tuple[Any, Any]] = []
        for item in raw_items:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"hash lock entries must be (path, sha256) pairs, got {item!r}")
            normalized_items.append((item[0], item[1]))
        raw_items = normalized_items
    return [_validate_manifest_entry(path, digest) for path, digest in raw_items]


def load_hash_manifest(path: Path | str) -> dict[str, str]:
    """Load a JSON object mapping file paths to 64-hex SHA-256 digests."""
    manifest_path = Path(path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("hash manifest must be a JSON object mapping paths to sha256 digests")
    return dict(_normalize_expected(data))


class HashLockGate:
    """Verify frozen files are present and match expected SHA-256 digests.

    The gate only reads files. It never creates, writes or modifies anything.
    Relative paths are joined to ``base_dir`` when one is configured; absolute
    paths are used as given.
    """

    def __init__(
        self,
        expected: Mapping[str, str] | Sequence[tuple[str, str]],
        *,
        base_dir: Path | str | None = None,
        name: str = "hash_lock",
    ) -> None:
        self.expected = _normalize_expected(expected)
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.name = name

    def _resolve(self, relative: str) -> Path:
        path = Path(relative)
        if self.base_dir is not None and not path.is_absolute():
            return self.base_dir / path
        return path

    def check(self) -> GateResult:
        errors: list[str] = []
        missing = 0
        mismatched = 0
        for relative, expected_hash in self.expected:
            path = self._resolve(relative)
            if not path.is_file():
                missing += 1
                errors.append(f"{relative}: missing file")
                continue
            actual = sha256_file(path)
            if actual != expected_hash:
                mismatched += 1
                errors.append(
                    f"{relative}: sha256 mismatch (expected {expected_hash}, got {actual})"
                )
        stats = {
            "checked": len(self.expected),
            "missing": missing,
            "mismatched": mismatched,
        }
        return result(self.name, errors, stats)

    def __call__(self) -> GateResult:
        return self.check()

    def require(self) -> GateResult:
        return self.check().require()
