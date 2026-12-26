"""Artifact references and deterministic hashing helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHUNK_SIZE = 1024 * 1024

_VALID_STORAGE = ("cas", "reference")

_MEDIA_TYPES = {
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".ndjson": "application/x-ndjson",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".toml": "application/toml",
    ".xml": "application/xml",
    ".html": "text/html",
    ".htm": "text/html",
    ".bin": "application/octet-stream",
}


def is_valid_sha256(value: object) -> bool:
    """Return True when ``value`` is exactly 64 lowercase hex characters."""

    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of bytes-like ``data``."""

    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"sha256_bytes expects bytes-like data, got {type(data).__name__}")
    return hashlib.sha256(data).hexdigest()


def _hash_file_with_size(path: Path | str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def sha256_file(path: Path | str) -> str:
    """Return the lowercase SHA-256 hex digest of a file, streamed in chunks."""

    return _hash_file_with_size(path)[0]


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize ``value`` as canonical UTF-8 JSON.

    Keys are sorted, separators are compact (``,`` and ``:``), non-ASCII text
    is kept as UTF-8, and NaN/Infinity values are rejected.
    """

    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def hash_json(value: Any) -> str:
    """Return the SHA-256 digest of the canonical JSON encoding of ``value``."""

    return sha256_bytes(canonical_json_bytes(value))


def guess_media_type(path: Path | str) -> str:
    """Best-effort media type guess from a path suffix, with a binary fallback."""

    suffix = Path(path).suffix.lower()
    if suffix in _MEDIA_TYPES:
        return _MEDIA_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


@dataclass(frozen=True)
class ArtifactRef:
    """Immutable reference to a content-addressed or workspace-relative artifact.

    ``storage="cas"`` points at a blob in the local content-addressed store.
    ``storage="reference"`` records a workspace-relative POSIX ``relative_path``
    whose bytes are hashed but not copied into the CAS.
    """

    sha256: str
    size: int
    media_type: str = "application/octet-stream"
    logical_name: str | None = None
    relative_path: str | None = None
    storage: str = "cas"
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_valid_sha256(self.sha256):
            raise ValueError(
                f"sha256 must be 64 lowercase hex characters, got {self.sha256!r}"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ValueError(f"size must be a non-negative integer, got {self.size!r}")
        if not isinstance(self.media_type, str) or not self.media_type:
            raise ValueError(f"media_type must be a non-empty string, got {self.media_type!r}")
        if self.logical_name is not None and not isinstance(self.logical_name, str):
            raise ValueError(f"logical_name must be a string or None, got {self.logical_name!r}")
        if self.relative_path is not None and not isinstance(self.relative_path, str):
            raise ValueError(
                f"relative_path must be a string or None, got {self.relative_path!r}"
            )
        if self.storage not in _VALID_STORAGE:
            raise ValueError(
                f"storage must be one of {_VALID_STORAGE}, got {self.storage!r}"
            )
        if self.meta is None:
            object.__setattr__(self, "meta", {})
        elif not isinstance(self.meta, Mapping):
            raise ValueError(f"meta must be a mapping, got {type(self.meta).__name__}")
        else:
            object.__setattr__(self, "meta", dict(self.meta))

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable mapping of all fields."""

        return {
            "sha256": self.sha256,
            "size": self.size,
            "media_type": self.media_type,
            "logical_name": self.logical_name,
            "relative_path": self.relative_path,
            "storage": self.storage,
            "meta": copy.deepcopy(dict(self.meta)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | ArtifactRef) -> ArtifactRef:
        """Build an :class:`ArtifactRef` from a mapping (or pass one through)."""

        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(
                f"ArtifactRef.from_dict expected a mapping, got {type(data).__name__}"
            )
        missing = [key for key in ("sha256", "size") if key not in data]
        if missing:
            raise ValueError(
                "artifact ref is missing required field(s): " + ", ".join(missing)
            )
        meta = data.get("meta")
        if meta is None:
            meta = {}
        elif not isinstance(meta, Mapping):
            raise ValueError(f"artifact ref meta must be a mapping, got {type(meta).__name__}")
        return cls(
            sha256=data["sha256"],
            size=data["size"],
            media_type=data.get("media_type", "application/octet-stream"),
            logical_name=data.get("logical_name"),
            relative_path=data.get("relative_path"),
            storage=data.get("storage", "cas"),
            meta=meta,
        )
