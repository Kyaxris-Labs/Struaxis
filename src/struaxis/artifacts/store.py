"""Local content-addressed artifact store with safe reference resolution."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import stat
import tempfile
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from struaxis.artifacts.refs import (
    ArtifactRef,
    _hash_file_with_size,
    canonical_json_bytes,
    guess_media_type,
    is_valid_sha256,
    sha256_bytes,
)
from struaxis.core.errors import (
    ArtifactCorruptError,
    ArtifactError,
    ArtifactMissingError,
)

_CHUNK_SIZE = 1024 * 1024
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _unlink_quiet(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to ``target`` via a same-directory temp file + replace."""

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        _unlink_quiet(tmp)
        raise


def _matches_file(path: Path, sha256: str, size: int) -> bool:
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            return False
        actual_sha, actual_size = _hash_file_with_size(path)
    except OSError:
        return False
    return actual_size == size and actual_sha == sha256


def _coerce_ref(ref: ArtifactRef | Mapping[str, Any]) -> ArtifactRef:
    if isinstance(ref, ArtifactRef):
        return ref
    if isinstance(ref, Mapping):
        return ArtifactRef.from_dict(ref)
    raise TypeError(f"expected ArtifactRef or mapping, got {type(ref).__name__}")


def _relative_reference_path(source: Path, base: Path) -> str:
    try:
        source_abs = source.resolve(strict=True)
    except OSError as exc:
        raise ArtifactMissingError(f"reference file is missing or unreadable: {source}") from exc
    base_abs = base.resolve(strict=False)
    try:
        relative = source_abs.relative_to(base_abs)
    except ValueError as exc:
        raise ValueError(
            f"reference file {source} is outside workspace {base}; pass relative_to=... "
            "or configure ArtifactStore(workspace=...)"
        ) from exc
    if not relative.parts or relative == Path("."):
        raise ValueError(
            f"reference file {source} must be a file inside workspace {base}, not the workspace itself"
        )
    return relative.as_posix()


class ArtifactStore:
    """Content-addressed blob store rooted at ``<root>/sha256/<first2>/<sha256>``."""

    def __init__(self, root: Path | str, workspace: Path | str | None = None) -> None:
        self.root = Path(root)
        self.workspace = Path(workspace) if workspace is not None else None
        self._cas_root = self.root / "sha256"
        self._lock = threading.RLock()

    # -- paths --------------------------------------------------------------

    def blob_path(self, sha: str) -> Path:
        """Return the CAS blob path for a lowercase SHA-256 hex digest."""

        if not is_valid_sha256(sha):
            raise ValueError(f"sha must be 64 lowercase hex characters, got {sha!r}")
        return self._cas_root / sha[:2] / sha

    # -- inspection / garbage collection ------------------------------------

    def _scan_cas_blobs(self) -> tuple[list[dict[str, Any]], int]:
        """Return ``(blobs, ignored_entries)`` for valid CAS blob files.

        Only regular, non-symlink files named by 64 lowercase hex characters
        directly under a matching two-character prefix directory are treated as
        CAS blobs. Temporary files, malformed names, nested directories and
        symlinks are ignored (and never deleted).
        """

        blobs: list[dict[str, Any]] = []
        ignored = 0
        cas_root = self._cas_root
        try:
            root_is_dir = cas_root.is_dir() and not cas_root.is_symlink()
        except OSError:
            return blobs, ignored
        if not root_is_dir:
            return blobs, ignored
        try:
            with os.scandir(cas_root) as iterator:
                prefix_entries = list(iterator)
        except OSError:
            return blobs, ignored

        for prefix_entry in prefix_entries:
            prefix = prefix_entry.name
            if len(prefix) != 2 or any(ch not in "0123456789abcdef" for ch in prefix):
                ignored += 1
                continue
            try:
                if not prefix_entry.is_dir(follow_symlinks=False):
                    ignored += 1
                    continue
            except OSError:
                ignored += 1
                continue
            try:
                with os.scandir(prefix_entry.path) as children:
                    child_entries = list(children)
            except OSError:
                ignored += 1
                continue
            for child in child_entries:
                name = child.name
                try:
                    is_regular = child.is_file(follow_symlinks=False)
                except OSError:
                    is_regular = False
                if not is_regular or not is_valid_sha256(name) or name[:2] != prefix:
                    ignored += 1
                    continue
                try:
                    size = int(child.stat(follow_symlinks=False).st_size)
                except OSError:
                    ignored += 1
                    continue
                blobs.append(
                    {
                        "sha256": name,
                        "size": size,
                        "path": str(Path(child.path)),
                    }
                )
        blobs.sort(key=lambda item: item["sha256"])
        return blobs, ignored

    def list_cas_blobs(self) -> list[dict[str, Any]]:
        """List valid CAS blobs with ``sha256``, ``size`` and ``path`` fields."""

        blobs, _ = self._scan_cas_blobs()
        return [dict(blob) for blob in blobs]

    def cas_stats(self) -> dict[str, Any]:
        """Return counts and bytes for valid CAS blobs and ignored entries."""

        blobs, ignored = self._scan_cas_blobs()
        return {
            "blobs": len(blobs),
            "bytes": sum(int(blob["size"]) for blob in blobs),
            "ignored": ignored,
            "root": str(self._cas_root),
        }

    def verify_cas(self) -> dict[str, Any]:
        """Verify every valid CAS blob matches its filename SHA-256 and size.

        Unreadable or mismatched blobs are reported in ``corrupt`` without
        raising, so callers can inspect partial damage.
        """

        blobs, ignored = self._scan_cas_blobs()
        corrupt: list[dict[str, Any]] = []
        for blob in blobs:
            sha = blob["sha256"]
            path = Path(blob["path"])
            expected_size = int(blob["size"])
            try:
                actual_sha, actual_size = _hash_file_with_size(path)
            except OSError as exc:
                corrupt.append(
                    {
                        "sha256": sha,
                        "path": str(path),
                        "size": expected_size,
                        "actual_sha256": None,
                        "actual_size": None,
                        "reason": f"unreadable: {exc}",
                    }
                )
                continue
            if actual_sha != sha or actual_size != expected_size:
                corrupt.append(
                    {
                        "sha256": sha,
                        "path": str(path),
                        "size": expected_size,
                        "actual_sha256": actual_sha,
                        "actual_size": actual_size,
                        "reason": "sha256/size mismatch",
                    }
                )
        return {
            "ok": not corrupt,
            "checked": len(blobs),
            "valid": len(blobs) - len(corrupt),
            "corrupt": corrupt,
            "corrupt_hashes": sorted(item["sha256"] for item in corrupt),
            "ignored": ignored,
        }

    def garbage_collect(
        self,
        live_sha256: Iterable[str],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Delete valid CAS blobs whose digest is not in ``live_sha256``.

        Invalid or temporary entries are ignored and never deleted. With
        ``dry_run=True`` nothing is removed; ``unreferenced`` /
        ``unreferenced_bytes`` report what would be reclaimed while
        ``deleted`` / ``freed_bytes`` stay zero.
        """

        if isinstance(live_sha256, str):
            live = {live_sha256}
        else:
            live = {item for item in live_sha256 if isinstance(item, str)}

        with self._lock:
            blobs, ignored = self._scan_cas_blobs()
            kept = 0
            candidates: list[dict[str, Any]] = []
            for blob in blobs:
                if blob["sha256"] in live:
                    kept += 1
                else:
                    candidates.append(blob)

            unreferenced_bytes = sum(int(blob["size"]) for blob in candidates)
            deleted_hashes: list[str] = []
            freed_bytes = 0
            errors: list[dict[str, str]] = []
            prefixes: set[str] = set()
            if not dry_run:
                for blob in candidates:
                    sha = blob["sha256"]
                    path = Path(blob["path"])
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        errors.append({"sha256": sha, "path": str(path), "error": str(exc)})
                        continue
                    deleted_hashes.append(sha)
                    freed_bytes += int(blob["size"])
                    prefixes.add(sha[:2])
                for prefix in sorted(prefixes):
                    with contextlib.suppress(OSError):
                        (self._cas_root / prefix).rmdir()
            return {
                "dry_run": bool(dry_run),
                "scanned": len(blobs),
                "kept": kept,
                "unreferenced": len(candidates),
                "deleted": len(deleted_hashes),
                "freed_bytes": freed_bytes,
                "unreferenced_bytes": unreferenced_bytes,
                "ignored": ignored,
                "deleted_hashes": sorted(deleted_hashes),
                "unreferenced_hashes": sorted(blob["sha256"] for blob in candidates),
                "errors": errors,
            }

    # -- writing ------------------------------------------------------------

    def _store_file_in_cas_locked(self, source: Path) -> tuple[str, int]:
        self._cas_root.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".incoming-", suffix=".tmp", dir=self._cas_root)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out, source.open("rb") as src:
                digest = hashlib.sha256()
                size = 0
                while True:
                    chunk = src.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
                out.flush()
                os.fsync(out.fileno())
            sha = digest.hexdigest()
            dest = self.blob_path(sha)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if _matches_file(dest, sha, size):
                _unlink_quiet(tmp)
            else:
                os.replace(tmp, dest)
            if not _matches_file(dest, sha, size):
                raise ArtifactCorruptError(f"stored artifact blob failed verification: {dest}")
            return sha, size
        except BaseException:
            _unlink_quiet(tmp)
            raise

    def put_bytes(
        self,
        data: bytes,
        *,
        logical_name: str | None = None,
        media_type: str = "application/octet-stream",
        meta: Mapping[str, Any] | None = None,
    ) -> ArtifactRef:
        """Store bytes in the CAS and return an :class:`ArtifactRef`."""

        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        if not isinstance(data, bytes):
            raise TypeError(f"put_bytes expects bytes-like data, got {type(data).__name__}")
        sha = sha256_bytes(data)
        size = len(data)
        ref = ArtifactRef(
            sha256=sha,
            size=size,
            media_type=media_type,
            logical_name=logical_name,
            relative_path=None,
            storage="cas",
            meta=meta if meta is not None else {},
        )
        dest = self.blob_path(sha)
        with self._lock:
            if not _matches_file(dest, sha, size):
                _atomic_write_bytes(dest, data)
        return ref

    def put_json(
        self,
        value: Any,
        *,
        logical_name: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> ArtifactRef:
        """Store a value as canonical JSON and return an :class:`ArtifactRef`."""

        data = canonical_json_bytes(value)
        return self.put_bytes(
            data,
            logical_name=logical_name,
            media_type="application/json",
            meta=meta,
        )

    def put_file(
        self,
        path: Path | str,
        *,
        logical_name: str | None = None,
        media_type: str | None = None,
        reference: bool = False,
        relative_to: Path | str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> ArtifactRef:
        """Store a file in the CAS, or record it as a workspace reference.

        With ``reference=True`` the file is hashed and recorded with a
        workspace-relative POSIX path (relative to ``relative_to`` or the
        store's ``workspace``) and is not copied into the CAS.
        """

        source = Path(path)
        if not source.is_file():
            raise ArtifactMissingError(f"artifact source file is missing: {source}")
        resolved_media = media_type if media_type is not None else guess_media_type(source)
        ref_meta = meta if meta is not None else {}

        if reference:
            base = Path(relative_to) if relative_to is not None else self.workspace
            if base is None:
                raise ValueError(
                    "reference artifact requires a workspace: pass relative_to=... or construct "
                    "ArtifactStore(workspace=...)"
                )
            relative_path = _relative_reference_path(source, base)
            sha, size = _hash_file_with_size(source)
            return ArtifactRef(
                sha256=sha,
                size=size,
                media_type=resolved_media,
                logical_name=logical_name,
                relative_path=relative_path,
                storage="reference",
                meta=ref_meta,
            )

        with self._lock:
            sha, size = self._store_file_in_cas_locked(source)
        return ArtifactRef(
            sha256=sha,
            size=size,
            media_type=resolved_media,
            logical_name=logical_name,
            relative_path=None,
            storage="cas",
            meta=ref_meta,
        )

    # -- resolving / reading ------------------------------------------------

    def resolve(
        self,
        ref: ArtifactRef | Mapping[str, Any],
        *,
        workspace: Path | str | None = None,
    ) -> Path:
        """Return the filesystem path for a CAS blob or a safe reference path."""

        artifact = _coerce_ref(ref)
        if artifact.storage == "cas":
            return self.blob_path(artifact.sha256)

        relative = artifact.relative_path
        if not isinstance(relative, str) or not relative or relative in (".", "./"):
            raise ArtifactError(
                f"reference artifact {artifact.sha256} has no usable relative_path"
            )
        if "\\" in relative:
            raise ArtifactError(
                f"unsafe reference relative_path {relative!r}: backslashes are not allowed"
            )
        if (
            relative.startswith("/")
            or _DRIVE_RE.match(relative)
            or Path(relative).is_absolute()
            or PurePosixPath(relative).is_absolute()
        ):
            raise ArtifactError(
                f"unsafe reference relative_path {relative!r}: absolute paths are not allowed"
            )
        posix_parts = PurePosixPath(relative).parts
        if any(part == ".." for part in posix_parts) or any(
            part == ".." for part in Path(relative).parts
        ):
            raise ArtifactError(
                f"unsafe reference relative_path {relative!r}: '..' components are not allowed"
            )

        base = Path(workspace) if workspace is not None else self.workspace
        if base is None:
            raise ArtifactError(
                f"cannot resolve reference artifact {relative!r} without a workspace; "
                "pass workspace=... or configure ArtifactStore(workspace=...)"
            )
        base_abs = base.resolve(strict=False)
        try:
            candidate_abs = (base / relative).resolve(strict=False)
        except OSError as exc:
            raise ArtifactError(
                f"cannot resolve reference artifact path {relative!r}: {exc}"
            ) from exc
        if candidate_abs == base_abs or not candidate_abs.is_relative_to(base_abs):
            raise ArtifactError(f"reference path {relative!r} escapes workspace {base}")
        return candidate_abs

    def _read_verified(self, path: Path, artifact: ArtifactRef) -> bytes:
        if not path.is_file():
            raise ArtifactMissingError(f"artifact {artifact.sha256} is missing at {path}")
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactMissingError(
                f"artifact {artifact.sha256} is missing at {path}"
            ) from exc
        except OSError as exc:
            raise ArtifactError(f"cannot read artifact {artifact.sha256} at {path}: {exc}") from exc
        actual_sha = sha256_bytes(data)
        if len(data) != artifact.size or actual_sha != artifact.sha256:
            raise ArtifactCorruptError(
                f"artifact at {path} is corrupt: expected sha256={artifact.sha256} "
                f"size={artifact.size}, got sha256={actual_sha} size={len(data)}"
            )
        return data

    def read_bytes(
        self,
        ref: ArtifactRef | Mapping[str, Any],
        *,
        workspace: Path | str | None = None,
    ) -> bytes:
        """Read and verify artifact bytes.

        Raises :class:`ArtifactMissingError` when absent and
        :class:`ArtifactCorruptError` when the hash or size does not match.
        """

        artifact = _coerce_ref(ref)
        path = self.resolve(artifact, workspace=workspace)
        return self._read_verified(path, artifact)

    def verify(
        self,
        ref: ArtifactRef | Mapping[str, Any],
        *,
        workspace: Path | str | None = None,
    ) -> bool:
        """Return True iff the artifact exists and matches its recorded hash/size."""

        artifact = _coerce_ref(ref)
        path = self.resolve(artifact, workspace=workspace)
        if not path.is_file():
            return False
        return _matches_file(path, artifact.sha256, artifact.size)

    def exists(
        self,
        ref: ArtifactRef | Mapping[str, Any],
        *,
        workspace: Path | str | None = None,
    ) -> bool:
        """Alias for :meth:`verify`."""

        return self.verify(ref, workspace=workspace)

    def materialize(
        self,
        ref: ArtifactRef | Mapping[str, Any],
        target: Path | str,
        *,
        workspace: Path | str | None = None,
    ) -> Path:
        """Ensure ``target`` contains the verified artifact bytes.

        An existing target with the correct hash is left untouched. Missing or
        corrupt targets are replaced atomically from the CAS blob or reference
        file and verified after writing.
        """

        artifact = _coerce_ref(ref)
        target_path = Path(target)
        source = self.resolve(artifact, workspace=workspace)
        with self._lock:
            if target_path.exists() and not target_path.is_file():
                raise ArtifactError(f"artifact target is not a regular file: {target_path}")
            if target_path.is_file() and _matches_file(
                target_path, artifact.sha256, artifact.size
            ):
                return target_path
            data = self._read_verified(source, artifact)
            _atomic_write_bytes(target_path, data)
            if not _matches_file(target_path, artifact.sha256, artifact.size):
                raise ArtifactCorruptError(
                    f"materialized artifact {target_path} failed verification"
                )
        return target_path
