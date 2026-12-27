"""Hugging Face Hub adapter with an optional, lazily imported huggingface_hub dependency."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text, redact_value

_HASH_CHUNK_SIZE = 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_REPO_TYPES = frozenset({"model", "dataset", "space", "kernel"})
_HF_INSTALL_HINT = (
    "The Hugging Face adapter requires the optional 'huggingface_hub' package. "
    "Install it with: pip install 'struaxis[hf]'"
)


class HuggingFaceError(StruaxisError):
    """Base class for Hugging Face Hub adapter failures."""

    def __init__(self, message: str, *, secrets: Iterable[str] = ()) -> None:
        self.message = redact_text(str(message), secrets)
        super().__init__(self.message)


class HuggingFaceConfigError(HuggingFaceError):
    """Invalid Hugging Face configuration, credentials or request arguments."""


class HuggingFaceDownloadError(HuggingFaceError):
    """A Hugging Face snapshot or file download failed."""


class HuggingFaceUploadError(HuggingFaceError):
    """A Hugging Face repository creation or file upload failed."""


class HuggingFaceIntegrityError(HuggingFaceError):
    """A local file's SHA-256 digest did not match the expected value."""


def _load_huggingface_hub() -> Any:
    """Import huggingface_hub lazily so stdlib-only installs can import this module."""

    try:
        import huggingface_hub
    except ImportError as exc:
        raise AdapterUnavailableError(_HF_INSTALL_HINT) from exc
    return huggingface_hub


def _validate_repo_id(repo_id: Any) -> str:
    if not isinstance(repo_id, str):
        raise HuggingFaceConfigError("repo_id must be a non-empty string")
    value = repo_id.strip()
    if not value or "\x00" in value:
        raise HuggingFaceConfigError("repo_id must be a non-empty string")
    return value


def _validate_repo_type(repo_type: Any) -> str:
    if not isinstance(repo_type, str):
        raise HuggingFaceConfigError("repo_type must be one of: model, dataset, space, kernel")
    value = repo_type.strip().lower()
    if value not in _REPO_TYPES:
        raise HuggingFaceConfigError("repo_type must be one of: model, dataset, space, kernel")
    return value


def _validate_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise HuggingFaceConfigError(f"{name} must be a non-empty string or None")
    return value.strip()


def _validate_repo_path(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise HuggingFaceConfigError(f"{name} must be a non-empty relative path")
    text = value.strip()
    if not text:
        raise HuggingFaceConfigError(f"{name} must be a non-empty relative path")
    if "\x00" in text:
        raise HuggingFaceConfigError(f"{name} contains an invalid null byte")
    if "\\" in text:
        raise HuggingFaceConfigError(f"{name} must use '/' path separators")
    if text.startswith("/"):
        raise HuggingFaceConfigError(f"{name} must be a relative path")
    if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
        raise HuggingFaceConfigError(f"{name} must be a relative path")
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise HuggingFaceConfigError(
            f"{name} must not contain empty, '.' or '..' path segments"
        )
    return text


def _validate_local_dir(local_dir: Any) -> Path:
    if not isinstance(local_dir, (str, os.PathLike)):
        raise HuggingFaceConfigError("local_dir must be a non-empty directory path")
    text = os.fspath(local_dir)
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise HuggingFaceConfigError("local_dir must be a non-empty directory path")
    root = Path(text).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise HuggingFaceConfigError("local_dir must be a directory path")
    return root


def _validate_local_file(local_path: Any) -> Path:
    if not isinstance(local_path, (str, os.PathLike)):
        raise HuggingFaceConfigError("local_path must be a path to an existing file")
    text = os.fspath(local_path)
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise HuggingFaceConfigError("local_path must be a path to an existing file")
    path = Path(text)
    if not path.exists():
        raise HuggingFaceConfigError(f"Local file does not exist: {path}")
    if not path.is_file():
        raise HuggingFaceConfigError(f"local_path must be a regular file: {path}")
    return path


def _validate_patterns(value: Any, name: str) -> Any:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            if not isinstance(item, str):
                raise HuggingFaceConfigError(f"{name} must contain only strings")
        return value
    raise HuggingFaceConfigError(f"{name} must be a string, a list of strings, or None")


def _normalize_sha256(value: Any) -> str:
    if not isinstance(value, str):
        raise HuggingFaceConfigError(
            "expected_sha256 must be a 64-character hexadecimal string"
        )
    text = value.strip()
    if not _SHA256_RE.fullmatch(text):
        raise HuggingFaceConfigError(
            "expected_sha256 must be a 64-character hexadecimal string"
        )
    return text.lower()


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def verify_sha256(path: str | os.PathLike[str], expected_sha256: str) -> str:
    """Verify a local file's SHA-256 and return the lowercase hex digest."""

    expected = _normalize_sha256(expected_sha256)
    if not isinstance(path, (str, os.PathLike)):
        raise HuggingFaceConfigError("path must be a path to a file")
    text = os.fspath(path)
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise HuggingFaceConfigError("path must be a path to a file")
    file_path = Path(text)
    try:
        actual, _ = _sha256_and_size(file_path)
    except OSError as exc:
        raise HuggingFaceError(
            f"Failed to read file for SHA-256 verification: {type(exc).__name__}: {exc}"
        ) from exc
    if actual != expected:
        raise HuggingFaceIntegrityError(
            f"SHA-256 mismatch for {file_path.name!r}: expected {expected}, got {actual}"
        )
    return actual


@dataclass(frozen=True)
class HuggingFaceConfig:
    """Configuration for the Hugging Face Hub adapter.

    ``token_env`` names the environment variable read at request time. Token
    values are never stored on the config or client. When no token is present
    and ``require_token`` is False, read operations are allowed anonymously;
    uploads always require a token. ``require_token=True`` makes anonymous
    reads fail with a configuration error naming only ``token_env``.
    """

    token_env: str = "HF_TOKEN"
    endpoint: str | None = None
    timeout: float = 60.0
    require_token: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.token_env, str) or not self.token_env.strip():
            raise HuggingFaceConfigError("token_env must be a non-empty string")
        if self.endpoint is not None:
            if not isinstance(self.endpoint, str) or not self.endpoint.strip():
                raise HuggingFaceConfigError("endpoint must be an http(s) URL or None")
            endpoint = self.endpoint.strip().rstrip("/")
            parsed = urlsplit(endpoint)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise HuggingFaceConfigError("endpoint must be an http(s) URL or None")
            object.__setattr__(self, "endpoint", endpoint)
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
            raise HuggingFaceConfigError("timeout must be a positive finite number")
        timeout_value = float(self.timeout)
        if not math.isfinite(timeout_value) or timeout_value <= 0:
            raise HuggingFaceConfigError("timeout must be a positive finite number")
        if not isinstance(self.require_token, bool):
            raise HuggingFaceConfigError("require_token must be a bool")

    def resolve_token(
        self,
        environ: Mapping[str, str] | None = None,
        *,
        require: bool = False,
    ) -> str | None:
        """Read the token from the environment at call time.

        Returns None for anonymous reads when allowed; raises
        ``HuggingFaceConfigError`` naming only the environment variable when a
        token is required but missing.
        """

        env = os.environ if environ is None else environ
        raw = env.get(self.token_env)
        token = raw.strip() if isinstance(raw, str) and raw.strip() else None
        if token is None and (self.require_token or require):
            raise HuggingFaceConfigError(
                f"Hugging Face token environment variable {self.token_env!r} "
                "is missing or empty"
            )
        return token


@dataclass(frozen=True)
class FileDigest:
    """Size and SHA-256 digest for one file in a downloaded snapshot.

    ``path`` is the POSIX-style path relative to the snapshot root directory.
    """

    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class SnapshotResult:
    """A deterministic manifest of files downloaded into ``local_dir``."""

    local_dir: Path
    files: tuple[FileDigest, ...]
    total_bytes: int


@dataclass(frozen=True)
class DownloadResult:
    """Metadata for a single downloaded repository file."""

    local_path: Path
    size_bytes: int
    sha256: str
    repo_id: str
    revision: str | None = None


@dataclass(frozen=True)
class UploadResult:
    """Metadata for an explicit single-file upload."""

    repo_id: str
    repo_type: str
    path_in_repo: str
    size_bytes: int
    sha256: str
    revision: str | None = None
    commit_oid: str | None = None
    commit_url: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class RepoInfo:
    """Normalized repository metadata returned by ``repo_info``."""

    repo_id: str
    repo_type: str
    revision: str | None = None
    sha: str | None = None
    private: bool | None = None
    files: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _raw_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        try:
            return dict(vars(value))
        except (TypeError, ValueError):
            return {}
    return {}


def _extract_siblings(info: Any) -> tuple[str, ...]:
    siblings = _get_field(info, "siblings")
    if siblings is None:
        siblings = _get_field(info, "files")
    if not isinstance(siblings, (list, tuple, set, frozenset)):
        return ()
    names: set[str] = set()
    for item in siblings:
        if isinstance(item, str):
            candidate: Any = item
        elif isinstance(item, Mapping):
            candidate = item.get("rfilename")
            if candidate is None:
                candidate = item.get("path")
        else:
            candidate = getattr(item, "rfilename", None)
            if candidate is None:
                candidate = getattr(item, "path", None)
        if candidate is None:
            continue
        text = str(candidate).strip()
        if text:
            names.add(text)
    return tuple(sorted(names))


def _parse_repo_info(
    info: Any,
    *,
    repo_id: str,
    repo_type: str,
    revision: str | None,
    secrets: Iterable[str] = (),
) -> RepoInfo:
    if info is None or isinstance(info, (str, bytes, int, float, list, tuple, set)):
        raise HuggingFaceError(
            f"Unexpected Hugging Face repo_info response for {repo_id!r}",
            secrets=secrets,
        )
    raw = _raw_mapping(info)
    raw_id = _get_field(info, "id")
    resolved_id = (
        str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else repo_id
    )
    raw_sha = _get_field(info, "sha")
    sha = str(raw_sha).strip() if raw_sha is not None and str(raw_sha).strip() else None
    raw_private = _get_field(info, "private")
    private = raw_private if isinstance(raw_private, bool) else None
    files = _extract_siblings(info)
    redacted_raw = redact_value(raw, secrets=secrets)
    if not isinstance(redacted_raw, Mapping):
        redacted_raw = {}
    return RepoInfo(
        repo_id=resolved_id,
        repo_type=repo_type,
        revision=revision,
        sha=sha,
        private=private,
        files=files,
        raw=dict(redacted_raw),
    )


def _commit_raw(commit: Any) -> dict[str, Any]:
    if isinstance(commit, Mapping):
        return dict(commit)
    if hasattr(commit, "__dict__"):
        try:
            return dict(vars(commit))
        except (TypeError, ValueError):
            pass
    raw: dict[str, Any] = {}
    for key in ("commit_url", "oid", "commit_message", "commit_description", "pr_url"):
        value = getattr(commit, key, None)
        if value is not None:
            raw[key] = value
    if not raw and isinstance(commit, str):
        raw["value"] = str(commit)
    return raw


def _normalize_commit_info(
    commit: Any,
    *,
    secrets: Iterable[str] = (),
) -> tuple[str | None, str | None, dict[str, Any]]:
    if commit is None:
        return None, None, {}
    raw_oid = _get_field(commit, "oid")
    if raw_oid is None:
        raw_oid = _get_field(commit, "commit_oid")
    raw_url = _get_field(commit, "commit_url")
    if raw_url is None and isinstance(commit, Mapping):
        raw_url = commit.get("url")
    oid = str(raw_oid).strip() if raw_oid is not None and str(raw_oid).strip() else None
    url = str(raw_url).strip() if raw_url is not None and str(raw_url).strip() else None
    if isinstance(commit, str):
        text = str(commit).strip()
        if url is None and text.startswith(("http://", "https://")):
            url = text
        elif oid is None and url is None and text:
            oid = text
    raw = _commit_raw(commit)
    redacted = redact_value(raw, secrets=secrets)
    return oid, url, dict(redacted) if isinstance(redacted, Mapping) else {}


def _manifest_directory(
    root: Path,
    *,
    secrets: Iterable[str] = (),
) -> tuple[FileDigest, ...]:
    entries: list[FileDigest] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            if current == root and ".cache" in dirnames:
                dirnames.remove(".cache")
            dirnames.sort()
            for name in sorted(filenames):
                candidate = current / name
                try:
                    resolved = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not resolved.is_relative_to(root):
                    continue
                if not resolved.is_file():
                    continue
                sha, size = _sha256_and_size(resolved)
                relative = candidate.relative_to(root).as_posix()
                entries.append(FileDigest(path=relative, size_bytes=size, sha256=sha))
    except OSError as exc:
        raise HuggingFaceDownloadError(
            f"Failed to enumerate snapshot directory: {type(exc).__name__}: {exc}",
            secrets=secrets,
        ) from exc
    entries.sort(key=lambda entry: entry.path)
    return tuple(entries)


class HuggingFaceHubClient:
    """Explicit, single-file-oriented client for the Hugging Face Hub.

    ``token_env`` is read at request time; tokens are never stored on the
    client, shown in reprs, or included in error messages. When no token is
    available and anonymous access is allowed, read calls pass ``token=False``
    to huggingface_hub so credentials saved on disk are not used implicitly.
    Uploads are strict single-file operations and never auto-upload folders or
    intermediate files.
    """

    def __init__(
        self,
        config: HuggingFaceConfig | None = None,
        *,
        api: Any = None,
        snapshot_download: Callable[..., Any] | None = None,
        hf_hub_download: Callable[..., Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if config is None:
            config = HuggingFaceConfig()
        elif not isinstance(config, HuggingFaceConfig):
            raise HuggingFaceConfigError("config must be a HuggingFaceConfig instance")
        for name, fn in (
            ("snapshot_download", snapshot_download),
            ("hf_hub_download", hf_hub_download),
        ):
            if fn is not None and not callable(fn):
                raise HuggingFaceConfigError(f"{name} must be callable or None")
        self.config = config
        self._api = api
        self._owned_api = False
        self._snapshot_download = snapshot_download
        self._hf_hub_download = hf_hub_download
        self._environ = environ

    def __repr__(self) -> str:
        return (
            f"HuggingFaceHubClient(token_env={self.config.token_env!r}, "
            f"endpoint={self.config.endpoint!r}, timeout={self.config.timeout!r}, "
            f"require_token={self.config.require_token!r}, "
            f"api_loaded={self._api is not None})"
        )

    def __enter__(self) -> HuggingFaceHubClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying API client only when it was created by this instance."""

        if not self._owned_api or self._api is None:
            return
        api = self._api
        self._api = None
        self._owned_api = False
        close_fn = getattr(api, "close", None)
        if callable(close_fn):
            close_fn()

    def _token_value(self, *, require_auth: bool = False) -> str | bool:
        token = self.config.resolve_token(self._environ, require=require_auth)
        return False if token is None else token

    @staticmethod
    def _secrets(token: str | bool) -> tuple[str, ...]:
        return (token,) if isinstance(token, str) and token else ()

    def _ensure_api(self) -> Any:
        if self._api is not None:
            return self._api
        module = _load_huggingface_hub()
        api_cls = getattr(module, "HfApi", None)
        if not callable(api_cls):
            raise AdapterUnavailableError(_HF_INSTALL_HINT)
        try:
            if self.config.endpoint is not None:
                self._api = api_cls(endpoint=self.config.endpoint)
            else:
                self._api = api_cls()
        except Exception as exc:
            raise HuggingFaceConfigError(
                "Failed to initialize Hugging Face API client: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self._owned_api = True
        return self._api

    def _ensure_snapshot_download(self) -> Callable[..., Any]:
        if self._snapshot_download is not None:
            return self._snapshot_download
        module = _load_huggingface_hub()
        fn = getattr(module, "snapshot_download", None)
        if not callable(fn):
            raise AdapterUnavailableError(_HF_INSTALL_HINT)
        return fn

    def repo_info(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
    ) -> RepoInfo:
        """Return normalized metadata for a repository, revision or commit."""

        repo = _validate_repo_id(repo_id)
        rtype = _validate_repo_type(repo_type)
        rev = _validate_optional_str(revision, "revision")
        token = self._token_value()
        secrets = self._secrets(token)
        api = self._ensure_api()
        try:
            info = api.repo_info(repo, repo_type=rtype, revision=rev, token=token)
        except HuggingFaceError:
            raise
        except Exception as exc:
            raise HuggingFaceError(
                f"Failed to fetch Hugging Face repo info for {repo!r}: "
                f"{type(exc).__name__}: {exc}",
                secrets=secrets,
            ) from exc
        return _parse_repo_info(
            info,
            repo_id=repo,
            repo_type=rtype,
            revision=rev,
            secrets=secrets,
        )

    def download_snapshot(
        self,
        repo_id: str,
        local_dir: str | os.PathLike[str],
        *,
        repo_type: str = "model",
        revision: str | None = None,
        allow_patterns: str | list[str] | tuple[str, ...] | None = None,
        ignore_patterns: str | list[str] | tuple[str, ...] | None = None,
    ) -> SnapshotResult:
        """Download a repository snapshot into ``local_dir`` and return its manifest.

        Hugging Face metadata under the root ``.cache`` directory is excluded
        from the manifest, and only regular files resolving inside
        ``local_dir`` are included. Entries are sorted by their POSIX-style
        path relative to ``local_dir``.
        """

        repo = _validate_repo_id(repo_id)
        root = _validate_local_dir(local_dir)
        rtype = _validate_repo_type(repo_type)
        rev = _validate_optional_str(revision, "revision")
        allow = _validate_patterns(allow_patterns, "allow_patterns")
        ignore = _validate_patterns(ignore_patterns, "ignore_patterns")
        token = self._token_value()
        secrets = self._secrets(token)
        download = self._ensure_snapshot_download()
        kwargs: dict[str, Any] = {
            "repo_id": repo,
            "local_dir": str(root),
            "repo_type": rtype,
            "revision": rev,
            "allow_patterns": allow,
            "ignore_patterns": ignore,
            "token": token,
        }
        if self.config.endpoint is not None:
            kwargs["endpoint"] = self.config.endpoint
        try:
            download(**kwargs)
        except HuggingFaceError:
            raise
        except Exception as exc:
            raise HuggingFaceDownloadError(
                f"Failed to download Hugging Face snapshot for {repo!r}: "
                f"{type(exc).__name__}: {exc}",
                secrets=secrets,
            ) from exc
        if not root.is_dir():
            raise HuggingFaceDownloadError(
                f"Snapshot download for {repo!r} did not create a local directory",
                secrets=secrets,
            )
        files = _manifest_directory(root, secrets=secrets)
        return SnapshotResult(
            local_dir=root,
            files=files,
            total_bytes=sum(entry.size_bytes for entry in files),
        )

    def download_file(
        self,
        repo_id: str,
        filename: str,
        local_dir: str | os.PathLike[str],
        *,
        repo_type: str = "model",
        revision: str | None = None,
        expected_sha256: str | None = None,
    ) -> DownloadResult:
        """Download one repository file into ``local_dir``.

        When ``hf_hub_download`` was injected it is used directly; otherwise
        ``snapshot_download`` is called with ``allow_patterns=[filename]``.
        The resolved local path must stay under ``local_dir``. If
        ``expected_sha256`` does not match, the downloaded file is removed on
        a best-effort basis before ``HuggingFaceIntegrityError`` is raised.
        """

        repo = _validate_repo_id(repo_id)
        relative = _validate_repo_path(filename, "filename")
        root = _validate_local_dir(local_dir)
        rtype = _validate_repo_type(repo_type)
        rev = _validate_optional_str(revision, "revision")
        expected = None if expected_sha256 is None else _normalize_sha256(expected_sha256)
        token = self._token_value()
        secrets = self._secrets(token)
        if self._hf_hub_download is not None:
            kwargs: dict[str, Any] = {
                "repo_id": repo,
                "filename": relative,
                "local_dir": str(root),
                "repo_type": rtype,
                "revision": rev,
                "token": token,
            }
            if self.config.endpoint is not None:
                kwargs["endpoint"] = self.config.endpoint
            try:
                returned = self._hf_hub_download(**kwargs)
            except HuggingFaceError:
                raise
            except Exception as exc:
                raise HuggingFaceDownloadError(
                    f"Failed to download Hugging Face file {relative!r} "
                    f"from {repo!r}: {type(exc).__name__}: {exc}",
                    secrets=secrets,
                ) from exc
            if isinstance(returned, (str, os.PathLike)):
                candidate = Path(os.fspath(returned))
            else:
                candidate = root / relative
        else:
            download = self._ensure_snapshot_download()
            kwargs = {
                "repo_id": repo,
                "local_dir": str(root),
                "repo_type": rtype,
                "revision": rev,
                "allow_patterns": [relative],
                "ignore_patterns": None,
                "token": token,
            }
            if self.config.endpoint is not None:
                kwargs["endpoint"] = self.config.endpoint
            try:
                download(**kwargs)
            except HuggingFaceError:
                raise
            except Exception as exc:
                raise HuggingFaceDownloadError(
                    f"Failed to download Hugging Face file {relative!r} "
                    f"from {repo!r}: {type(exc).__name__}: {exc}",
                    secrets=secrets,
                ) from exc
            candidate = root / relative
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise HuggingFaceDownloadError(
                f"Downloaded file for {repo!r} was not found locally",
                secrets=secrets,
            ) from exc
        if not resolved.is_relative_to(root):
            raise HuggingFaceDownloadError(
                f"Downloaded file for {repo!r} resolved outside local_dir",
                secrets=secrets,
            )
        if not resolved.is_file():
            raise HuggingFaceDownloadError(
                f"Downloaded file for {repo!r} is not a regular file",
                secrets=secrets,
            )
        try:
            actual, size = _sha256_and_size(resolved)
        except OSError as exc:
            raise HuggingFaceDownloadError(
                f"Failed to read downloaded file for {repo!r}: {type(exc).__name__}",
                secrets=secrets,
            ) from exc
        if expected is not None and actual != expected:
            with suppress(OSError):
                resolved.unlink()
            raise HuggingFaceIntegrityError(
                f"SHA-256 mismatch for downloaded file {relative!r}: "
                f"expected {expected}, got {actual}",
                secrets=secrets,
            )
        return DownloadResult(
            local_path=resolved,
            size_bytes=size,
            sha256=actual,
            repo_id=repo,
            revision=rev,
        )

    def upload_file(
        self,
        repo_id: str,
        local_path: str | os.PathLike[str],
        path_in_repo: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
        commit_message: str | None = None,
        create_repo: bool = False,
        private: bool = False,
        expected_sha256: str | None = None,
    ) -> UploadResult:
        """Upload exactly one local file to an explicit repository path.

        The local file is hashed before any API call and checked against
        ``expected_sha256`` when supplied. ``create_repo`` must be explicitly
        True to create the repository (with ``exist_ok=True``); folders and
        intermediate files are never uploaded automatically.
        """

        repo = _validate_repo_id(repo_id)
        rtype = _validate_repo_type(repo_type)
        relative = _validate_repo_path(path_in_repo, "path_in_repo")
        rev = _validate_optional_str(revision, "revision")
        if not isinstance(create_repo, bool):
            raise HuggingFaceConfigError("create_repo must be a bool")
        if not isinstance(private, bool):
            raise HuggingFaceConfigError("private must be a bool")
        if commit_message is not None and not isinstance(commit_message, str):
            raise HuggingFaceConfigError("commit_message must be a string or None")
        expected = None if expected_sha256 is None else _normalize_sha256(expected_sha256)
        local_file = _validate_local_file(local_path)
        try:
            digest, size = _sha256_and_size(local_file)
        except OSError as exc:
            raise HuggingFaceUploadError(
                f"Failed to read local file for upload: {type(exc).__name__}: {exc}"
            ) from exc
        if expected is not None and digest != expected:
            raise HuggingFaceIntegrityError(
                f"SHA-256 mismatch for local file {local_file.name!r}: "
                f"expected {expected}, got {digest}"
            )
        token = self._token_value(require_auth=True)
        secrets = self._secrets(token)
        api = self._ensure_api()
        if create_repo:
            try:
                api.create_repo(
                    repo,
                    repo_type=rtype,
                    private=private,
                    exist_ok=True,
                    token=token,
                )
            except HuggingFaceError:
                raise
            except Exception as exc:
                raise HuggingFaceUploadError(
                    f"Failed to create Hugging Face repo {repo!r}: "
                    f"{type(exc).__name__}: {exc}",
                    secrets=secrets,
                ) from exc
        try:
            commit = api.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=relative,
                repo_id=repo,
                repo_type=rtype,
                revision=rev,
                commit_message=commit_message,
                token=token,
            )
        except HuggingFaceError:
            raise
        except Exception as exc:
            raise HuggingFaceUploadError(
                f"Failed to upload file {relative!r} to Hugging Face repo {repo!r}: "
                f"{type(exc).__name__}: {exc}",
                secrets=secrets,
            ) from exc
        commit_oid, commit_url, raw = _normalize_commit_info(commit, secrets=secrets)
        return UploadResult(
            repo_id=repo,
            repo_type=rtype,
            path_in_repo=relative,
            size_bytes=size,
            sha256=digest,
            revision=rev,
            commit_oid=commit_oid,
            commit_url=commit_url,
            raw=raw,
        )


__all__ = [
    "DownloadResult",
    "FileDigest",
    "HuggingFaceConfig",
    "HuggingFaceConfigError",
    "HuggingFaceDownloadError",
    "HuggingFaceError",
    "HuggingFaceHubClient",
    "HuggingFaceIntegrityError",
    "HuggingFaceUploadError",
    "RepoInfo",
    "SnapshotResult",
    "UploadResult",
    "verify_sha256",
]
