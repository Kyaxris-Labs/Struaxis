"""Tests for the optional Hugging Face Hub adapter with injected, offline fakes."""

from __future__ import annotations

import builtins
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from struaxis.adapters.huggingface import (
    DownloadResult,
    FileDigest,
    HuggingFaceConfig,
    HuggingFaceConfigError,
    HuggingFaceDownloadError,
    HuggingFaceError,
    HuggingFaceHubClient,
    HuggingFaceIntegrityError,
    HuggingFaceUploadError,
    RepoInfo,
    SnapshotResult,
    UploadResult,
    verify_sha256,
)
from struaxis.adapters.huggingface import client as hf_client_module
from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import REDACTED

SECRET = "hf-secret-token-12345"
SECRET_2 = "hf-second-secret-67890"
REPO = "org/model"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class FakeSibling:
    def __init__(self, rfilename: str) -> None:
        self.rfilename = rfilename


class FakeCommit:
    def __init__(
        self,
        *,
        oid: str = "deadbeef",
        commit_url: str = "https://hf.example/org/model/commit/deadbeef",
        commit_message: str = "Upload artifact",
    ) -> None:
        self.oid = oid
        self.commit_url = commit_url
        self.commit_message = commit_message


class FakeApi:
    """Injected HfApi double that records every call without touching the network."""

    def __init__(
        self,
        *,
        repo_info_result: Any = None,
        upload_result: Any = None,
        repo_info_error: BaseException | None = None,
        create_repo_error: BaseException | None = None,
        upload_error: BaseException | None = None,
    ) -> None:
        self.repo_info_result = repo_info_result
        self.upload_result = upload_result
        self.repo_info_error = repo_info_error
        self.create_repo_error = create_repo_error
        self.upload_error = upload_error
        self.repo_info_calls: list[dict[str, Any]] = []
        self.create_repo_calls: list[dict[str, Any]] = []
        self.upload_file_calls: list[dict[str, Any]] = []
        self.events: list[str] = []
        self.closed = 0

    def repo_info(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        revision: str | None = None,
        token: Any = None,
    ) -> Any:
        self.repo_info_calls.append(
            {"repo_id": repo_id, "repo_type": repo_type, "revision": revision, "token": token}
        )
        if self.repo_info_error is not None:
            raise self.repo_info_error
        return self.repo_info_result

    def create_repo(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        private: bool = False,
        exist_ok: bool = False,
        token: Any = None,
    ) -> Any:
        self.events.append("create_repo")
        self.create_repo_calls.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "private": private,
                "exist_ok": exist_ok,
                "token": token,
            }
        )
        if self.create_repo_error is not None:
            raise self.create_repo_error
        return {"id": repo_id}

    def upload_file(self, **kwargs: Any) -> Any:
        self.events.append("upload_file")
        self.upload_file_calls.append(kwargs)
        if self.upload_error is not None:
            raise self.upload_error
        return self.upload_result

    def close(self) -> None:
        self.closed += 1


# ---------------------------------------------------------------------------
# Configuration and token resolution
# ---------------------------------------------------------------------------


def test_config_defaults_and_validation():
    config = HuggingFaceConfig()
    assert config.token_env == "HF_TOKEN"
    assert config.endpoint is None
    assert config.timeout == 60.0
    assert config.require_token is False
    assert SECRET not in repr(config)

    normalized = HuggingFaceConfig(endpoint="https://hub.example.test/")
    assert normalized.endpoint == "https://hub.example.test"

    bad_configs: list[dict[str, Any]] = [
        {"token_env": ""},
        {"token_env": "   "},
        {"token_env": 5},
        {"endpoint": ""},
        {"endpoint": "ftp://hub.example.test"},
        {"endpoint": "not-a-url"},
        {"timeout": 0},
        {"timeout": -1.0},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": True},
        {"require_token": "yes"},
    ]
    for kwargs in bad_configs:
        with pytest.raises(HuggingFaceConfigError):
            HuggingFaceConfig(**kwargs)


def test_config_resolve_token_reads_environment_at_call_time():
    env: dict[str, str] = {}
    config = HuggingFaceConfig(token_env="MY_HF_TOKEN")
    assert config.resolve_token(env) is None

    env["MY_HF_TOKEN"] = f"  {SECRET}  "
    assert config.resolve_token(env) == SECRET
    env["MY_HF_TOKEN"] = SECRET_2
    assert config.resolve_token(env) == SECRET_2
    env["MY_HF_TOKEN"] = "   "
    assert config.resolve_token(env) is None


def test_require_token_missing_env_raises_config_error_naming_env_only():
    config = HuggingFaceConfig(token_env="MY_HF_TOKEN", require_token=True)
    with pytest.raises(HuggingFaceConfigError) as excinfo:
        config.resolve_token({})
    message = str(excinfo.value)
    assert "MY_HF_TOKEN" in message
    assert "missing" in message or "empty" in message


def test_client_require_token_blocks_before_calling_injected_api():
    api = FakeApi(repo_info_result={"id": REPO})
    client = HuggingFaceHubClient(
        HuggingFaceConfig(token_env="MY_HF_TOKEN", require_token=True),
        api=api,
        environ={},
    )
    with pytest.raises(HuggingFaceConfigError) as excinfo:
        client.repo_info(REPO)
    assert "MY_HF_TOKEN" in str(excinfo.value)
    assert api.repo_info_calls == []


def test_client_reads_token_from_os_environ_at_request_time(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", f"  {SECRET}  ")
    calls: list[dict[str, Any]] = []

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        return str(Path(kwargs["local_dir"]))

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot)
    client.download_snapshot(REPO, tmp_path)
    monkeypatch.setenv("HF_TOKEN", SECRET_2)
    client.download_snapshot(REPO, tmp_path)
    assert [call["token"] for call in calls] == [SECRET, SECRET_2]
    assert SECRET not in repr(client)
    assert SECRET_2 not in repr(client)


# ---------------------------------------------------------------------------
# Lazy optional dependency and client lifecycle
# ---------------------------------------------------------------------------


def test_optional_huggingface_hub_import_hint(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError("huggingface_hub is unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(AdapterUnavailableError) as excinfo:
        hf_client_module._load_huggingface_hub()
    message = str(excinfo.value)
    assert "huggingface_hub" in message
    assert "struaxis[hf]" in message
    assert "pip install" in message
    assert SECRET not in message


def test_missing_optional_package_raises_adapter_unavailable_for_lazy_calls(monkeypatch, tmp_path):
    def unavailable() -> Any:
        raise AdapterUnavailableError(
            "The Hugging Face adapter requires the optional 'huggingface_hub' package. "
            "Install it with: pip install 'struaxis[hf]'"
        )

    monkeypatch.setattr(hf_client_module, "_load_huggingface_hub", unavailable)
    client = HuggingFaceHubClient(environ={"HF_TOKEN": SECRET})
    with pytest.raises(AdapterUnavailableError) as excinfo:
        client.repo_info(REPO)
    assert "struaxis[hf]" in str(excinfo.value)
    with pytest.raises(AdapterUnavailableError):
        client.download_snapshot(REPO, tmp_path)
    with pytest.raises(AdapterUnavailableError):
        client.download_file(REPO, "model.bin", tmp_path)
    local = tmp_path / "local.bin"
    local.write_bytes(b"x")
    with pytest.raises(AdapterUnavailableError):
        client.upload_file(REPO, local, "model.bin")


def test_injected_api_does_not_require_optional_package(monkeypatch):
    def unavailable() -> Any:
        raise AssertionError("_load_huggingface_hub must not be called")

    monkeypatch.setattr(hf_client_module, "_load_huggingface_hub", unavailable)
    api = FakeApi(repo_info_result={"id": REPO, "sha": "abc"})
    client = HuggingFaceHubClient(api=api, environ={})
    info = client.repo_info(REPO)
    assert info.repo_id == REPO


def test_lazy_owned_api_uses_endpoint_and_closes_on_context_exit(monkeypatch):
    created: list[Any] = []

    class OwnedApi(FakeApi):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(repo_info_result={"id": REPO, "sha": "abc"})
            self.init_kwargs = kwargs
            created.append(self)

    class FakeModule:
        HfApi = OwnedApi

    monkeypatch.setattr(hf_client_module, "_load_huggingface_hub", lambda: FakeModule)
    config = HuggingFaceConfig(endpoint="https://hub.example.test/", timeout=15.0)
    client = HuggingFaceHubClient(config, environ={"HF_TOKEN": SECRET})
    assert created == []
    assert SECRET not in repr(client)
    assert "api_loaded=False" in repr(client)

    with client:
        info = client.repo_info(REPO)
        assert info.repo_id == REPO
        assert len(created) == 1
        assert created[0].init_kwargs == {"endpoint": "https://hub.example.test"}
        assert created[0].repo_info_calls == [
            {"repo_id": REPO, "repo_type": "model", "revision": None, "token": SECRET}
        ]
        assert created[0].closed == 0

    assert created[0].closed == 1


def test_injected_api_is_not_closed_by_client():
    api = FakeApi(repo_info_result={"id": REPO})
    client = HuggingFaceHubClient(api=api, environ={})
    with client:
        client.repo_info(REPO)
    client.close()
    assert api.closed == 0


# ---------------------------------------------------------------------------
# repo_info
# ---------------------------------------------------------------------------


def test_repo_info_normalizes_object_attributes_and_sorts_files():
    info_obj = SimpleNamespace(
        id=REPO,
        sha="abc123",
        private=True,
        siblings=[FakeSibling("z.bin"), FakeSibling("a.json"), FakeSibling("z.bin")],
    )
    api = FakeApi(repo_info_result=info_obj)
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    info = client.repo_info(REPO, repo_type="dataset", revision="v2")
    assert isinstance(info, RepoInfo)
    assert info.repo_id == REPO
    assert info.repo_type == "dataset"
    assert info.revision == "v2"
    assert info.sha == "abc123"
    assert info.private is True
    assert info.files == ("a.json", "z.bin")
    assert "siblings" not in repr(info)
    assert api.repo_info_calls == [
        {"repo_id": REPO, "repo_type": "dataset", "revision": "v2", "token": SECRET}
    ]


def test_repo_info_normalizes_mapping_and_handles_anonymous_access():
    api = FakeApi(
        repo_info_result={
            "sha": "deadbeef",
            "private": False,
            "siblings": [
                {"rfilename": "b.txt"},
                {"path": "a.txt"},
                "c.txt",
                {"rfilename": ""},
                {"path": None},
            ],
            "extra": "kept-in-raw",
        }
    )
    client = HuggingFaceHubClient(api=api, environ={})
    info = client.repo_info(REPO)
    assert info.repo_id == REPO
    assert info.repo_type == "model"
    assert info.revision is None
    assert info.sha == "deadbeef"
    assert info.private is False
    assert info.files == ("a.txt", "b.txt", "c.txt")
    assert info.raw["extra"] == "kept-in-raw"
    assert "kept-in-raw" not in repr(info)
    assert api.repo_info_calls[0]["token"] is False


def test_repo_info_errors_are_wrapped_and_redacted():
    api = FakeApi(
        repo_info_error=RuntimeError(f"401 for token {SECRET} at https://user:pw@example.test")
    )
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceError) as excinfo:
        client.repo_info(REPO)
    assert isinstance(excinfo.value, StruaxisError)
    text = str(excinfo.value) + repr(excinfo.value)
    assert SECRET not in text
    assert "user:pw" not in text
    assert REDACTED in text


def test_repo_info_rejects_none_payload():
    api = FakeApi(repo_info_result=None)
    client = HuggingFaceHubClient(api=api, environ={})
    with pytest.raises(HuggingFaceError):
        client.repo_info(REPO)


# ---------------------------------------------------------------------------
# download_snapshot
# ---------------------------------------------------------------------------


def test_download_snapshot_builds_sorted_manifest_and_excludes_cache(tmp_path):
    calls: list[dict[str, Any]] = []

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        _write_file(root / "b.txt", b"bravo")
        _write_file(root / "nested" / "a.bin", b"\x00\x01")
        _write_file(root / ".cache" / "huggingface" / "meta.json", b"{}")
        return str(root)

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot, environ={"HF_TOKEN": SECRET})
    result = client.download_snapshot(
        REPO,
        tmp_path,
        repo_type="dataset",
        revision="v1",
        allow_patterns=["*.txt"],
        ignore_patterns=["*.bin"],
    )
    assert isinstance(result, SnapshotResult)
    assert calls == [
        {
            "repo_id": REPO,
            "local_dir": str(tmp_path.resolve()),
            "repo_type": "dataset",
            "revision": "v1",
            "allow_patterns": ["*.txt"],
            "ignore_patterns": ["*.bin"],
            "token": SECRET,
        }
    ]
    assert result.local_dir == tmp_path.resolve()
    assert [entry.path for entry in result.files] == ["b.txt", "nested/a.bin"]
    assert result.files[0] == FileDigest(
        path="b.txt", size_bytes=5, sha256=_sha(b"bravo")
    )
    assert result.files[1] == FileDigest(
        path="nested/a.bin", size_bytes=2, sha256=_sha(b"\x00\x01")
    )
    assert result.total_bytes == 7


def test_download_snapshot_passes_anonymous_token_and_endpoint(tmp_path):
    calls: list[dict[str, Any]] = []

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        _write_file(root / "data" / "x.json", b"{}")
        _write_file(root / "README.md", b"hi")
        return str(root)

    config = HuggingFaceConfig(token_env="CUSTOM_HF_TOKEN", endpoint="https://hub.example.test/")
    client = HuggingFaceHubClient(config, snapshot_download=fake_snapshot, environ={})
    result = client.download_snapshot(REPO, tmp_path)
    assert calls == [
        {
            "repo_id": REPO,
            "local_dir": str(tmp_path.resolve()),
            "repo_type": "model",
            "revision": None,
            "allow_patterns": None,
            "ignore_patterns": None,
            "token": False,
            "endpoint": "https://hub.example.test",
        }
    ]
    assert [entry.path for entry in result.files] == ["README.md", "data/x.json"]
    assert result.total_bytes == 4


@pytest.mark.parametrize("repo_id", ["", "   ", None, 123])
def test_download_snapshot_rejects_invalid_repo_id(repo_id: Any, tmp_path):
    called: list[Any] = []
    client = HuggingFaceHubClient(
        snapshot_download=lambda **kwargs: called.append(kwargs), environ={}
    )
    with pytest.raises(HuggingFaceConfigError):
        client.download_snapshot(repo_id, tmp_path)
    assert called == []


def test_download_snapshot_rejects_local_dir_file(tmp_path):
    file_path = tmp_path / "file.txt"
    file_path.write_text("x")
    called: list[Any] = []
    client = HuggingFaceHubClient(
        snapshot_download=lambda **kwargs: called.append(kwargs), environ={}
    )
    with pytest.raises(HuggingFaceConfigError):
        client.download_snapshot(REPO, file_path)
    assert called == []


def test_download_snapshot_errors_when_local_dir_not_created(tmp_path):
    target = tmp_path / "missing"
    client = HuggingFaceHubClient(
        snapshot_download=lambda **kwargs: str(target), environ={}
    )
    with pytest.raises(HuggingFaceDownloadError):
        client.download_snapshot(REPO, target)


def test_download_snapshot_wraps_errors_and_redacts_token(tmp_path):
    def fake_snapshot(**kwargs: Any) -> str:
        raise RuntimeError(f"boom with {SECRET} at https://user:pw@example.test")

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceDownloadError) as excinfo:
        client.download_snapshot(REPO, tmp_path)
    text = str(excinfo.value) + repr(excinfo.value)
    assert SECRET not in text
    assert "user:pw" not in text
    assert REDACTED in text


# ---------------------------------------------------------------------------
# download_file
# ---------------------------------------------------------------------------


def test_download_file_uses_snapshot_download_with_allow_patterns(tmp_path):
    calls: list[dict[str, Any]] = []
    data = b"model-bytes"

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        _write_file(root / "sub" / "model.bin", data)
        return str(root)

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot, environ={"HF_TOKEN": SECRET})
    result = client.download_file(
        REPO,
        "sub/model.bin",
        tmp_path,
        repo_type="dataset",
        revision="v1",
        expected_sha256=_sha(data).upper(),
    )
    assert isinstance(result, DownloadResult)
    assert calls == [
        {
            "repo_id": REPO,
            "local_dir": str(tmp_path.resolve()),
            "repo_type": "dataset",
            "revision": "v1",
            "allow_patterns": ["sub/model.bin"],
            "ignore_patterns": None,
            "token": SECRET,
        }
    ]
    assert result.local_path == (tmp_path / "sub" / "model.bin").resolve()
    assert result.size_bytes == len(data)
    assert result.sha256 == _sha(data)
    assert result.repo_id == REPO
    assert result.revision == "v1"


def test_download_file_uses_injected_hf_hub_download_when_supplied(tmp_path):
    calls: list[dict[str, Any]] = []
    data = b"single-file"

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        root = Path(kwargs["local_dir"])
        target = root / kwargs["filename"]
        _write_file(target, data)
        return str(target)

    def forbidden(**kwargs: Any) -> Any:
        raise AssertionError("snapshot_download should not be called")

    config = HuggingFaceConfig(endpoint="https://hub.example.test")
    client = HuggingFaceHubClient(
        config,
        snapshot_download=forbidden,
        hf_hub_download=fake_download,
        environ={"HF_TOKEN": SECRET},
    )
    result = client.download_file(REPO, "weights.bin", tmp_path, revision="abc123")
    assert calls == [
        {
            "repo_id": REPO,
            "filename": "weights.bin",
            "local_dir": str(tmp_path.resolve()),
            "repo_type": "model",
            "revision": "abc123",
            "token": SECRET,
            "endpoint": "https://hub.example.test",
        }
    ]
    assert result.local_path == (tmp_path / "weights.bin").resolve()
    assert result.sha256 == _sha(data)
    assert result.size_bytes == len(data)


def test_download_file_verifies_sha256_and_removes_mismatched_file(tmp_path):
    data = b"actual"

    def fake_snapshot(**kwargs: Any) -> str:
        root = Path(kwargs["local_dir"])
        _write_file(root / "model.bin", data)
        return str(root)

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot, environ={})
    expected = "0" * 64
    with pytest.raises(HuggingFaceIntegrityError) as excinfo:
        client.download_file(REPO, "model.bin", tmp_path, expected_sha256=expected)
    message = str(excinfo.value)
    assert expected in message
    assert _sha(data) in message
    assert not (tmp_path / "model.bin").exists()


@pytest.mark.parametrize("bad", ["not-a-sha", "abc", "g" * 64, 123])
def test_download_file_rejects_invalid_expected_sha256(bad: Any, tmp_path):
    called: list[Any] = []
    client = HuggingFaceHubClient(
        snapshot_download=lambda **kwargs: called.append(kwargs), environ={}
    )
    with pytest.raises(HuggingFaceConfigError):
        client.download_file(REPO, "a.bin", tmp_path, expected_sha256=bad)
    assert called == []


@pytest.mark.parametrize(
    "filename",
    [
        "../evil.bin",
        "a/../../evil.bin",
        "/etc/passwd",
        "C:/evil.bin",
        "C:\\evil.bin",
        "a\\b.bin",
        "a//b.bin",
        "a/./b.bin",
        "",
        "   ",
        "a/",
        ".",
    ],
)
def test_download_file_rejects_unsafe_filenames(filename: str, tmp_path):
    called: list[Any] = []
    client = HuggingFaceHubClient(
        hf_hub_download=lambda **kwargs: called.append(kwargs),
        snapshot_download=lambda **kwargs: called.append(kwargs),
        environ={},
    )
    with pytest.raises(HuggingFaceConfigError):
        client.download_file(REPO, filename, tmp_path)
    assert called == []


def test_download_file_rejects_path_outside_local_dir(tmp_path):
    local_dir = tmp_path / "downloads"
    local_dir.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")

    def fake_hf(**kwargs: Any) -> str:
        return str(outside)

    client = HuggingFaceHubClient(hf_hub_download=fake_hf, environ={})
    with pytest.raises(HuggingFaceDownloadError) as excinfo:
        client.download_file(REPO, "model.bin", local_dir)
    assert SECRET not in str(excinfo.value)


def test_download_file_errors_when_file_missing_after_download(tmp_path):
    def fake_hf(**kwargs: Any) -> str:
        return str(Path(kwargs["local_dir"]) / kwargs["filename"])

    client = HuggingFaceHubClient(hf_hub_download=fake_hf, environ={})
    with pytest.raises(HuggingFaceDownloadError):
        client.download_file(REPO, "model.bin", tmp_path)


def test_download_file_errors_are_redacted(tmp_path):
    def fake_snapshot(**kwargs: Any) -> str:
        raise RuntimeError(f"download failed for token={SECRET} url=https://user:pw@example.test")

    client = HuggingFaceHubClient(snapshot_download=fake_snapshot, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceDownloadError) as excinfo:
        client.download_file(REPO, "model.bin", tmp_path)
    text = str(excinfo.value) + repr(excinfo.value)
    assert SECRET not in text
    assert "user:pw" not in text
    assert REDACTED in text


def test_download_file_require_token_names_env_only(tmp_path):
    called: list[Any] = []
    config = HuggingFaceConfig(token_env="MY_HF_TOKEN", require_token=True)
    client = HuggingFaceHubClient(
        config,
        snapshot_download=lambda **kwargs: called.append(kwargs),
        environ={},
    )
    with pytest.raises(HuggingFaceConfigError) as excinfo:
        client.download_file(REPO, "model.bin", tmp_path)
    assert "MY_HF_TOKEN" in str(excinfo.value)
    assert called == []


# ---------------------------------------------------------------------------
# upload_file
# ---------------------------------------------------------------------------


def test_upload_file_sends_explicit_single_file_args_and_normalizes_commit(tmp_path):
    data = b"artifact-bytes"
    local = tmp_path / "artifact.bin"
    local.write_bytes(data)
    commit = FakeCommit(
        oid="deadbeef",
        commit_url="https://hf.example/org/model/commit/deadbeef",
        commit_message="Upload artifact",
    )
    api = FakeApi(upload_result=commit)
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    result = client.upload_file(
        REPO,
        local,
        "weights/artifact.bin",
        repo_type="dataset",
        revision="main",
        commit_message="Upload artifact",
        expected_sha256=_sha(data),
    )
    assert isinstance(result, UploadResult)
    assert api.create_repo_calls == []
    assert api.upload_file_calls == [
        {
            "path_or_fileobj": str(local),
            "path_in_repo": "weights/artifact.bin",
            "repo_id": REPO,
            "repo_type": "dataset",
            "revision": "main",
            "commit_message": "Upload artifact",
            "token": SECRET,
        }
    ]
    assert result.repo_id == REPO
    assert result.repo_type == "dataset"
    assert result.path_in_repo == "weights/artifact.bin"
    assert result.size_bytes == len(data)
    assert result.sha256 == _sha(data)
    assert result.revision == "main"
    assert result.commit_oid == "deadbeef"
    assert result.commit_url == "https://hf.example/org/model/commit/deadbeef"
    assert SECRET not in repr(result)


def test_upload_result_raw_is_hidden_from_repr(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi(
        upload_result={
            "oid": "abc",
            "commit_url": "https://hf.example/commit/abc",
            "debug_marker": "raw-only-marker",
        }
    )
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    result = client.upload_file(REPO, local, "f.bin")
    assert result.commit_oid == "abc"
    assert result.commit_url == "https://hf.example/commit/abc"
    assert result.raw["debug_marker"] == "raw-only-marker"
    assert "raw-only-marker" not in repr(result)


def test_upload_result_normalizes_plain_string_commit_info(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi(upload_result="https://hf.example/org/model/commit/123")
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    result = client.upload_file(REPO, local, "f.bin")
    assert result.commit_url == "https://hf.example/org/model/commit/123"
    assert result.commit_oid is None

    api_hash = FakeApi(upload_result="abc123")
    client_hash = HuggingFaceHubClient(api=api_hash, environ={"HF_TOKEN": SECRET})
    result_hash = client_hash.upload_file(REPO, local, "f.bin")
    assert result_hash.commit_oid == "abc123"
    assert result_hash.commit_url is None


def test_upload_file_calls_create_repo_only_when_explicit(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi(upload_result={"oid": "abc"})
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})

    client.upload_file(REPO, local, "f.bin", repo_type="dataset", revision="dev", private=True)
    assert api.create_repo_calls == []

    client.upload_file(
        REPO,
        local,
        "g.bin",
        repo_type="dataset",
        revision="dev",
        private=True,
        create_repo=True,
    )
    assert api.create_repo_calls == [
        {
            "repo_id": REPO,
            "repo_type": "dataset",
            "private": True,
            "exist_ok": True,
            "token": SECRET,
        }
    ]
    assert api.events == ["upload_file", "create_repo", "upload_file"]
    assert len(api.upload_file_calls) == 2


def test_upload_file_checks_expected_sha256_before_any_api_call(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"actual")
    api = FakeApi(upload_result={"oid": "abc"})
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceIntegrityError) as excinfo:
        client.upload_file(
            REPO,
            local,
            "f.bin",
            create_repo=True,
            expected_sha256="0" * 64,
        )
    message = str(excinfo.value)
    assert "0" * 64 in message
    assert _sha(b"actual") in message
    assert api.create_repo_calls == []
    assert api.upload_file_calls == []


def test_upload_file_validates_local_path_and_repo_path_before_api(tmp_path):
    api = FakeApi()
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, tmp_path / "missing.bin", "f.bin")
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, tmp_path, "f.bin")

    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    for path_in_repo in [
        "../evil.bin",
        "/abs.bin",
        "a/../../b.bin",
        "a\\b.bin",
        "C:/evil.bin",
        "",
        "a//b",
        ".",
        "   ",
    ]:
        with pytest.raises(HuggingFaceConfigError):
            client.upload_file(REPO, local, path_in_repo)
    assert api.create_repo_calls == []
    assert api.upload_file_calls == []


def test_upload_file_validates_repo_id_repo_type_and_flags(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi()
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file("", local, "f.bin")
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, local, "f.bin", repo_type="invalid")
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, local, "f.bin", create_repo="yes")  # type: ignore[arg-type]
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, local, "f.bin", private=1)  # type: ignore[arg-type]
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, local, "f.bin", revision="")  # type: ignore[arg-type]
    with pytest.raises(HuggingFaceConfigError):
        client.upload_file(REPO, local, "f.bin", commit_message=5)  # type: ignore[arg-type]
    assert api.create_repo_calls == []
    assert api.upload_file_calls == []


def test_upload_file_requires_token_and_names_env_var_only(tmp_path):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi()
    config = HuggingFaceConfig(token_env="MY_HF_TOKEN", require_token=False)
    client = HuggingFaceHubClient(config, api=api, environ={})
    with pytest.raises(HuggingFaceConfigError) as excinfo:
        client.upload_file(REPO, local, "f.bin", create_repo=True)
    message = str(excinfo.value)
    assert "MY_HF_TOKEN" in message
    assert api.create_repo_calls == []
    assert api.upload_file_calls == []


@pytest.mark.parametrize("failing", ["create_repo", "upload_file"])
def test_upload_errors_are_redacted(tmp_path, failing: str):
    local = tmp_path / "f.bin"
    local.write_bytes(b"x")
    api = FakeApi(
        create_repo_error=(
            RuntimeError(f"create failed {SECRET}") if failing == "create_repo" else None
        ),
        upload_error=(
            RuntimeError(f"upload failed {SECRET} https://user:pw@example.test")
            if failing == "upload_file"
            else None
        ),
        upload_result={"oid": "abc"},
    )
    client = HuggingFaceHubClient(api=api, environ={"HF_TOKEN": SECRET})
    with pytest.raises(HuggingFaceUploadError) as excinfo:
        client.upload_file(REPO, local, "f.bin", create_repo=True)
    text = str(excinfo.value) + repr(excinfo.value)
    assert SECRET not in text
    assert "user:pw" not in text
    assert REDACTED in text
    if failing == "create_repo":
        assert api.upload_file_calls == []


# ---------------------------------------------------------------------------
# Hash helper and client repr
# ---------------------------------------------------------------------------


def test_verify_sha256_helper(tmp_path):
    path = tmp_path / "file.bin"
    data = b"verify-me"
    path.write_bytes(data)
    digest = _sha(data)
    assert verify_sha256(path, digest.upper()) == digest
    with pytest.raises(HuggingFaceIntegrityError):
        verify_sha256(path, "0" * 64)
    with pytest.raises(HuggingFaceConfigError):
        verify_sha256(path, "not-a-hash")


def test_client_and_error_reprs_never_expose_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    client = HuggingFaceHubClient()
    assert SECRET not in repr(client)
    assert "HF_TOKEN" in repr(client)
    api = FakeApi(repo_info_error=RuntimeError(f"bad token {SECRET}"))
    client_with_api = HuggingFaceHubClient(api=api)
    with pytest.raises(HuggingFaceError) as excinfo:
        client_with_api.repo_info(REPO)
    assert SECRET not in repr(excinfo.value)
    assert SECRET not in str(excinfo.value)
