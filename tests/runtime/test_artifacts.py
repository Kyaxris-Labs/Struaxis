"""Artifact references, hashing helpers and content-addressed store."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from struaxis.artifacts import (
    ArtifactRef,
    ArtifactStore,
    canonical_json_bytes,
    guess_media_type,
    hash_json,
    sha256_bytes,
    sha256_file,
)
from struaxis.core.errors import ArtifactCorruptError, ArtifactError, ArtifactMissingError

EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HELLO_SHA = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


# ---------------------------------------------------------------------------
# refs.py: hash helpers
# ---------------------------------------------------------------------------


def test_sha256_bytes_known_vectors():
    assert sha256_bytes(b"") == EMPTY_SHA
    assert sha256_bytes(b"hello") == HELLO_SHA


def test_sha256_file_streams_and_matches_bytes(tmp_path):
    path = tmp_path / "big.bin"
    data = bytes(range(256)) * 8192  # 2 MiB, spans multiple read chunks
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()
    assert sha256_file(path) == sha256_bytes(data)
    assert sha256_file(str(path)) == sha256_bytes(data)


def test_canonical_json_bytes_is_compact_sorted_utf8_and_strict():
    value = {"b": 1, "a": [2, {"z": True, "y": None}], "u": "café"}
    data = canonical_json_bytes(value)
    assert data == '{"a":[2,{"y":null,"z":true}],"b":1,"u":"café"}'.encode()
    assert canonical_json_bytes({"x": 1, "y": 2.5}) == b'{"x":1,"y":2.5}'
    assert canonical_json_bytes({"y": 2.5, "x": 1}) == b'{"x":1,"y":2.5}'
    assert b"\\u" not in data

    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("nan")})
    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("inf")})
    with pytest.raises(ValueError):
        canonical_json_bytes([float("-inf")])


def test_hash_json_is_order_independent_and_uses_canonical_bytes():
    a = {"b": [1, 2], "a": {"y": 2, "x": 1}}
    b = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    assert hash_json(a) == hash_json(b) == sha256_bytes(canonical_json_bytes(a))
    assert hash_json(a) != hash_json({"b": [2, 1], "a": {"y": 2, "x": 1}})
    assert len(hash_json(a)) == 64


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("data.json", "application/json"),
        ("DATA.JSON", "application/json"),
        ("notes.txt", "text/plain"),
        ("records.jsonl", "application/x-ndjson"),
        ("table.csv", "text/csv"),
        ("image.png", "image/png"),
        ("archive.unknownext", "application/octet-stream"),
        ("noextension", "application/octet-stream"),
    ],
)
def test_guess_media_type(name, expected):
    assert guess_media_type(name) == expected
    assert guess_media_type(Path("nested/dir") / name) == expected


# ---------------------------------------------------------------------------
# refs.py: ArtifactRef
# ---------------------------------------------------------------------------


def test_artifact_ref_roundtrip_to_dict_and_from_dict():
    ref = ArtifactRef(
        sha256=HELLO_SHA,
        size=5,
        media_type="text/plain",
        logical_name="greeting.txt",
        relative_path=None,
        storage="cas",
        meta={"source": "unit-test", "nested": {"k": [1, 2]}},
    )
    data = ref.to_dict()
    assert data == {
        "sha256": HELLO_SHA,
        "size": 5,
        "media_type": "text/plain",
        "logical_name": "greeting.txt",
        "relative_path": None,
        "storage": "cas",
        "meta": {"source": "unit-test", "nested": {"k": [1, 2]}},
    }
    json.dumps(data)
    assert ArtifactRef.from_dict(data) == ref
    assert ArtifactRef.from_dict(ref) is ref

    data["meta"]["source"] = "changed"
    data["meta"]["nested"]["k"].append(3)
    assert ref.to_dict()["meta"] == {"source": "unit-test", "nested": {"k": [1, 2]}}


def test_artifact_ref_reference_defaults_and_roundtrip():
    ref = ArtifactRef(
        sha256=EMPTY_SHA,
        size=0,
        media_type="application/octet-stream",
        relative_path="data/big.bin",
        storage="reference",
    )
    assert ref.logical_name is None
    assert ref.meta == {}
    assert ref.to_dict()["storage"] == "reference"
    assert ArtifactRef.from_dict(ref.to_dict()) == ref

    minimal = ArtifactRef.from_dict({"sha256": EMPTY_SHA, "size": 0})
    assert minimal.media_type == "application/octet-stream"
    assert minimal.storage == "cas"
    assert minimal.logical_name is None
    assert minimal.relative_path is None
    assert minimal.meta == {}


def test_artifact_ref_is_frozen_and_meta_defaults_are_independent():
    ref = ArtifactRef(sha256=EMPTY_SHA, size=0, media_type="text/plain")
    with pytest.raises(dataclasses.FrozenInstanceError):
        ref.size = 3  # type: ignore[misc]
    other = ArtifactRef(sha256=EMPTY_SHA, size=0, media_type="text/plain")
    assert ref.meta == {}
    assert other.meta == {}
    assert ref.meta is not other.meta


@pytest.mark.parametrize(
    "sha",
    [
        "",
        "abc",
        EMPTY_SHA.upper(),
        "g" * 64,
        "a" * 63,
        "a" * 65,
        None,
        123,
    ],
)
def test_artifact_ref_rejects_bad_sha256(sha):
    with pytest.raises(ValueError):
        ArtifactRef(sha256=sha, size=0, media_type="text/plain")  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, -100, True, "5", 1.5, None])
def test_artifact_ref_rejects_bad_size(size):
    with pytest.raises(ValueError):
        ArtifactRef(sha256=EMPTY_SHA, size=size, media_type="text/plain")  # type: ignore[arg-type]


@pytest.mark.parametrize("storage", ["", "s3", "CAS", "Reference", None])
def test_artifact_ref_rejects_bad_storage(storage):
    with pytest.raises(ValueError):
        ArtifactRef(
            sha256=EMPTY_SHA, size=0, media_type="text/plain", storage=storage  # type: ignore[arg-type]
        )


def test_artifact_ref_from_dict_rejects_incomplete_or_invalid_mapping():
    with pytest.raises(ValueError):
        ArtifactRef.from_dict({"sha256": EMPTY_SHA})
    with pytest.raises(ValueError):
        ArtifactRef.from_dict({"size": 0})
    with pytest.raises(ValueError):
        ArtifactRef.from_dict({"sha256": "bad", "size": 0})
    with pytest.raises(ValueError):
        ArtifactRef.from_dict({"sha256": EMPTY_SHA, "size": 0, "meta": "not-a-mapping"})
    with pytest.raises((TypeError, ValueError)):
        ArtifactRef.from_dict("not-a-mapping")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# store.py
# ---------------------------------------------------------------------------


def _store(tmp_path: Path, workspace: Path | str | None = None) -> ArtifactStore:
    return ArtifactStore(tmp_path / "artifacts", workspace=workspace)


def test_store_blob_path_layout_and_validation(tmp_path):
    store = _store(tmp_path)
    assert store.root == tmp_path / "artifacts"
    assert store.blob_path(HELLO_SHA) == tmp_path / "artifacts" / "sha256" / "2c" / HELLO_SHA
    for bad in ("", "abc", HELLO_SHA.upper(), "z" * 64, None):
        with pytest.raises(ValueError):
            store.blob_path(bad)  # type: ignore[arg-type]


def test_put_bytes_creates_cas_blob_and_reads_back(tmp_path):
    store = _store(tmp_path)
    data = b"hello artifact\n"
    ref = store.put_bytes(
        data, logical_name="doc.txt", media_type="text/plain", meta={"origin": "test"}
    )
    sha = hashlib.sha256(data).hexdigest()
    assert ref.sha256 == sha
    assert ref.size == len(data)
    assert ref.media_type == "text/plain"
    assert ref.logical_name == "doc.txt"
    assert ref.storage == "cas"
    assert ref.relative_path is None
    assert ref.meta == {"origin": "test"}

    blob = store.blob_path(sha)
    assert blob == tmp_path / "artifacts" / "sha256" / sha[:2] / sha
    assert blob.is_file()
    assert blob.read_bytes() == data
    assert [p.name for p in blob.parent.iterdir()] == [sha]
    assert store.resolve(ref) == blob
    assert store.read_bytes(ref) == data
    assert store.verify(ref) is True
    assert store.exists(ref) is True


def test_put_bytes_accepts_bytes_like_and_rejects_text(tmp_path):
    store = _store(tmp_path)
    ref1 = store.put_bytes(bytearray(b"abc"))
    ref2 = store.put_bytes(memoryview(b"abc"))
    assert ref1.sha256 == ref2.sha256 == sha256_bytes(b"abc")
    with pytest.raises(TypeError):
        store.put_bytes("abc")  # type: ignore[arg-type]


def test_put_bytes_dedupes_and_keeps_single_blob(tmp_path):
    store = _store(tmp_path)
    data = b"same bytes"
    ref1 = store.put_bytes(data, logical_name="a.bin")
    ref2 = store.put_bytes(data, logical_name="b.bin")
    assert ref1.sha256 == ref2.sha256
    assert ref1.logical_name == "a.bin"
    assert ref2.logical_name == "b.bin"
    blob = store.blob_path(ref1.sha256)
    files = [p for p in (tmp_path / "artifacts").rglob("*") if p.is_file()]
    assert files == [blob]

    other = ArtifactStore(tmp_path / "artifacts")
    assert other.read_bytes(ref2) == data
    assert other.verify(ref1) is True


def test_put_bytes_repairs_corrupt_existing_blob(tmp_path):
    store = _store(tmp_path)
    data = b"recover me"
    ref = store.put_bytes(data)
    blob = store.blob_path(ref.sha256)
    blob.write_bytes(b"corrupted")
    assert store.verify(ref) is False
    with pytest.raises(ArtifactCorruptError):
        store.read_bytes(ref)

    repaired = store.put_bytes(data)
    assert repaired.sha256 == ref.sha256
    assert blob.read_bytes() == data
    assert store.verify(repaired) is True


def test_concurrent_puts_are_safe_and_leave_no_temp_files(tmp_path):
    store = _store(tmp_path)
    payloads = [f"payload-{i}".encode() * 500 for i in range(8)] + [b"shared"] * 4
    with ThreadPoolExecutor(max_workers=8) as pool:
        refs = list(pool.map(store.put_bytes, payloads))
    assert len({r.sha256 for r in refs}) == 9
    for payload, ref in zip(payloads, refs, strict=True):
        assert store.read_bytes(ref) == payload
    leftovers = [
        p
        for p in (tmp_path / "artifacts").rglob("*")
        if p.is_file() and p.name not in {r.sha256 for r in refs}
    ]
    assert leftovers == []


def test_put_json_uses_canonical_bytes(tmp_path):
    store = _store(tmp_path)
    value = {"b": [1, 2], "a": "café"}
    ref = store.put_json(value, logical_name="manifest.json", meta={"k": "v"})
    assert ref.media_type == "application/json"
    assert ref.logical_name == "manifest.json"
    assert ref.meta == {"k": "v"}
    assert ref.sha256 == hash_json(value)
    assert ref.size == len(canonical_json_bytes(value))
    assert store.read_bytes(ref) == canonical_json_bytes(value)
    assert json.loads(store.read_bytes(ref).decode("utf-8")) == value

    same = store.put_json({"a": "café", "b": [1, 2]})
    assert same.sha256 == ref.sha256
    assert same.storage == "cas"

    with pytest.raises(ValueError):
        store.put_json({"bad": float("nan")})


def test_put_file_copies_to_cas_by_default(tmp_path):
    workspace = tmp_path / "ws"
    source = workspace / "data" / "records.json"
    source.parent.mkdir(parents=True)
    payload = b'{"records":[1,2,3]}'
    source.write_bytes(payload)

    store = _store(tmp_path, workspace=workspace)
    ref = store.put_file(source, logical_name="records.json", meta={"step": 1})
    assert ref.storage == "cas"
    assert ref.relative_path is None
    assert ref.media_type == "application/json"
    assert ref.sha256 == sha256_bytes(payload)
    assert ref.size == len(payload)
    assert ref.logical_name == "records.json"
    assert ref.meta == {"step": 1}
    blob = store.blob_path(ref.sha256)
    assert blob.read_bytes() == payload
    assert [p.name for p in blob.parent.iterdir()] == [ref.sha256]

    source.unlink()
    assert store.read_bytes(ref) == payload

    other = tmp_path / "blob.data"
    other.write_bytes(b"\x00\x01")
    ref2 = store.put_file(other, media_type="application/x-custom")
    assert ref2.media_type == "application/x-custom"
    assert ref2.storage == "cas"
    assert store.read_bytes(ref2) == b"\x00\x01"

    with pytest.raises(ArtifactMissingError):
        store.put_file(tmp_path / "missing.bin")


def test_put_file_large_file_is_streamed_and_dedupes(tmp_path):
    store = _store(tmp_path)
    source = tmp_path / "large.bin"
    chunk = bytes(range(256))
    with source.open("wb") as handle:
        for _ in range(5000):
            handle.write(chunk)
    expected = sha256_file(source)
    ref = store.put_file(source)
    assert ref.sha256 == expected
    assert ref.size == source.stat().st_size
    assert store.verify(ref) is True

    again = store.put_file(source)
    assert again.sha256 == expected
    files = [p for p in (tmp_path / "artifacts").rglob("*") if p.is_file()]
    assert files == [store.blob_path(expected)]


def test_put_file_reference_records_workspace_relative_path_without_copying(tmp_path):
    workspace = tmp_path / "ws"
    data_dir = workspace / "data"
    data_dir.mkdir(parents=True)
    source = data_dir / "big.bin"
    payload = b"big reference payload" * 100
    source.write_bytes(payload)

    store = _store(tmp_path, workspace=workspace)
    ref = store.put_file(source, logical_name="big.bin", reference=True, meta={"note": "ref"})
    assert ref.storage == "reference"
    assert ref.relative_path == "data/big.bin"
    assert "\\" not in (ref.relative_path or "")
    assert ref.sha256 == sha256_bytes(payload)
    assert ref.size == len(payload)
    assert ref.media_type == "application/octet-stream"
    assert ref.logical_name == "big.bin"
    assert ref.meta == {"note": "ref"}

    assert not store.blob_path(ref.sha256).exists()
    assert store.resolve(ref) == source.resolve()
    assert store.resolve(ref, workspace=workspace) == source.resolve()
    assert store.read_bytes(ref) == payload
    assert store.verify(ref) is True
    assert store.exists(ref) is True
    assert list((tmp_path / "artifacts").rglob("*")) == []


def test_put_file_reference_accepts_explicit_relative_to(tmp_path):
    workspace = tmp_path / "ws"
    (workspace / "nested").mkdir(parents=True)
    source = workspace / "nested" / "model.pt"
    source.write_bytes(b"weights")

    store = ArtifactStore(str(tmp_path / "artifacts"))  # no workspace configured
    ref = store.put_file(
        source,
        reference=True,
        relative_to=str(workspace),
        media_type="application/octet-stream",
    )
    assert ref.storage == "reference"
    assert ref.relative_path == "nested/model.pt"
    assert store.workspace is None
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref)
    assert store.resolve(ref, workspace=workspace) == source.resolve()
    assert store.read_bytes(ref, workspace=str(workspace)) == b"weights"


def test_put_file_reference_outside_workspace_or_without_base_raises_value_error(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    inside = workspace / "inside.bin"
    inside.write_bytes(b"inside")

    store = _store(tmp_path, workspace=workspace)
    with pytest.raises(ValueError, match="outside"):
        store.put_file(outside, reference=True)
    with pytest.raises(ValueError):
        store.put_file(outside, reference=True, relative_to=workspace / "other")

    store_without_workspace = ArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ValueError):
        store_without_workspace.put_file(outside, reference=True)
    with pytest.raises(ValueError):
        store_without_workspace.put_file(inside, reference=True)


def test_reference_artifact_detects_missing_and_corrupt_files(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = workspace / "big.bin"
    source.write_bytes(b"original")
    store = _store(tmp_path, workspace=workspace)
    ref = store.put_file(source, reference=True)

    source.write_bytes(b"tampered!!")
    assert store.verify(ref) is False
    assert store.exists(ref) is False
    with pytest.raises(ArtifactCorruptError):
        store.read_bytes(ref)

    source.unlink()
    assert store.verify(ref) is False
    with pytest.raises(ArtifactMissingError):
        store.read_bytes(ref)


@pytest.mark.parametrize(
    "bad_rel",
    [
        "../outside.txt",
        "data/../../outside.txt",
        "..\\outside.txt",
        "/etc/passwd",
        "",
        ".",
        "./",
    ],
)
def test_reference_resolution_rejects_escapes_and_invalid_paths(tmp_path, bad_rel):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")

    ref = ArtifactRef(
        sha256=sha256_bytes(b"secret"),
        size=6,
        media_type="text/plain",
        relative_path=bad_rel,
        storage="reference",
    )
    store = _store(tmp_path, workspace=workspace)
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref)
    with pytest.raises((ArtifactError, ValueError)):
        store.read_bytes(ref)
    with pytest.raises((ArtifactError, ValueError)):
        store.verify(ref)


def test_reference_resolution_rejects_dotdot_components(tmp_path):
    workspace = tmp_path / "ws"
    (workspace / "sub").mkdir(parents=True)
    (workspace / "ok.txt").write_bytes(b"ok")
    ref = ArtifactRef(
        sha256=sha256_bytes(b"ok"),
        size=2,
        media_type="text/plain",
        relative_path="sub/../ok.txt",
        storage="reference",
    )
    store = _store(tmp_path, workspace=workspace)
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref)


def test_reference_resolution_rejects_absolute_relative_path(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    ref = ArtifactRef(
        sha256=sha256_bytes(b"secret"),
        size=6,
        media_type="text/plain",
        relative_path=outside.as_posix(),
        storage="reference",
    )
    store = _store(tmp_path, workspace=workspace)
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref)


def test_reference_resolution_rejects_symlink_escape(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    link = workspace / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    ref = ArtifactRef(
        sha256=sha256_bytes(b"secret"),
        size=6,
        media_type="text/plain",
        relative_path="link.txt",
        storage="reference",
    )
    store = _store(tmp_path, workspace=workspace)
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref, workspace=workspace)


def test_reference_without_relative_path_is_invalid(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts", workspace=tmp_path)
    ref = ArtifactRef(
        sha256=EMPTY_SHA, size=0, media_type="text/plain", storage="reference"
    )
    with pytest.raises((ArtifactError, ValueError)):
        store.resolve(ref)


def test_missing_cas_blob_reports_verify_read_and_materialize(tmp_path):
    store = _store(tmp_path)
    data = b"to be removed"
    ref = store.put_bytes(data)
    blob = store.blob_path(ref.sha256)
    blob.unlink()

    assert store.exists(ref) is False
    assert store.verify(ref) is False
    with pytest.raises(ArtifactMissingError):
        store.read_bytes(ref)
    target = tmp_path / "out" / "copy.bin"
    with pytest.raises(ArtifactMissingError):
        store.materialize(ref, target)
    assert not target.exists()


def test_corrupt_cas_blob_is_detected_by_verify_and_read(tmp_path):
    store = _store(tmp_path)
    data = b"good bytes"
    ref = store.put_bytes(data)
    blob = store.blob_path(ref.sha256)
    blob.write_bytes(b"evil bytes")  # same length, different content
    assert store.verify(ref) is False
    assert store.exists(ref) is False
    with pytest.raises(ArtifactCorruptError):
        store.read_bytes(ref)

    blob.write_bytes(b"short")
    assert store.verify(ref) is False
    with pytest.raises(ArtifactCorruptError):
        store.read_bytes(ref)


def test_store_accepts_dict_refs_and_rejects_bad_types(tmp_path):
    store = _store(tmp_path)
    ref = store.put_bytes(b"dict ref")
    data = ref.to_dict()
    assert store.verify(data) is True
    assert store.read_bytes(data) == b"dict ref"
    target = tmp_path / "materialized.bin"
    assert store.materialize(data, target) == target
    assert target.read_bytes() == b"dict ref"
    with pytest.raises((TypeError, ValueError)):
        store.verify("not-a-ref")  # type: ignore[arg-type]


def test_materialize_creates_directories_copies_and_verifies(tmp_path):
    store = _store(tmp_path)
    data = b"materialized payload"
    ref = store.put_bytes(data)
    target = tmp_path / "out" / "deep" / "copy.bin"
    result = store.materialize(ref, target)
    assert result == target
    assert target.is_file()
    assert target.read_bytes() == data
    assert sha256_file(target) == ref.sha256


def test_materialize_leaves_existing_correct_target_untouched(tmp_path):
    store = _store(tmp_path)
    data = b"leave me alone"
    ref = store.put_bytes(data)
    target = tmp_path / "copy.bin"
    target.write_bytes(data)
    fixed_ns = 1_600_000_000_000_000_000
    os.utime(target, ns=(fixed_ns, fixed_ns))
    before = target.stat().st_mtime_ns
    store.materialize(ref, target)
    after = target.stat().st_mtime_ns
    assert after == before
    assert target.read_bytes() == data


def test_materialize_repairs_corrupt_target_from_cas(tmp_path):
    store = _store(tmp_path)
    data = b"correct content"
    ref = store.put_bytes(data)
    target = tmp_path / "copy.bin"
    target.write_bytes(b"corrupted content")  # different content and length
    result = store.materialize(ref, target)
    assert result == target
    assert target.read_bytes() == data
    assert sha256_file(target) == ref.sha256

    target.write_bytes(b"correct c0ntent")  # same length, different content
    store.materialize(ref, target)
    assert target.read_bytes() == data


def test_materialize_reference_artifact_copies_from_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = workspace / "big.bin"
    payload = b"reference bytes" * 50
    source.write_bytes(payload)
    store = _store(tmp_path, workspace=workspace)
    ref = store.put_file(source, reference=True)

    target = tmp_path / "restored" / "big.bin"
    assert store.materialize(ref, target) == target
    assert target.read_bytes() == payload
    assert not store.blob_path(ref.sha256).exists()

    target2 = tmp_path / "restored2" / "big.bin"
    source.write_bytes(b"tampered")
    with pytest.raises(ArtifactCorruptError):
        store.materialize(ref, target2)
    assert not target2.exists()


def test_materialize_does_not_write_unverified_bytes(tmp_path):
    store = _store(tmp_path)
    data = b"true bytes"
    ref = store.put_bytes(data)
    blob = store.blob_path(ref.sha256)
    target = tmp_path / "target.bin"
    target.write_bytes(b"old corrupt")
    blob.write_bytes(b"evil bytes")
    with pytest.raises(ArtifactCorruptError):
        store.materialize(ref, target)
    assert target.read_bytes() == b"old corrupt"


def test_materialize_rejects_directory_target(tmp_path):
    store = _store(tmp_path)
    ref = store.put_bytes(b"data")
    target = tmp_path / "adir"
    target.mkdir()
    with pytest.raises((ArtifactError, IsADirectoryError)):
        store.materialize(ref, target)


def test_store_accepts_string_root_and_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    source = workspace / "f.txt"
    source.write_text("hi", encoding="utf-8")
    store = ArtifactStore(str(tmp_path / "artifacts"), workspace=str(workspace))
    assert store.root == tmp_path / "artifacts"
    assert store.workspace == workspace
    ref = store.put_file(source, reference=True)
    assert ref.relative_path == "f.txt"
    assert store.read_bytes(ref) == b"hi"


# ---------------------------------------------------------------------------
# store.py: inspection and garbage collection
# ---------------------------------------------------------------------------


def test_list_cas_blobs_stats_and_verify_cas(tmp_path):
    store = _store(tmp_path)
    first = store.put_bytes(b"alpha")
    second = store.put_bytes(b"beta")
    expected_shas = sorted([first.sha256, second.sha256])

    blobs = store.list_cas_blobs()
    assert [blob["sha256"] for blob in blobs] == expected_shas
    assert all(set(blob) == {"sha256", "size", "path"} for blob in blobs)
    for blob in blobs:
        assert blob["path"] == str(store.blob_path(blob["sha256"]))
        assert blob["size"] == store.blob_path(blob["sha256"]).stat().st_size

    stats = store.cas_stats()
    assert stats == {
        "blobs": 2,
        "bytes": len(b"alpha") + len(b"beta"),
        "ignored": 0,
        "root": str(tmp_path / "artifacts" / "sha256"),
    }

    verified = store.verify_cas()
    assert verified["ok"] is True
    assert verified["checked"] == 2
    assert verified["valid"] == 2
    assert verified["corrupt"] == []
    assert verified["corrupt_hashes"] == []
    assert verified["ignored"] == 0

    blob = store.blob_path(first.sha256)
    blob.write_bytes(b"alphX")  # same size, different content
    broken = store.verify_cas()
    assert broken["ok"] is False
    assert broken["checked"] == 2
    assert broken["valid"] == 1
    assert broken["corrupt_hashes"] == [first.sha256]
    assert len(broken["corrupt"]) == 1
    entry = broken["corrupt"][0]
    assert entry["sha256"] == first.sha256
    assert entry["path"] == str(blob)
    assert entry["size"] == len(b"alpha")
    assert entry["actual_size"] == len(b"alphX")
    assert entry["actual_sha256"] != first.sha256


def test_garbage_collect_keeps_live_removes_unreferenced_and_ignores_malformed(tmp_path):
    store = _store(tmp_path)
    live = store.put_bytes(b"live blob")
    dead = store.put_bytes(b"dead blob")
    cas_root = tmp_path / "artifacts" / "sha256"

    # Temp/invalid entries must be ignored and never deleted.
    wrong_prefix = next(
        candidate
        for candidate in ("00", "11", "22", "33")
        if candidate not in {live.sha256[:2], dead.sha256[:2]}
    )
    malformed = [
        cas_root / "stray-file",
        cas_root / ".incoming-abc.tmp",
        cas_root / live.sha256[:2] / f".{live.sha256}.tmp",
        cas_root / live.sha256[:2] / ("A" * 64),
        cas_root / wrong_prefix / ("c" * 64),
        cas_root / "zz" / ("d" * 64),
    ]
    for path in malformed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a cas blob")
    (cas_root / "zz" / "nested").mkdir()

    blobs = store.list_cas_blobs()
    assert [blob["sha256"] for blob in blobs] == sorted([live.sha256, dead.sha256])
    stats = store.cas_stats()
    assert stats["blobs"] == 2
    assert stats["bytes"] == len(b"live blob") + len(b"dead blob")
    assert stats["ignored"] == 6

    dry = store.garbage_collect({live.sha256}, dry_run=True)
    assert dry["dry_run"] is True
    assert dry["scanned"] == 2
    assert dry["kept"] == 1
    assert dry["unreferenced"] == 1
    assert dry["deleted"] == 0
    assert dry["freed_bytes"] == 0
    assert dry["unreferenced_bytes"] == len(b"dead blob")
    assert dry["unreferenced_hashes"] == [dead.sha256]
    assert dry["deleted_hashes"] == []
    assert dry["ignored"] == 6
    assert dry["errors"] == []
    assert store.blob_path(dead.sha256).is_file()  # dry-run did not delete
    assert store.blob_path(live.sha256).is_file()

    collected = store.garbage_collect({live.sha256})
    assert collected["dry_run"] is False
    assert collected["scanned"] == 2
    assert collected["kept"] == 1
    assert collected["unreferenced"] == 1
    assert collected["deleted"] == 1
    assert collected["freed_bytes"] == len(b"dead blob")
    assert collected["unreferenced_bytes"] == len(b"dead blob")
    assert collected["deleted_hashes"] == [dead.sha256]
    assert collected["unreferenced_hashes"] == [dead.sha256]
    assert collected["ignored"] == 6
    assert collected["errors"] == []
    assert not store.blob_path(dead.sha256).exists()
    assert store.read_bytes(live) == b"live blob"
    assert store.list_cas_blobs()[0]["sha256"] == live.sha256
    for path in malformed:
        assert path.exists(), path

    after = store.cas_stats()
    assert after == {
        "blobs": 1,
        "bytes": len(b"live blob"),
        "ignored": 6,
        "root": str(cas_root),
    }
    assert store.verify_cas()["ok"] is True


def test_garbage_collect_on_missing_or_empty_cas_root(tmp_path):
    store = _store(tmp_path)
    assert store.list_cas_blobs() == []
    assert store.cas_stats() == {
        "blobs": 0,
        "bytes": 0,
        "ignored": 0,
        "root": str(tmp_path / "artifacts" / "sha256"),
    }
    verified = store.verify_cas()
    assert verified["ok"] is True
    assert verified["checked"] == 0
    assert verified["valid"] == 0
    assert verified["corrupt"] == []

    report = store.garbage_collect(set())
    assert report == {
        "dry_run": False,
        "scanned": 0,
        "kept": 0,
        "unreferenced": 0,
        "deleted": 0,
        "freed_bytes": 0,
        "unreferenced_bytes": 0,
        "ignored": 0,
        "deleted_hashes": [],
        "unreferenced_hashes": [],
        "errors": [],
    }

    # A string live argument is treated as one digest, not iterated by char.
    live = store.put_bytes(b"single live")
    assert store.garbage_collect(live.sha256)["deleted"] == 0
    assert store.garbage_collect(live.sha256)["kept"] == 1


def test_garbage_collect_handles_live_digest_absent_and_bad_live_values(tmp_path):
    store = _store(tmp_path)
    orphan = store.put_bytes(b"orphan")
    report = store.garbage_collect([None, 123, "missing-sha", "0" * 64, orphan.sha256])  # type: ignore[list-item]
    assert report["deleted"] == 0
    assert report["kept"] == 1
    assert store.read_bytes(orphan) == b"orphan"

    report2 = store.garbage_collect([None, 123])  # type: ignore[list-item]
    assert report2["deleted"] == 1
    assert report2["deleted_hashes"] == [orphan.sha256]
    assert not store.blob_path(orphan.sha256).exists()
