"""Admission gates: base result type, schema, hash lock, license registry, overlap."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from struaxis.adapters.gates.base import GateResult, result
from struaxis.adapters.gates.hash_lock import HashLockGate, load_hash_manifest, sha256_file
from struaxis.adapters.gates.license_registry import LicenseRegistryGate
from struaxis.adapters.gates.overlap import OverlapGate, normalize_text, text_sha256
from struaxis.adapters.gates.schema import SchemaGate, validate_schema
from struaxis.core.errors import GateRejected

# ---------------------------------------------------------------------------
# base
# ---------------------------------------------------------------------------


def test_gate_result_accept_require_returns_self():
    res = result("schema", [], {"checked": 1})
    assert res.gate == "schema"
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {"checked": 1}
    assert res.require() is res


def test_gate_result_reject_require_raises_with_gate_and_errors():
    res = result("hash_lock", ["a.txt: missing", "b.txt: mismatch"])
    assert res.accepted is False
    assert res.errors == ["a.txt: missing", "b.txt: mismatch"]
    assert res.stats == {}
    with pytest.raises(GateRejected) as excinfo:
        res.require()
    message = str(excinfo.value)
    assert "hash_lock" in message
    assert "a.txt: missing" in message
    assert "b.txt: mismatch" in message


def test_gate_result_defaults_are_independent():
    first = GateResult(gate="x", accepted=True)
    second = GateResult(gate="y", accepted=False)
    first.errors.append("e")
    first.stats["k"] = 1
    assert second.errors == []
    assert second.stats == {}


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------


def test_schema_valid_object_with_nested_constraints():
    schema = {
        "type": "object",
        "required": ["id", "score", "tags"],
        "properties": {
            "id": {"type": "string", "minLength": 1, "pattern": r"^[a-z0-9_-]+$"},
            "score": {"type": "number", "minimum": 0, "maximum": 1},
            "count": {"type": "integer", "exclusiveMinimum": 0},
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "uniqueItems": True,
            },
        },
        "additionalProperties": False,
    }
    value = {"id": "abc-1", "score": 0.5, "count": 2, "tags": ["a", "b"]}
    assert validate_schema(value, schema) == []


def test_schema_type_checks_and_bool_is_not_number_or_integer():
    assert validate_schema(1, {"type": "integer"}) == []
    assert validate_schema(1, {"type": "number"}) == []
    assert validate_schema(1.5, {"type": "integer"}) != []
    assert validate_schema(True, {"type": "boolean"}) == []
    assert validate_schema(True, {"type": "null"}) != []
    assert validate_schema(None, {"type": "null"}) == []
    assert validate_schema(False, {"type": "string"}) != []

    for bad in (True, False):
        errors = validate_schema(bad, {"type": "integer"})
        assert errors and errors[0].startswith("$")
        assert "integer" in errors[0]
        assert validate_schema(bad, {"type": "number"}) != []
    assert validate_schema(1.0, {"type": "number"}) == []
    assert validate_schema("x", {"type": "object"}) != []
    assert validate_schema({}, {"type": "array"}) != []
    assert validate_schema([], {"type": "array"}) == []
    assert validate_schema([], {"type": "object"}) != []
    assert validate_schema("x", {"type": "string"}) == []
    assert validate_schema(True, {"type": "boolean"}) == []
    assert validate_schema(True, {"type": ["string", "null"]}) != []


def test_schema_type_list_and_unknown_type():
    schema = {"type": ["string", "null"]}
    assert validate_schema("x", schema) == []
    assert validate_schema(None, schema) == []
    assert validate_schema(3, schema) != []
    assert validate_schema(3, {"type": ["integer", "null"]}) == []

    errors = validate_schema("x", {"type": "mystery"})
    assert errors and "mystery" in errors[0]


def test_schema_required_nested_and_additional_properties_false():
    schema = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string"},
            "meta": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }
    errors = validate_schema({"meta": {"n": "bad", "extra": 1}, "oops": 2}, schema)
    assert any("missing required property 'name'" in e for e in errors)
    assert any(e.startswith("$.meta.n:") and "integer" in e for e in errors)
    assert any(e.startswith("$.meta.extra:") and "additional property" in e for e in errors)
    assert any(e.startswith("$.oops:") and "additional property" in e for e in errors)
    assert len(errors) == 4

    # Wrong base type for an object keyword only reports the type error.
    errors = validate_schema("not-an-object", schema)
    assert len(errors) == 1
    assert "$" in errors[0] and "object" in errors[0]


def test_schema_additional_properties_as_subschema():
    schema = {
        "type": "object",
        "properties": {"fixed": {"type": "string"}},
        "additionalProperties": {"type": "integer", "minimum": 0},
    }
    assert validate_schema({"fixed": "ok", "a": 1}, schema) == []
    errors = validate_schema({"fixed": "ok", "a": 1, "b": -1, "c": "x"}, schema)
    assert len(errors) == 2
    assert any(e.startswith("$.b:") and "minimum" in e for e in errors)
    assert any(e.startswith("$.c:") and "integer" in e for e in errors)
    assert not any(e.startswith("$.fixed") for e in errors)


def test_schema_array_items_and_size_and_unique_items():
    schema = {
        "type": "array",
        "items": {"type": "string", "minLength": 2},
        "minItems": 2,
        "maxItems": 3,
        "uniqueItems": True,
    }
    errors = validate_schema(["a", "ok", "ok", 5], schema)
    assert any(e.startswith("$[0]:") and "minLength" in e for e in errors)
    assert any(e.startswith("$[2]:") and "uniqueItems" in e for e in errors)
    assert any(e.startswith("$[3]:") and "string" in e for e in errors)
    assert any("maxItems" in e for e in errors)

    errors = validate_schema(["ok"], schema)
    assert any("minItems" in e for e in errors)

    assert validate_schema(["ok", "yes"], schema) == []
    # JSON equality: booleans are distinct from numbers.
    assert validate_schema([1, True], {"type": "array", "uniqueItems": True}) == []
    assert validate_schema([1, 1], {"type": "array", "uniqueItems": True}) != []


def test_schema_string_length_and_pattern_uses_search():
    assert validate_schema("abc", {"type": "string", "minLength": 3, "maxLength": 3}) == []
    assert validate_schema("ab", {"type": "string", "minLength": 3}) != []
    assert validate_schema("abcd", {"type": "string", "maxLength": 3}) != []
    assert validate_schema("xfoox", {"type": "string", "pattern": "foo"}) == []
    assert validate_schema("bar", {"type": "string", "pattern": "foo"}) != []
    # Invalid regex is reported as an error rather than raising.
    assert validate_schema("x", {"type": "string", "pattern": "("}) != []


def test_schema_numeric_bounds_inclusive_and_exclusive():
    assert validate_schema(0, {"type": "number", "minimum": 0}) == []
    assert validate_schema(1, {"type": "number", "maximum": 1}) == []
    assert validate_schema(-1, {"type": "number", "minimum": 0}) != []
    assert validate_schema(2, {"type": "number", "maximum": 1}) != []

    assert validate_schema(1, {"type": "number", "exclusiveMinimum": 0}) == []
    assert validate_schema(0, {"type": "number", "exclusiveMinimum": 0}) != []
    assert validate_schema(1, {"type": "number", "exclusiveMaximum": 2}) == []
    assert validate_schema(2, {"type": "number", "exclusiveMaximum": 2}) != []
    assert validate_schema(0.5, {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}) == []


def test_schema_enum_and_const_with_json_equality():
    schema = {"enum": ["a", 1, None]}
    assert validate_schema("a", schema) == []
    assert validate_schema(1, schema) == []
    assert validate_schema(None, schema) == []
    assert validate_schema("b", schema) != []

    assert validate_schema(True, {"enum": [1]}) != []
    assert validate_schema(1, {"enum": [True]}) != []

    const_schema = {"const": {"a": 1}}
    assert validate_schema({"a": 1}, const_schema) == []
    assert validate_schema({"a": 2}, const_schema) != []
    assert validate_schema({"a": True}, const_schema) != []
    assert validate_schema(None, {"const": None}) == []
    assert validate_schema(False, {"const": None}) != []


def test_schema_min_and_max_properties():
    schema = {"type": "object", "minProperties": 1, "maxProperties": 2}
    assert validate_schema({"a": 1}, schema) == []
    assert validate_schema({"a": 1, "b": 2}, schema) == []
    assert validate_schema({}, schema) != []
    errors = validate_schema({"a": 1, "b": 2, "c": 3}, schema)
    assert any("maxProperties" in e for e in errors)


def test_schema_gate_check_call_require_and_stats():
    gate = SchemaGate(
        {
            "type": "object",
            "required": ["x"],
            "properties": {"x": {"type": "integer"}},
        },
        name="payload",
    )
    ok = gate.check({"x": 1})
    assert isinstance(ok, GateResult)
    assert ok.gate == "payload"
    assert ok.accepted is True
    assert ok.errors == []
    assert ok.stats["checked"] == 1
    assert gate({"x": 1}) == ok
    assert gate.check({"x": 1}).require() is not None

    bad = gate({"x": "no"})
    assert bad.accepted is False
    assert any(e.startswith("$.x:") for e in bad.errors)
    assert bad.require is not None
    with pytest.raises(GateRejected) as excinfo:
        gate.require({"x": "no"})
    text = str(excinfo.value)
    assert "payload" in text
    assert "$.x" in text

    assert gate.check({"x": 1}).require().accepted is True


def test_schema_gate_rejects_non_mapping_schema():
    with pytest.raises(TypeError):
        SchemaGate(["not", "a", "schema"])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# hash_lock
# ---------------------------------------------------------------------------


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    data = b"hello world\n" * 1000
    path.write_bytes(data)
    assert sha256_file(path) == _digest(data)
    assert sha256_file(str(path)) == _digest(data)


def test_hash_lock_accepts_matching_files_and_reports_stats(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\x00\x01\x02")
    expected = {
        "a.txt": _digest(b"alpha"),
        "sub/b.bin": _digest(b"\x00\x01\x02").upper(),
    }
    gate = HashLockGate(expected, base_dir=Path(str(tmp_path)))
    res = gate.check()
    assert res.gate == "hash_lock"
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {"checked": 2, "missing": 0, "mismatched": 0}
    assert gate() == res
    assert gate.require().accepted is True


def test_hash_lock_missing_and_mismatched_files(tmp_path):
    (tmp_path / "changed.txt").write_text("new contents", encoding="utf-8")
    (tmp_path / "ok.txt").write_text("stable", encoding="utf-8")
    (tmp_path / "dir").mkdir()
    expected = {
        "ok.txt": _digest(b"stable"),
        "changed.txt": _digest(b"old contents"),
        "missing.txt": _digest(b"whatever"),
        "dir": _digest(b"whatever"),
    }
    gate = HashLockGate(expected, base_dir=tmp_path)
    res = gate.check()
    assert res.accepted is False
    assert res.stats == {"checked": 4, "missing": 2, "mismatched": 1}
    assert len(res.errors) == 3
    assert any("missing.txt" in e and "missing" in e for e in res.errors)
    assert any(e.startswith("dir:") and "missing" in e for e in res.errors)
    assert any("changed.txt" in e and "mismatch" in e for e in res.errors)
    assert not any(e.startswith("ok.txt") for e in res.errors)
    with pytest.raises(GateRejected) as excinfo:
        gate.require()
    text = str(excinfo.value)
    assert "hash_lock" in text
    assert "missing.txt" in text
    assert "changed.txt" in text


def test_hash_lock_sequence_pairs_absolute_paths_and_custom_name(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    (base / "inside.txt").write_text("inside", encoding="utf-8")
    expected = [
        ("inside.txt", _digest(b"inside")),
        ("../outside.txt", _digest(b"outside")),
        (str(outside), _digest(b"outside")),
    ]
    gate = HashLockGate(expected, base_dir=base, name="frozen")
    res = gate.check()
    assert res.gate == "frozen"
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {"checked": 3, "missing": 0, "mismatched": 0}

    abs_only = HashLockGate([(str(outside), _digest(b"outside"))])
    assert abs_only.check().accepted is True


def test_hash_lock_empty_expected_accepts(tmp_path):
    for empty in ({}, []):
        gate = HashLockGate(empty, base_dir=tmp_path)
        res = gate.check()
        assert res.accepted is True
        assert res.errors == []
        assert res.stats == {"checked": 0, "missing": 0, "mismatched": 0}


def test_hash_lock_validates_hash_format_and_manifest_shape(tmp_path):
    digest = _digest(b"x")
    for bad in ("not-a-hash", digest[:-1], digest + "0", "g" * 64):
        with pytest.raises(ValueError):
            HashLockGate({"a.txt": bad}, base_dir=tmp_path)
    with pytest.raises(ValueError):
        HashLockGate([("a.txt", digest[:-1])])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        HashLockGate([("only-path",)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        HashLockGate({"": digest})
    with pytest.raises(ValueError):
        HashLockGate({1: digest})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        HashLockGate("not-a-manifest")  # type: ignore[arg-type]


def test_load_hash_manifest_json_mapping_helper(tmp_path):
    file_path = tmp_path / "payload.txt"
    file_path.write_text("payload", encoding="utf-8")
    manifest = {"payload.txt": _digest(b"payload")}
    manifest_path = tmp_path / "locks.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_hash_manifest(manifest_path)
    assert loaded == manifest
    gate = HashLockGate(loaded, base_dir=tmp_path)
    assert gate.check().accepted is True

    bad_shapes = [
        ["not", "a", "mapping"],
        {"payload.txt": 123},
        {"payload.txt": "not-a-hash"},
    ]
    for index, bad in enumerate(bad_shapes):
        bad_path = tmp_path / f"bad-{index}.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            load_hash_manifest(bad_path)

    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hash_manifest(invalid_json)


def test_hash_lock_does_not_modify_files_or_create_artifacts(tmp_path):
    locked = tmp_path / "locked.txt"
    locked.write_text("original", encoding="utf-8")
    before_bytes = locked.read_bytes()
    before_mtime = locked.stat().st_mtime_ns
    entries_before = sorted(p.name for p in tmp_path.iterdir())

    expected = {
        "locked.txt": _digest(b"different"),
        "absent.txt": _digest(b"absent"),
    }
    gate = HashLockGate(expected, base_dir=tmp_path)
    res = gate.check()
    assert res.accepted is False
    with pytest.raises(GateRejected):
        res.require()

    assert locked.read_bytes() == before_bytes
    assert locked.stat().st_mtime_ns == before_mtime
    assert sorted(p.name for p in tmp_path.iterdir()) == entries_before


# ---------------------------------------------------------------------------
# license_registry
# ---------------------------------------------------------------------------


def _source(source_id: str, license_id: str = "MIT", **extra):
    entry = {
        "id": source_id,
        "url": f"https://example.test/{source_id}",
        "license": license_id,
        "commit": f"commit-{source_id}",
    }
    entry.update(extra)
    return entry


def test_license_registry_accepts_active_sources_and_normalizes_licenses():
    sources = [
        _source("mit-exact", "MIT"),
        _source("apache-exact", "Apache-2.0"),
        _source("apache-space", "Apache 2.0"),
        _source("apache-license", "Apache License 2.0"),
        _source("apache-underscore", "apache_2.0"),
        _source("mit-lower", "mit"),
        _source("apache-upper", "APACHE-2.0"),
        _source("status-active-upper", "MIT", status=" ACTIVE "),
    ]
    gate = LicenseRegistryGate(sources)
    res = gate.check()
    assert res.gate == "license_registry"
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {
        "total_sources": 8,
        "active_sources": 8,
        "allowed": ["MIT", "Apache-2.0"],
        "errors": 0,
    }
    assert gate() == res
    assert gate.require().accepted is True


def test_license_registry_accepts_registry_and_id_mapping_shapes():
    list_registry = {
        "version": 1,
        "sources": [
            _source("list-src", "MIT"),
            {
                "name": "named-src",
                "url": "https://example.test/named",
                "license": "Apache-2.0",
                "commit": "abc",
            },
        ],
    }
    gate = LicenseRegistryGate(list_registry)
    res = gate.check()
    assert res.accepted is True
    assert res.stats["total_sources"] == 2
    assert res.stats["active_sources"] == 2

    dict_registry = {
        "sources": {
            "merged-src": {
                "url": "https://example.test/merged",
                "license": "MIT",
                "commit": "abc",
            },
            "kept-src": _source("explicit-id", "Apache-2.0"),
        }
    }
    res = LicenseRegistryGate(dict_registry).check()
    assert res.accepted is True
    assert res.stats["total_sources"] == 2
    assert res.stats["active_sources"] == 2

    raw_mapping = {
        "raw-src": {
            "url": "https://example.test/raw",
            "license": "MIT",
            "commit": "abc",
        },
        "other-src": _source("custom-id", "Apache-2.0"),
    }
    res = LicenseRegistryGate(raw_mapping).check()
    assert res.accepted is True
    assert res.stats["total_sources"] == 2
    assert res.stats["active_sources"] == 2

    generator = (_source(f"gen-{i}") for i in range(2))
    res = LicenseRegistryGate(generator).check()
    assert res.accepted is True
    assert res.stats["active_sources"] == 2


def test_license_registry_filters_inactive_sources_before_validation():
    sources = [
        _source("active-one", "MIT"),
        {"id": "draft-bad", "status": "draft", "license": "GPL-3.0"},
        {"id": "archived-bad", "status": "archived", "url": ""},
        {"status": "DEPRECATED", "license": "Elastic-2.0"},
    ]
    gate = LicenseRegistryGate(sources)
    res = gate.check()
    assert res.accepted is True
    assert res.errors == []
    assert res.stats["total_sources"] == 4
    assert res.stats["active_sources"] == 1

    # A missing status is treated as "active", then matched against `statuses`.
    custom = LicenseRegistryGate(
        [
            _source("approved", status="approved"),
            _source("plain-no-status"),
            _source("active-not-in-statuses", status="active"),
        ],
        statuses=("approved",),
    )
    res = custom.check()
    assert res.accepted is True
    assert res.stats["total_sources"] == 3
    assert res.stats["active_sources"] == 1

    custom_with_active = LicenseRegistryGate(
        [
            _source("approved", status="approved"),
            _source("plain-no-status"),
            _source("active-explicit", status="active"),
        ],
        statuses=("approved", "active"),
    )
    res = custom_with_active.check()
    assert res.accepted is True
    assert res.stats["total_sources"] == 3
    assert res.stats["active_sources"] == 3


@pytest.mark.parametrize("empty_sources", [[], {}, {"sources": []}, {"sources": {}}])
def test_license_registry_rejects_no_active_sources(empty_sources):
    gate = LicenseRegistryGate(empty_sources)
    res = gate.check()
    assert res.accepted is False
    assert res.stats["total_sources"] == 0
    assert res.stats["active_sources"] == 0
    assert any("no active sources" in e for e in res.errors)
    with pytest.raises(GateRejected) as excinfo:
        gate.require()
    assert "license_registry" in str(excinfo.value)
    assert "no active sources" in str(excinfo.value)


def test_license_registry_rejects_when_only_inactive_sources_remain():
    gate = LicenseRegistryGate([{"id": "draft-only", "status": "draft"}])
    res = gate.check()
    assert res.accepted is False
    assert res.stats["total_sources"] == 1
    assert res.stats["active_sources"] == 0
    assert any("no active sources" in e for e in res.errors)


def test_license_registry_reports_missing_required_fields_with_source_names():
    gate = LicenseRegistryGate([{"id": "src-a", "url": "", "license": "MIT"}])
    res = gate.check()
    assert res.accepted is False
    assert res.stats["active_sources"] == 1
    assert res.stats["errors"] == 2
    assert len(res.errors) == 2
    assert any("src-a" in e and "url" in e for e in res.errors)
    assert any("src-a" in e and "commit" in e for e in res.errors)
    with pytest.raises(GateRejected) as excinfo:
        gate.require()
    assert "src-a" in str(excinfo.value)

    missing_id = LicenseRegistryGate(
        [{"url": "https://example.test/x", "license": "MIT", "commit": "abc"}]
    ).check()
    assert missing_id.accepted is False
    assert len(missing_id.errors) == 1
    assert "source[0]" in missing_id.errors[0]
    assert "id" in missing_id.errors[0]

    merged_key = LicenseRegistryGate(
        {
            "sources": {
                "key-id": {"url": "", "license": "MIT", "commit": "abc"},
            }
        }
    ).check()
    assert merged_key.accepted is False
    assert any("key-id" in e and "url" in e for e in merged_key.errors)

    name_alias = LicenseRegistryGate(
        [{"name": "name-only", "url": "https://example.test/n", "license": "MIT", "commit": "abc"}]
    ).check()
    assert name_alias.accepted is True
    assert name_alias.stats["active_sources"] == 1


@pytest.mark.parametrize("bad_license", ["GPL-3.0", "GPL-2.0", "CC-BY-NC", "Elastic-2.0", "MIT OR GPL-3.0"])
def test_license_registry_rejects_disallowed_licenses(bad_license):
    gate = LicenseRegistryGate([_source("bad-lic", bad_license)])
    res = gate.check()
    assert res.accepted is False
    assert len(res.errors) == 1
    assert "bad-lic" in res.errors[0]
    assert "license" in res.errors[0]
    assert "not allowed" in res.errors[0]
    assert res.stats["errors"] == 1


@pytest.mark.parametrize("missing_license", [{}, {"license": None}, {"license": ""}, {"license": "   "}])
def test_license_registry_rejects_missing_or_empty_license(missing_license):
    entry = {"id": "no-lic", "url": "https://example.test/x", "commit": "abc", **missing_license}
    res = LicenseRegistryGate([entry]).check()
    assert res.accepted is False
    assert len(res.errors) == 1
    assert "no-lic" in res.errors[0]
    assert "license" in res.errors[0]


def test_license_registry_rejects_non_string_license_value():
    entry = _source("weird-lic")
    entry["license"] = ["MIT"]
    res = LicenseRegistryGate([entry]).check()
    assert res.accepted is False
    assert len(res.errors) == 1
    assert "weird-lic" in res.errors[0]
    assert "license" in res.errors[0]


def test_license_registry_check_overrides_without_mutating_gate():
    gate = LicenseRegistryGate([_source("mit-src", "MIT")], allowed=("MIT",))
    assert gate.check().accepted is True

    res = gate.check(allowed=["Apache-2.0"])
    assert res.accepted is False
    assert res.stats["allowed"] == ["Apache-2.0"]
    assert any("mit-src" in e and "license" in e for e in res.errors)

    res = gate.check(
        sources=[_source("apache-src", "Apache-2.0")],
        allowed=["Apache 2.0"],
    )
    assert res.accepted is True
    assert res.stats["total_sources"] == 1
    assert res.stats["allowed"] == ["Apache 2.0"]

    res = gate.check(sources=[_source("gpl-src", "GPL-3.0")], allowed=["GPL-3.0"])
    assert res.accepted is True

    # Original configuration is still intact.
    assert gate.check().accepted is True
    assert gate.check().stats["allowed"] == ["MIT"]


def test_license_registry_custom_required_fields_statuses_and_name():
    gate = LicenseRegistryGate(
        [
            {
                "id": "custom",
                "url": "https://example.test/c",
                "license": "MIT",
                "status": "approved",
            }
        ],
        required_fields=("id", "url"),
        statuses=("approved",),
        name="source_registry",
    )
    res = gate.check()
    assert res.gate == "source_registry"
    assert res.accepted is True

    extra_required = LicenseRegistryGate(
        [_source("needs-version")],
        required_fields=("id", "url", "license", "commit", "version"),
    ).check()
    assert extra_required.accepted is False
    assert any("needs-version" in e and "version" in e for e in extra_required.errors)

    no_license = LicenseRegistryGate(
        [{"id": "no-license", "url": "https://example.test/x", "commit": "abc"}],
        required_fields=("id", "url", "commit"),
    ).check()
    assert no_license.accepted is False
    assert any("no-license" in e and "license" in e for e in no_license.errors)


def test_license_registry_rejects_malformed_sources():
    for bad in (
        "not-a-source-list",
        [1, 2],
        [{"id": "ok"}, "not-a-mapping"],
        {"sources": "nope"},
        {"sources": [1]},
        {"bad": "value"},
        {"id": "not-sources-mapping"},  # type: ignore[dict-item]
    ):
        with pytest.raises(ValueError):
            LicenseRegistryGate(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# overlap
# ---------------------------------------------------------------------------


def test_normalize_text_and_text_sha256():
    assert normalize_text("  Hello\tWORLD\n\nAgain  ") == "hello world again"
    assert normalize_text("Ｈｅｌｌｏ　Ｗｏｒｌｄ") == "hello world"
    assert normalize_text("ﬁle") == "file"
    assert normalize_text("") == ""
    assert normalize_text("   \n\t ") == ""
    assert text_sha256("  Hello   WORLD ") == text_sha256("hello world")
    assert text_sha256("hello world") == hashlib.sha256(b"hello world").hexdigest()
    assert text_sha256("hello world") != text_sha256("hello worlds")


def test_overlap_gate_defaults_to_exact_normalized_overlap_only():
    forbidden = [
        {"id": "eval-1", "text": "The quick   brown fox\njumps over the lazy dog."},
    ]
    gate = OverlapGate(forbidden)
    clean = gate.check(
        [{"id": "cand-ok", "text": "A completely different sentence about data curation."}]
    )
    assert clean.gate == "overlap"
    assert clean.accepted is True
    assert clean.errors == []
    assert clean.stats == {
        "max_jaccard": 0.0,
        "exact_overlaps": 0,
        "near_overlaps": 0,
        "candidate_count": 1,
        "forbidden_count": 1,
    }

    res = gate.check(
        [
            {"id": "cand-ok", "text": "A completely different sentence about data curation."},
            {"id": "cand-dup", "text": "  the QUICK brown fox jumps over the lazy dog.  "},
        ]
    )
    assert res.accepted is False
    assert res.stats == {
        "max_jaccard": 0.0,
        "exact_overlaps": 1,
        "near_overlaps": 0,
        "candidate_count": 2,
        "forbidden_count": 1,
    }
    assert len(res.errors) == 1
    error = res.errors[0]
    assert "exact overlap" in error
    assert "cand-dup" in error
    assert "eval-1" in error
    assert "text" in error
    assert gate([{"id": "cand-dup", "text": "the quick brown fox jumps over the lazy dog."}]) == (
        gate.check([{"id": "cand-dup", "text": "the quick brown fox jumps over the lazy dog."}])
    )
    with pytest.raises(GateRejected) as excinfo:
        gate.require([{"id": "cand-dup", "text": "the quick brown fox jumps over the lazy dog."}])
    text = str(excinfo.value)
    assert "overlap" in text
    assert "cand-dup" in text
    assert "eval-1" in text


def test_overlap_gate_plain_string_records_use_index_ids():
    forbidden = ["alpha beta gamma", "delta epsilon"]
    candidates = ["unrelated text", "  ALPHA   beta\tgamma "]
    gate = OverlapGate(forbidden, name="eval_leak")
    res = gate.check(candidates)
    assert res.gate == "eval_leak"
    assert res.accepted is False
    assert res.stats["candidate_count"] == 2
    assert res.stats["forbidden_count"] == 2
    assert res.stats["exact_overlaps"] == 1
    assert len(res.errors) == 1
    error = res.errors[0]
    assert "candidate '1'" in error
    assert "forbidden '0'" in error
    assert "text" in error


def test_overlap_gate_skips_empty_texts_and_empty_inputs():
    forbidden = [
        {"id": "f-empty", "text": "   \n"},
        {"text": None},
        {"id": "f-real", "text": "real eval text"},
    ]
    candidates = [
        {"id": "c-empty", "text": ""},
        {"id": "c-none"},
        {"id": "c-ws", "text": "\t "},
        {"id": "c-ok", "text": "totally different"},
    ]
    gate = OverlapGate(forbidden, jaccard_threshold=0.2)
    res = gate.check(candidates)
    assert res.accepted is True
    assert res.errors == []
    assert res.stats == {
        "max_jaccard": 0.0,
        "exact_overlaps": 0,
        "near_overlaps": 0,
        "candidate_count": 4,
        "forbidden_count": 3,
    }

    empty_candidates = gate.check([])
    assert empty_candidates.accepted is True
    assert empty_candidates.stats["candidate_count"] == 0
    assert empty_candidates.stats["forbidden_count"] == 3
    assert empty_candidates.stats["exact_overlaps"] == 0
    assert empty_candidates.stats["near_overlaps"] == 0
    assert empty_candidates.stats["max_jaccard"] == 0.0

    no_forbidden = OverlapGate([], jaccard_threshold=0.2)
    res = no_forbidden.check([{"id": "c1", "text": "anything at all"}])
    assert res.accepted is True
    assert res.errors == []
    assert res.stats["candidate_count"] == 1
    assert res.stats["forbidden_count"] == 0
    assert res.stats["max_jaccard"] == 0.0


def test_overlap_gate_near_duplicates_with_word_ngram_jaccard():
    forbidden = [{"id": "sealed-1", "text": "the quick brown fox jumps over the lazy dog"}]
    gate = OverlapGate(forbidden, ngram_size=5, jaccard_threshold=0.5)

    # Exact matches count as exact only, even when near checking is enabled.
    exact = gate.check([{"id": "cand-exact", "text": "the quick brown fox jumps over the lazy dog"}])
    assert exact.accepted is False
    assert exact.stats["exact_overlaps"] == 1
    assert exact.stats["near_overlaps"] == 0
    assert exact.stats["max_jaccard"] == pytest.approx(1.0)
    assert len(exact.errors) == 1
    assert "exact overlap" in exact.errors[0]

    near = gate.check([{"id": "cand-near", "text": "the quick brown fox jumps over the lazy cat"}])
    assert near.accepted is False
    assert near.stats["exact_overlaps"] == 0
    assert near.stats["near_overlaps"] == 1
    assert near.stats["max_jaccard"] == pytest.approx(4 / 6)
    assert near.stats["candidate_count"] == 1
    assert near.stats["forbidden_count"] == 1
    assert len(near.errors) == 1
    error = near.errors[0]
    assert "near overlap" in error
    assert "jaccard" in error
    assert "cand-near" in error
    assert "sealed-1" in error
    assert "text" in error
    with pytest.raises(GateRejected):
        gate.require([{"id": "cand-near", "text": "the quick brown fox jumps over the lazy cat"}])

    # Below threshold: accepted, but max_jaccard is still reported.
    strict = OverlapGate(forbidden, ngram_size=5, jaccard_threshold=0.8)
    below = strict.check([{"id": "cand-near", "text": "the quick brown fox jumps over the lazy cat"}])
    assert below.accepted is True
    assert below.errors == []
    assert below.stats["near_overlaps"] == 0
    assert below.stats["max_jaccard"] == pytest.approx(4 / 6)


def test_overlap_gate_short_text_fallback_and_punctuation_only_tokens():
    # One-token texts fall back to their single token tuple.
    one_token = OverlapGate([{"id": "f", "text": "hello"}], ngram_size=5, jaccard_threshold=1.0)
    res = one_token.check([{"id": "c", "text": "hello!"}])
    assert res.accepted is False
    assert res.stats["exact_overlaps"] == 0
    assert res.stats["near_overlaps"] == 1
    assert res.stats["max_jaccard"] == pytest.approx(1.0)
    assert "near overlap" in res.errors[0]

    # Two-token texts with ngram_size=5 use the whole tuple, so differing tokens score 0.
    short = OverlapGate(
        [{"id": "f", "text": "alpha beta"}],
        ngram_size=5,
        jaccard_threshold=0.5,
    )
    res = short.check([{"id": "c", "text": "alpha gamma"}])
    assert res.accepted is True
    assert res.stats["max_jaccard"] == 0.0

    # Non-empty normalized texts with no word tokens never match each other.
    punctuation = OverlapGate(
        [{"id": "f", "text": "!!!"}],
        ngram_size=3,
        jaccard_threshold=0.5,
    )
    res = punctuation.check([{"id": "c", "text": "???"}])
    assert res.accepted is True
    assert res.stats["max_jaccard"] == 0.0


def test_overlap_gate_custom_fields_ids_and_mixed_records():
    forbidden = [
        {"source_id": "f-map", "body": "forbidden text here"},
        "plain forbidden string",
    ]
    gate = OverlapGate(
        forbidden,
        candidate_text_fields=("prompt", "completion"),
        forbidden_text_fields=("body",),
        id_field="source_id",
        ngram_size=3,
    )
    res = gate.check(
        [
            {"source_id": "cand-1", "prompt": "Forbidden   text HERE", "completion": "other"},
            {"source_id": "cand-2", "prompt": "x", "completion": "plain forbidden string"},
            {"prompt": "plain forbidden string"},
        ]
    )
    assert res.accepted is False
    assert res.stats["exact_overlaps"] == 3
    assert res.stats["candidate_count"] == 3
    assert res.stats["forbidden_count"] == 2
    assert len(res.errors) == 3
    first, second, third = res.errors
    assert "cand-1" in first and "f-map" in first
    assert "prompt" in first and "body" in first
    assert "cand-2" in second and "forbidden '1'" in second
    assert "completion" in second and "text" in second
    assert "candidate '2'" in third and "forbidden '1'" in third

    # Fields not named in candidate_text_fields are not inspected.
    ignored = gate.check([{"source_id": "cand-3", "notes": "forbidden text here"}])
    assert ignored.accepted is True
    assert ignored.stats["exact_overlaps"] == 0

    # forbidden_text_fields defaults to candidate_text_fields.
    default_fields = OverlapGate(
        [{"id": "f", "prompt": "same words"}],
        candidate_text_fields=("prompt",),
    )
    assert default_fields.check([{"id": "c", "prompt": "same words"}]).accepted is False


def test_overlap_gate_config_validation_and_repeated_checks():
    for bad_size in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            OverlapGate([], ngram_size=bad_size)  # type: ignore[arg-type]
    for bad_threshold in (-0.1, 0.0, 1.5, float("nan"), True, "0.5"):
        with pytest.raises(ValueError):
            OverlapGate([], jaccard_threshold=bad_threshold)  # type: ignore[arg-type]

    gate = OverlapGate([{"id": "f", "text": "same words here"}], jaccard_threshold=0.5)
    first = gate.check([{"id": "c1", "text": "same words here"}])
    assert first.accepted is False
    second = gate.check([{"id": "c2", "text": "completely unrelated content"}])
    assert second.accepted is True
    assert second.errors == []
    assert second.stats["exact_overlaps"] == 0
    assert second.stats["near_overlaps"] == 0


# ---------------------------------------------------------------------------
# package exports
# ---------------------------------------------------------------------------


def test_gates_package_exports_public_api():
    import struaxis.adapters.gates as gates

    assert gates.GateResult is GateResult
    assert gates.SchemaGate is SchemaGate
    assert gates.validate_schema is validate_schema
    assert gates.HashLockGate is HashLockGate
    assert gates.load_hash_manifest is load_hash_manifest
    assert gates.LicenseRegistryGate is LicenseRegistryGate
    assert gates.OverlapGate is OverlapGate
    assert gates.normalize_text is normalize_text
    assert {
        "GateResult",
        "SchemaGate",
        "validate_schema",
        "HashLockGate",
        "load_hash_manifest",
        "LicenseRegistryGate",
        "OverlapGate",
        "normalize_text",
    } <= set(gates.__all__)
