"""TOML/JSON config loading, dotted keys and CLI input parsing."""

from __future__ import annotations

import json

import pytest

from struaxis.config import (
    ConfigError,
    deep_merge,
    get_dotted,
    load_config,
    parse_input_value,
    parse_inputs,
    select_config,
)
from struaxis.core.errors import StruaxisError


def test_config_error_is_struaxis_error():
    assert issubclass(ConfigError, StruaxisError)


def test_load_toml_and_json_configs(tmp_path):
    toml_path = tmp_path / "cfg.toml"
    toml_path.write_text(
        '[pipeline]\nfactory = "demo:build"\n[pipeline.config]\nfactor = 2\n[inputs]\nn = 7\n',
        encoding="utf-8",
    )
    data = load_config(toml_path)
    assert data == {"pipeline": {"factory": "demo:build", "config": {"factor": 2}}, "inputs": {"n": 7}}

    json_path = tmp_path / "cfg.json"
    json_path.write_text(json.dumps({"pipeline": {"factory": "demo:build"}}), encoding="utf-8")
    assert load_config(json_path) == {"pipeline": {"factory": "demo:build"}}

    inline_path = tmp_path / "inline.json"
    inline_path.write_text('{"x": 1}', encoding="utf-8")
    assert load_config(inline_path)["x"] == 1


def test_load_config_rejects_missing_unknown_or_invalid(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("not = [valid", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
    other = tmp_path / "cfg.yaml"
    other.write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(other)
    not_obj = tmp_path / "list.json"
    not_obj.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(not_obj)


def test_load_config_accepts_mapping_directly():
    data = {"a": 1}
    assert load_config(data) == data


def test_deep_merge_and_dotted_lookup():
    base = {"a": {"b": 1, "c": 2}, "keep": True}
    merged = deep_merge(base, {"a": {"b": 9}, "new": [1]})
    assert merged == {"a": {"b": 9, "c": 2}, "keep": True, "new": [1]}
    assert base["a"]["b"] == 1  # no mutation
    assert get_dotted(merged, "a.b") == 9
    assert get_dotted(merged, "a.missing", "fallback") == "fallback"
    assert get_dotted({"a.b": "literal"}, "a.b") == "literal"
    assert get_dotted({"a": {"b": None}}, "a.b", "missing") is None


def test_select_config_returns_declared_keys_only_including_missing_none():
    config = {"a": {"b": 1, "ignored": 2}, "flag": True, "a.b": "literal", "x": None}
    selected = select_config(config, ["a.b", "flag", "missing", "x"])
    assert selected == {"a.b": "literal", "flag": True, "missing": None, "x": None}
    assert select_config(config, []) == {}
    nested = {"a": {"b": 1}}
    assert select_config(nested, ["a.b"]) == {"a.b": 1}


def test_parse_input_value_modes(tmp_path):
    assert parse_input_value("5") == 5
    assert parse_input_value("2.5") == 2.5
    assert parse_input_value("true") is True
    assert parse_input_value("null") is None
    assert parse_input_value("hello world") == "hello world"
    assert parse_input_value('{"a": 1}') == {"a": 1}
    assert parse_input_value(":=[1, 2]") == [1, 2]
    assert parse_input_value(":=not-json") == "not-json"
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    assert parse_input_value(f"@{target}") == str(target)
    assert parse_input_value(f"@{target}", base_dir=tmp_path) == str(target)
    assert parse_input_value("@relative.txt", base_dir=tmp_path) == str(tmp_path / "relative.txt")
    assert parse_input_value(":=\"string\"") == "string"


def test_parse_inputs_merges_base_and_overrides(tmp_path):
    base = {"n": 1, "name": "base"}
    parsed = parse_inputs(["n=2", "flag=true", "path=@rel.txt"], base=base, base_dir=tmp_path)
    assert parsed == {"n": 2, "name": "base", "flag": True, "path": str(tmp_path / "rel.txt")}
    with pytest.raises(ValueError):
        parse_inputs(["missing_equals"])
    with pytest.raises(ValueError):
        parse_inputs(["=value"])
    with pytest.raises(ValueError):
        parse_inputs(["empty="])
    assert base == {"n": 1, "name": "base"}
