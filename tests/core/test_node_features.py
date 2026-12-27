"""Node declarations: dependency metadata, timeouts, source fingerprints and map nodes."""

from __future__ import annotations

import importlib
import importlib.util
import json
import linecache
import re
import shutil
import sys
from pathlib import Path

import pytest

from struaxis import JSON, File, MapNodeSpec, NodeTimeoutError, Text, Value, map_node, node
from struaxis.core.errors import NodeExecutionError, RetryableError
from struaxis.core.node import NodeSpec, RetryPolicy, source_fingerprint
from struaxis.core.pipeline import Pipeline

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_node_timeout_error_hierarchy():
    assert issubclass(NodeTimeoutError, NodeExecutionError)
    assert issubclass(NodeTimeoutError, RetryableError)


def test_node_dependency_fields_defaults_and_to_dict():
    @node(name="work", inputs={"x": Value}, outputs={"out": JSON}, timeout_seconds=3)
    def work(ctx, inputs, config):
        return {"out": inputs["x"]}

    assert work.source_files == ()
    assert work.config_files == ()
    assert work.env_keys == ()
    assert work.timeout_seconds == 3.0

    @node(
        name="dep",
        inputs={"x": Value},
        outputs={"out": JSON},
        source_files=["src/a.py", "src/b.py"],
        config_files=("config/app.toml",),
        env_keys={"MY_ENV"},
        timeout_seconds=0.5,
    )
    def dep(ctx, inputs, config):
        return {"out": inputs["x"]}

    assert dep.source_files == ("src/a.py", "src/b.py")
    assert dep.config_files == ("config/app.toml",)
    assert dep.env_keys == ("MY_ENV",)
    assert dep.timeout_seconds == 0.5

    pipeline = Pipeline(name="deps", nodes=[dep], inputs={"x": Value}, bindings={"dep.x": "x"})
    data = json.loads(json.dumps(pipeline.to_dict()))
    summary = data["nodes"][0]
    assert summary["source_files"] == ["src/a.py", "src/b.py"]
    assert summary["config_files"] == ["config/app.toml"]
    assert summary["env_keys"] == ["MY_ENV"]
    assert summary["timeout_seconds"] == 0.5


def test_node_default_timeout_is_none_and_in_to_dict():
    spec = NodeSpec(name="plain", fn=lambda ctx, inputs, config: {}, outputs={"out": JSON})
    assert spec.timeout_seconds is None
    pipeline = Pipeline(name="plain", nodes=[spec])
    assert pipeline.to_dict()["nodes"][0]["timeout_seconds"] is None
    assert pipeline.to_dict()["nodes"][0]["source_files"] == []
    assert pipeline.to_dict()["nodes"][0]["config_files"] == []
    assert pipeline.to_dict()["nodes"][0]["env_keys"] == []


@pytest.mark.parametrize("field", ["source_files", "config_files", "env_keys"])
@pytest.mark.parametrize("bad_value", ["single.py", [""], ["  "], [1], {"a": 1}, b"x"])
def test_node_rejects_bad_dependency_sequences(field, bad_value):
    with pytest.raises(ValueError):

        @node(**{field: bad_value})
        def bad(ctx, inputs, config):
            return {}


@pytest.mark.parametrize(
    "bad_timeout",
    [True, False, 0, 0.0, -1, -0.5, "1", float("nan"), float("inf"), float("-inf")],
)
def test_node_rejects_invalid_timeout_values(bad_timeout):
    with pytest.raises(ValueError):

        @node(timeout_seconds=bad_timeout)
        def bad(ctx, inputs, config):
            return {}


def test_map_node_defaults_and_to_dict():
    @map_node(name="embed")
    def embed(ctx, item, config):
        return {"value": item}

    assert isinstance(embed, MapNodeSpec)
    assert isinstance(embed, NodeSpec)
    assert embed.name == "embed"
    assert embed.version == "1"
    assert embed.inputs == {"items": JSON}
    assert embed.outputs == {"results": JSON}
    assert embed.items_input == "items"
    assert embed.results_output == "results"
    assert embed.max_concurrency == 4
    assert embed.retry_policy == RetryPolicy()
    assert HEX64.match(embed.source_fingerprint)

    pipeline = Pipeline(name="map-pipe", nodes=[embed], inputs={"items": JSON}, bindings={"embed.items": "items"})
    summary = pipeline.to_dict()["nodes"][0]
    assert summary["map"] == {
        "max_concurrency": 4,
        "items_input": "items",
        "results_output": "results",
    }
    assert summary["inputs"] == {"items": "json"}
    assert summary["outputs"] == {"results": "json"}


def test_map_node_custom_names_metadata_and_decorator_form():
    @map_node(
        name="score",
        version="2",
        inputs={"records": Value},
        outputs={"scores": Value},
        items_input="records",
        results_output="scores",
        config_keys=["scale"],
        max_concurrency=3,
        retries=2,
        source_files=["scorer.py"],
        config_files=["scorer.json"],
        env_keys=["SCORER_MODE"],
        timeout_seconds=4,
        cache=False,
        resources=["cpu"],
    )
    def score(ctx, item, config):
        return item

    assert score.name == "score"
    assert score.version == "2"
    assert score.inputs == {"records": Value}
    assert score.outputs == {"scores": Value}
    assert score.items_input == "records"
    assert score.results_output == "scores"
    assert score.config_keys == ("scale",)
    assert score.max_concurrency == 3
    assert score.retry_policy == RetryPolicy(max_retries=2)
    assert score.source_files == ("scorer.py",)
    assert score.config_files == ("scorer.json",)
    assert score.env_keys == ("SCORER_MODE",)
    assert score.timeout_seconds == 4.0
    assert score.cache is False
    assert score.resources == ("cpu",)

    @map_node
    def bare(ctx, item, config):
        return item

    assert isinstance(bare, MapNodeSpec)
    assert bare.name == "bare"
    assert bare.inputs == {"items": JSON}


@pytest.mark.parametrize("bad_inputs", [{}, {"a": JSON, "b": JSON}])
def test_map_node_requires_exactly_one_input(bad_inputs):
    with pytest.raises(ValueError):

        @map_node(inputs=bad_inputs)
        def bad(ctx, item, config):
            return item


@pytest.mark.parametrize("bad_outputs", [{}, {"a": JSON, "b": JSON}])
def test_map_node_requires_exactly_one_output(bad_outputs):
    with pytest.raises(ValueError):

        @map_node(outputs=bad_outputs)
        def bad(ctx, item, config):
            return item


@pytest.mark.parametrize("bad_marker", [File, Text, "bad"])
def test_map_node_output_must_be_json_or_value_marker(bad_marker):
    with pytest.raises((ValueError, TypeError)):

        @map_node(outputs={"results": bad_marker})
        def bad(ctx, item, config):
            return item


@pytest.mark.parametrize("bad_concurrency", [0, -1, True, False, 1.5, "2"])
def test_map_node_validates_max_concurrency(bad_concurrency):
    with pytest.raises(ValueError):

        @map_node(max_concurrency=bad_concurrency)
        def bad(ctx, item, config):
            return item


def test_map_node_rejects_mismatched_items_input_and_results_output():
    with pytest.raises(ValueError):

        @map_node(inputs={"records": JSON}, items_input="items")
        def bad_input(ctx, item, config):
            return item

    with pytest.raises(ValueError):

        @map_node(outputs={"rows": JSON}, results_output="results")
        def bad_output(ctx, item, config):
            return item


def test_source_fingerprint_reflects_module_source_helpers_and_is_path_free(tmp_path, monkeypatch):
    module_path = tmp_path / "fp_helper_mod.py"
    original_source = (
        "def helper(value):\n"
        "    return value + 1\n"
        "\n"
        "def compute(ctx, inputs, config):\n"
        "    return helper(inputs['n'])\n"
    )
    updated_source = original_source.replace("value + 1", "value + 2")
    module_path.write_text(original_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    def purge_module() -> None:
        sys.modules.pop("fp_helper_mod", None)
        Path(importlib.util.cache_from_source(str(module_path))).unlink(missing_ok=True)
        shutil.rmtree(tmp_path / "__pycache__", ignore_errors=True)
        importlib.invalidate_caches()
        linecache.clearcache()

    purge_module()
    try:
        mod = importlib.import_module("fp_helper_mod")
        fp1 = source_fingerprint(mod.compute)
        assert HEX64.match(fp1)
        assert fp1 == source_fingerprint(mod.compute)
        assert str(tmp_path) not in fp1

        module_path.write_text(updated_source, encoding="utf-8")
        fp_edited = source_fingerprint(mod.compute)
        assert HEX64.match(fp_edited)
        assert fp_edited != fp1

        purge_module()
        reloaded = importlib.import_module("fp_helper_mod")
        assert reloaded.compute(None, {"n": 1}, {}) == 3
        fp2 = source_fingerprint(reloaded.compute)
        assert HEX64.match(fp2)
        assert fp2 != fp1
        assert fp2 == source_fingerprint(reloaded.compute)
        assert str(tmp_path) not in fp2

        def replacement_helper(value):
            return value * 10

        reloaded.compute.__globals__["helper"] = replacement_helper
        fp3 = source_fingerprint(reloaded.compute)
        assert fp3 != fp2
    finally:
        sys.modules.pop("fp_helper_mod", None)
        linecache.clearcache()


def test_source_fingerprint_handles_dynamic_helpers_cycles_and_unsafes():
    ns1: dict = {"__name__": "dyn_fp_mod"}
    exec(
        "def helper(x):\n    return x + 1\n"
        "def compute(ctx, inputs, config):\n    return helper(inputs['n'])\n",
        ns1,
    )
    ns2: dict = {"__name__": "dyn_fp_mod"}
    exec(
        "def helper(x):\n    return x + 2\n"
        "def compute(ctx, inputs, config):\n    return helper(inputs['n'])\n",
        ns2,
    )
    fp1 = source_fingerprint(ns1["compute"])
    fp2 = source_fingerprint(ns2["compute"])
    assert HEX64.match(fp1)
    assert fp1 != fp2

    cycle: list = []
    cycle.append(cycle)
    ns3: dict = {"__name__": "dyn_cycle_mod", "cycle": cycle, "sentinel": object()}
    exec(
        "def cyclic(ctx, inputs, config):\n"
        "    return cycle[0], sentinel\n",
        ns3,
    )
    fp_cycle = source_fingerprint(ns3["cyclic"])
    assert HEX64.match(fp_cycle)
    assert fp_cycle == source_fingerprint(ns3["cyclic"])

    assert HEX64.match(source_fingerprint(lambda ctx, inputs, config: None))
    assert HEX64.match(source_fingerprint(len))
