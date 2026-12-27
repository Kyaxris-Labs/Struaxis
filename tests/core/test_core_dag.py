"""Core DAG contracts: nodes, graphs, pipelines and node contexts."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import pytest

from struaxis.core.context import NodeContext, RedactingFilter
from struaxis.core.errors import DagValidationError
from struaxis.core.graph import Graph
from struaxis.core.node import NodeSpec, RetryPolicy, node, source_fingerprint
from struaxis.core.pipeline import Pipeline
from struaxis.core.types import JSON, File, Text, Value

HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# node.py
# ---------------------------------------------------------------------------


def _sample(ctx, inputs, config):
    return {"ok": True, "config": config}


def _make_adder(offset):
    def inner(ctx, inputs, config):
        return inputs["value"] + offset

    return inner


def test_retry_policy_defaults_and_validation():
    policy = RetryPolicy()
    assert policy.max_retries == 0
    assert policy.backoff_base == 0.5
    assert policy.backoff_max == 30.0
    assert policy.jitter == 0.1

    custom = RetryPolicy(max_retries=3, backoff_base=0.0, backoff_max=0.0, jitter=0.0)
    assert custom.max_retries == 3
    assert custom.backoff_base == 0.0
    assert custom.backoff_max == 0.0
    assert custom.jitter == 0.0

    for kwargs in (
        {"max_retries": -1},
        {"max_retries": 1.5},
        {"max_retries": True},
        {"backoff_base": -0.1},
        {"backoff_max": -1.0},
        {"jitter": -0.01},
        {"backoff_base": float("nan")},
        {"backoff_max": float("inf")},
        {"jitter": float("nan")},
    ):
        with pytest.raises(ValueError):
            RetryPolicy(**kwargs)


def test_source_fingerprint_is_stable_hex_and_source_sensitive():
    fp1 = source_fingerprint(_sample)
    fp2 = source_fingerprint(_sample)
    assert HEX64.match(fp1)
    assert fp1 == fp2

    def other(ctx, inputs, config):
        return {"ok": False}

    fp_other = source_fingerprint(other)
    assert HEX64.match(fp_other)
    assert fp_other != fp1


def test_source_fingerprint_includes_closure_values():
    a = _make_adder(1)
    b = _make_adder(2)
    assert source_fingerprint(a) == source_fingerprint(a)
    assert source_fingerprint(a) != source_fingerprint(b)


def test_source_fingerprint_handles_unsafe_closure_values_without_crashing():
    sentinel = object()

    def closure(ctx, inputs, config):
        return sentinel

    fp = source_fingerprint(closure)
    assert HEX64.match(fp)
    assert fp == source_fingerprint(closure)


def test_source_fingerprint_fallback_for_dynamic_functions():
    ns1: dict = {}
    exec("def dyn(ctx, inputs, config):\n    return 41\n", ns1)
    ns2: dict = {}
    exec("def dyn(ctx, inputs, config):\n    return 42\n", ns2)
    f1 = ns1["dyn"]
    f2 = ns2["dyn"]
    fp1 = source_fingerprint(f1)
    assert HEX64.match(fp1)
    assert fp1 == source_fingerprint(f1)
    assert fp1 != source_fingerprint(f2)


def test_source_fingerprint_callable_without_source():
    assert HEX64.match(source_fingerprint(len))
    assert source_fingerprint(len) == source_fingerprint(len)


def test_node_decorator_bare_defaults():
    @node
    def echo(ctx, inputs, config):
        return inputs

    assert isinstance(echo, NodeSpec)
    assert echo.name == "echo"
    assert echo.version == "1"
    assert echo.inputs == {}
    assert echo.outputs == {}
    assert echo.config_keys == ()
    assert echo.executor == "local"
    assert echo.retry_policy == RetryPolicy()
    assert echo.cache is True
    assert echo.resources == ()
    assert HEX64.match(echo.source_fingerprint)
    assert echo.fn is echo.raw_fn
    assert echo.fn.__name__ == "echo"
    assert callable(echo)
    assert echo("ctx", {"a": 1}, {"x": 2}) == {"a": 1}


def test_node_decorator_with_full_options():
    @node(
        name="build_corpus",
        version="2",
        inputs={"records": File},
        outputs={"corpus": File, "manifest": JSON},
        config_keys=["data.paths", "family_cap"],
        executor="subprocess",
        retries=3,
        cache=False,
        resources=["cpu:data", "gpu"],
    )
    def _impl(ctx, inputs, config):
        return {"corpus": "x"}

    assert isinstance(_impl, NodeSpec)
    assert _impl.name == "build_corpus"
    assert _impl.version == "2"
    assert _impl.inputs == {"records": File}
    assert _impl.outputs == {"corpus": File, "manifest": JSON}
    assert _impl.config_keys == ("data.paths", "family_cap")
    assert _impl.executor == "subprocess"
    assert _impl.retry_policy == RetryPolicy(max_retries=3)
    assert _impl.cache is False
    assert _impl.resources == ("cpu:data", "gpu")
    assert _impl.fn.__name__ == "_impl"


def test_node_decorator_accepts_retry_policy_and_rejects_conflicts():
    policy = RetryPolicy(max_retries=2, backoff_base=1.0, backoff_max=5.0, jitter=0.0)

    @node(retry_policy=policy)
    def work(ctx, inputs, config):
        return {}

    assert work.retry_policy is policy

    with pytest.raises(ValueError):

        @node(retries=1, retry_policy=policy)
        def conflict(ctx, inputs, config):
            return {}

    with pytest.raises(ValueError):

        @node(retries=-1)
        def bad_retries(ctx, inputs, config):
            return {}


@pytest.mark.parametrize("bad_marker", ["File", None, object(), int, Text.kind])
def test_node_rejects_non_marker_inputs_outputs(bad_marker):
    with pytest.raises(TypeError):

        @node(inputs={"x": bad_marker})
        def bad_input(ctx, inputs, config):
            return {}

    with pytest.raises(TypeError):

        @node(outputs={"x": bad_marker})
        def bad_output(ctx, inputs, config):
            return {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "   "},
        {"name": 42},
        {"executor": ""},
        {"executor": "   "},
        {"executor": 42},
    ],
)
def test_node_rejects_empty_or_invalid_metadata(kwargs):
    with pytest.raises(ValueError):

        @node(**kwargs)
        def target(ctx, inputs, config):
            return {}


def test_node_executor_is_extensible():
    @node(executor="ssh")
    def remote(ctx, inputs, config):
        return {}

    assert remote.executor == "ssh"


def test_node_rejects_non_callable_function():
    with pytest.raises(TypeError):
        NodeSpec(name="bad", fn="not callable")  # type: ignore[arg-type]


def test_node_spec_direct_construction_and_call():
    def raw(ctx, inputs, config):
        return inputs["x"] + config["y"]

    spec = NodeSpec(
        name="direct",
        fn=raw,
        inputs={"x": Value},
        outputs={"out": Value},
        config_keys=("y",),
    )
    assert spec.source_fingerprint == source_fingerprint(raw)
    assert spec.raw_fn is raw
    assert spec.fn is raw
    assert spec("ctx", {"x": 1}, {"y": 2}) == 3

    explicit_fp = "a" * 64
    custom = NodeSpec(name="custom", fn=raw, source_fingerprint=explicit_fp)
    assert custom.source_fingerprint == explicit_fp


def test_node_spec_rejects_bad_inputs_outputs_and_names():
    def raw(ctx, inputs, config):
        return None

    with pytest.raises(TypeError):
        NodeSpec(name="bad", fn=raw, inputs={"x": "File"})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        NodeSpec(name="bad", fn=raw, outputs={"x": 123})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        NodeSpec(name="", fn=raw)
    with pytest.raises(ValueError):
        NodeSpec(name="bad", fn=raw, executor="")
    with pytest.raises(ValueError):
        NodeSpec(name="bad", fn=raw, config_keys="not-a-sequence")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        NodeSpec(name="bad", fn=raw, resources="gpu")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# graph.py
# ---------------------------------------------------------------------------


def test_graph_empty_is_valid():
    graph = Graph([], [])
    assert graph.validate() is None
    assert graph.topological_order() == []
    assert "digraph" in graph.to_dot()
    assert "flowchart" in graph.to_mermaid()


def test_graph_topological_order_respects_dependencies_and_insertion_ties():
    nodes = ["root", "slow", "fast", "join"]
    edges = [("root", "slow"), ("root", "fast"), ("slow", "join"), ("fast", "join")]
    graph = Graph(nodes, edges)
    assert graph.validate() is None
    assert graph.topological_order() == ["root", "slow", "fast", "join"]
    assert graph.topological_order() == graph.topological_order()

    reordered = Graph(["root", "fast", "slow", "join"], edges)
    assert reordered.topological_order() == ["root", "fast", "slow", "join"]

    # Insertion order, not name order, breaks ties between ready nodes.
    tied = Graph(["z", "a", "m"], [("z", "m")])
    assert tied.topological_order() == ["z", "a", "m"]


def test_graph_upstream_downstream_are_direct_and_deterministic():
    graph = Graph(["a", "b", "c", "d"], [("a", "c"), ("b", "c"), ("c", "d"), ("b", "c")])
    assert graph.downstream("a") == ["c"]
    assert graph.downstream("b") == ["c"]
    assert graph.downstream("c") == ["d"]
    assert graph.downstream("d") == []
    assert graph.upstream("c") == ["a", "b"]
    assert graph.upstream("d") == ["c"]
    assert graph.upstream("a") == []
    with pytest.raises(KeyError):
        graph.downstream("missing")
    with pytest.raises(KeyError):
        graph.upstream("missing")


def test_graph_rejects_duplicate_nodes():
    graph = Graph(["a", "a"], [])
    with pytest.raises(DagValidationError):
        graph.validate()


def test_graph_rejects_unknown_edge_endpoints():
    with pytest.raises(DagValidationError):
        Graph(["a"], [("a", "ghost")]).validate()
    with pytest.raises(DagValidationError):
        Graph(["a"], [("ghost", "a")]).validate()


def test_graph_rejects_self_loop():
    with pytest.raises(DagValidationError):
        Graph(["a"], [("a", "a")]).validate()


def test_graph_rejects_cycles():
    with pytest.raises(DagValidationError):
        Graph(["a", "b"], [("a", "b"), ("b", "a")]).validate()
    with pytest.raises(DagValidationError):
        Graph(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]).validate()
    # Disconnected cycle after a valid prefix.
    with pytest.raises(DagValidationError):
        Graph(["a", "b", "c", "d"], [("a", "b"), ("c", "d"), ("d", "c")]).validate()


def test_graph_topological_order_validates():
    graph = Graph(["a", "b"], [("a", "b"), ("b", "a")])
    with pytest.raises(DagValidationError):
        graph.topological_order()


def test_graph_dot_and_mermaid_rendering():
    graph = Graph(["fetch", "clean"], [("fetch", "clean")])
    dot = graph.to_dot()
    assert dot.startswith("digraph")
    assert '"fetch" -> "clean"' in dot
    assert '"fetch"' in dot
    assert '"clean"' in dot
    mermaid = graph.to_mermaid()
    assert mermaid.startswith("flowchart")
    assert "fetch --> clean" in mermaid


def test_graph_rendering_escapes_labels_and_sanitizes_mermaid_ids():
    graph = Graph(['a "quoted"', "b-c"], [('a "quoted"', "b-c")])
    dot = graph.to_dot()
    assert '\\"' in dot
    mermaid = graph.to_mermaid()
    assert "-->" in mermaid
    assert "b-c" in mermaid
    assert 'a "quoted"' not in mermaid  # quotes must be escaped in labels


# ---------------------------------------------------------------------------
# pipeline.py
# ---------------------------------------------------------------------------


def _make_nodes() -> tuple[NodeSpec, NodeSpec, NodeSpec, NodeSpec]:
    fetch = NodeSpec(
        name="fetch",
        fn=lambda ctx, inputs, config: {},
        inputs={"seed": File},
        outputs={"records": JSON},
    )
    clean = NodeSpec(
        name="clean",
        fn=lambda ctx, inputs, config: {},
        inputs={"records": JSON},
        outputs={"clean": JSON, "stats": JSON},
    )
    train = NodeSpec(
        name="train",
        fn=lambda ctx, inputs, config: {},
        inputs={"clean": JSON, "manifest": JSON},
        outputs={"model": File},
    )
    manifest = NodeSpec(
        name="manifest",
        fn=lambda ctx, inputs, config: {},
        outputs={"manifest": JSON},
    )
    return fetch, clean, train, manifest


def _valid_pipeline(**overrides) -> Pipeline:
    fetch, clean, train, manifest = _make_nodes()
    kwargs = {
        "name": "demo",
        "version": "3",
        "nodes": [fetch, clean, manifest, train],
        "inputs": {"seed": File},
        "bindings": {
            "fetch.seed": "seed",
            "clean.records": "fetch.records",
            "train.clean": "clean.clean",
            "train.manifest": "manifest.manifest",
        },
        "config": {"data": {"paths": ["a"]}},
        "max_parallel": 2,
        "fail_fast": False,
    }
    kwargs.update(overrides)
    return Pipeline(**kwargs)


def test_pipeline_validates_bindings_and_builds_graph():
    pipeline = _valid_pipeline()
    assert pipeline.validate() is None
    assert pipeline.topological_order() == ["fetch", "clean", "manifest", "train"]

    graph = pipeline.graph
    assert isinstance(graph, Graph)
    assert graph.topological_order() == ["fetch", "clean", "manifest", "train"]
    assert graph.downstream("fetch") == ["clean"]
    assert graph.downstream("clean") == ["train"]
    assert graph.downstream("manifest") == ["train"]
    assert graph.upstream("train") == ["clean", "manifest"]
    assert graph.upstream("fetch") == []

    assert pipeline.binding_for("clean", "records") == "fetch.records"
    assert pipeline.binding_for("train", "clean") == "clean.clean"
    assert pipeline.binding_for("clean", "missing") is None
    assert pipeline.binding_for("ghost", "x") is None
    assert pipeline.name == "demo"
    assert pipeline.version == "3"
    assert pipeline.max_parallel == 2
    assert pipeline.fail_fast is False


def test_pipeline_topological_order_uses_declaration_order_for_ties():
    fetch, clean, train, manifest = _make_nodes()
    pipeline = Pipeline(
        name="shuffled",
        nodes=[train, manifest, clean, fetch],
        inputs={"seed": File},
        bindings={
            "fetch.seed": "seed",
            "clean.records": "fetch.records",
            "train.clean": "clean.clean",
            "train.manifest": "manifest.manifest",
        },
    )
    # Initially ready: manifest (declared 2nd) and fetch (declared 4th).
    assert pipeline.topological_order() == ["manifest", "fetch", "clean", "train"]


def test_pipeline_with_no_nodes_is_valid():
    pipeline = Pipeline(name="empty", inputs={"seed": File})
    assert pipeline.validate() is None
    assert pipeline.topological_order() == []
    assert pipeline.graph.topological_order() == []


def test_pipeline_node_without_inputs_needs_no_bindings():
    solo = NodeSpec(
        name="solo",
        fn=lambda ctx, inputs, config: {},
        outputs={"out": JSON},
    )
    pipeline = Pipeline(name="solo-pipeline", nodes=[solo])
    assert pipeline.validate() is None
    assert pipeline.topological_order() == ["solo"]


def test_pipeline_does_not_require_config_keys_to_exist_in_config():
    def work(ctx, inputs, config):
        return {}

    spec = NodeSpec(
        name="work",
        fn=work,
        config_keys=("missing.key", "nested.absent"),
        outputs={"out": JSON},
    )
    pipeline = Pipeline(name="p", nodes=[spec], config={})
    assert pipeline.validate() is None
    assert pipeline.topological_order() == ["work"]


@pytest.mark.parametrize("bad_name", ["", "   ", None, 42])
def test_pipeline_rejects_bad_name(bad_name):
    with pytest.raises(DagValidationError):
        Pipeline(name=bad_name).validate()  # type: ignore[arg-type]


def test_pipeline_rejects_duplicate_node_names():
    fetch, _, _, _ = _make_nodes()
    duplicate = NodeSpec(
        name="fetch",
        fn=lambda ctx, inputs, config: {},
        inputs={"seed": File},
        outputs={"records": JSON},
    )
    pipeline = Pipeline(
        name="dupes",
        nodes=[fetch, duplicate],
        inputs={"seed": File},
        bindings={"fetch.seed": "seed"},
    )
    with pytest.raises(DagValidationError):
        pipeline.validate()


@pytest.mark.parametrize("bad_marker", ["File", None, object(), int])
def test_pipeline_rejects_bad_input_markers(bad_marker):
    pipeline = Pipeline(name="bad-inputs", inputs={"seed": bad_marker})  # type: ignore[dict-item]
    with pytest.raises(DagValidationError):
        pipeline.validate()


@pytest.mark.parametrize("max_parallel", [0, -1, -10, True, "2", None])
def test_pipeline_rejects_bad_max_parallel(max_parallel):
    pipeline = Pipeline(name="parallel", max_parallel=max_parallel)  # type: ignore[arg-type]
    with pytest.raises(DagValidationError):
        pipeline.validate()


def test_pipeline_rejects_non_node_spec_items():
    pipeline = Pipeline(name="bad-nodes", nodes=["fetch"])  # type: ignore[list-item]
    with pytest.raises(DagValidationError):
        pipeline.validate()


@pytest.mark.parametrize(
    "bad_key",
    ["seed", "fetch.", ".seed", "fetch.seed.extra", "fetch.nope", "ghost.seed", ""],
)
def test_pipeline_rejects_bad_binding_targets(bad_key):
    fetch, _, _, _ = _make_nodes()
    bindings = {"fetch.seed": "seed"}
    bindings[bad_key] = "seed"
    pipeline = Pipeline(name="bad-target", nodes=[fetch], inputs={"seed": File}, bindings=bindings)
    with pytest.raises(DagValidationError):
        pipeline.validate()


def test_pipeline_rejects_unbound_declared_node_input():
    fetch, clean, _, _ = _make_nodes()
    pipeline = Pipeline(
        name="unbound",
        nodes=[fetch, clean],
        inputs={"seed": File},
        bindings={"clean.records": "fetch.records"},
    )
    with pytest.raises(DagValidationError):
        pipeline.validate()


@pytest.mark.parametrize("source", ["nope", "", None, 42, "ghost.records", "fetch.nope"])
def test_pipeline_rejects_unknown_binding_sources(source):
    fetch, clean, _, _ = _make_nodes()
    pipeline = Pipeline(
        name="bad-source",
        nodes=[fetch, clean],
        inputs={"seed": File},
        bindings={
            "fetch.seed": "seed",
            "clean.records": source,  # type: ignore[dict-item]
        },
    )
    with pytest.raises(DagValidationError):
        pipeline.validate()


def test_pipeline_rejects_self_cycle_binding():
    loop = NodeSpec(
        name="loop",
        fn=lambda ctx, inputs, config: {},
        inputs={"x": JSON},
        outputs={"x": JSON},
    )
    pipeline = Pipeline(name="self", nodes=[loop], bindings={"loop.x": "loop.x"})
    with pytest.raises(DagValidationError):
        pipeline.validate()


def test_pipeline_rejects_cyclic_bindings():
    a = NodeSpec(
        name="a",
        fn=lambda ctx, inputs, config: {},
        inputs={"x": JSON},
        outputs={"out": JSON},
    )
    b = NodeSpec(
        name="b",
        fn=lambda ctx, inputs, config: {},
        inputs={"x": JSON},
        outputs={"out": JSON},
    )
    pipeline = Pipeline(
        name="cycle",
        nodes=[a, b],
        bindings={"a.x": "b.out", "b.x": "a.out"},
    )
    with pytest.raises(DagValidationError):
        pipeline.validate()
    with pytest.raises(DagValidationError):
        pipeline.topological_order()
    with pytest.raises(DagValidationError):
        _ = pipeline.graph


def test_pipeline_to_dict_is_json_serializable_declaration_summary():
    fetch, clean, _, _ = _make_nodes()
    pipeline = Pipeline(
        name="demo",
        version="2",
        nodes=[fetch, clean],
        inputs={"seed": File},
        bindings={"fetch.seed": "seed", "clean.records": "fetch.records"},
        config={"family_cap": 10, "data": {"paths": ["x"]}},
        max_parallel=3,
        fail_fast=False,
    )
    data = pipeline.to_dict()
    restored = json.loads(json.dumps(data))

    assert restored["name"] == "demo"
    assert restored["version"] == "2"
    assert restored["max_parallel"] == 3
    assert restored["fail_fast"] is False
    assert restored["inputs"] == {"seed": "file"}
    assert restored["bindings"] == {"fetch.seed": "seed", "clean.records": "fetch.records"}
    assert restored["config"] == {"family_cap": 10, "data": {"paths": ["x"]}}

    nodes = {node_summary["name"]: node_summary for node_summary in restored["nodes"]}
    assert set(nodes) == {"fetch", "clean"}
    assert nodes["fetch"]["version"] == "1"
    assert nodes["fetch"]["inputs"] == {"seed": "file"}
    assert nodes["fetch"]["outputs"] == {"records": "json"}
    assert nodes["fetch"]["config_keys"] == []
    assert nodes["fetch"]["executor"] == "local"
    assert nodes["fetch"]["retries"] == 0
    assert nodes["fetch"]["cache"] is True
    assert nodes["fetch"]["resources"] == []
    assert HEX64.match(nodes["fetch"]["source_fingerprint"])

    # The summary is detached from live pipeline config.
    data["config"]["family_cap"] = 999
    assert pipeline.config["family_cap"] == 10


def test_pipeline_to_dict_handles_non_json_config_values():
    pipeline = Pipeline(
        name="config",
        config={"path": Path("data/corpus"), "tags": {"b", "a"}, "tuple": (1, 2), "scalar": Value},
    )
    restored = json.loads(json.dumps(pipeline.to_dict()))
    assert restored["config"]["path"] == str(Path("data/corpus"))
    assert restored["config"]["tags"] == ["a", "b"]
    assert restored["config"]["tuple"] == [1, 2]
    assert restored["config"]["scalar"] == "value"


# ---------------------------------------------------------------------------
# context.py
# ---------------------------------------------------------------------------


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _make_context(tmp_path: Path, **overrides) -> tuple[NodeContext, logging.Logger]:
    logger_name = f"struaxis.test.{tmp_path.name}"
    base = logging.getLogger(logger_name)
    base.handlers.clear()
    base.filters.clear()
    base.setLevel(logging.DEBUG)
    base.propagate = False
    kwargs = {
        "run_id": "run-1",
        "node_run_id": 7,
        "node_name": "work",
        "attempt": 1,
        "workdir": tmp_path / "work",
        "home": tmp_path / "home",
        "config": {"a": 1},
        "workspace": tmp_path / "ws",
        "artifacts": None,
        "logger": base,
        "secrets": (),
        "adapters": {"teacher": object()},
        "output_names": ("out", "manifest"),
        "output_paths": {},
        "reference_outputs": set(),
    }
    kwargs.update(overrides)
    return NodeContext(**kwargs), base


def test_node_context_minimal_construction_defaults(tmp_path):
    logger = logging.getLogger(f"struaxis.test.minimal.{tmp_path.name}")
    ctx = NodeContext(
        run_id="r",
        node_name="n",
        attempt=1,
        workdir=str(tmp_path / "w"),
        home=str(tmp_path / "h"),
        config={"x": 1},
        logger=logger,
    )
    assert ctx.run_id == "r"
    assert ctx.node_run_id is None
    assert ctx.node_name == "n"
    assert ctx.attempt == 1
    assert isinstance(ctx.workdir, Path)
    assert ctx.workdir == tmp_path / "w"
    assert isinstance(ctx.home, Path)
    assert ctx.home == tmp_path / "h"
    assert ctx.config == {"x": 1}
    assert ctx.workspace is None
    assert ctx.artifacts is None
    assert ctx.secrets == ()
    assert ctx.adapters == {}
    assert ctx.output_names == ()
    assert ctx.output_paths == {}
    assert ctx.reference_outputs == set()


def test_node_context_workspace_string_is_normalized(tmp_path):
    ctx, _ = _make_context(tmp_path, workspace=str(tmp_path / "ws"))
    assert isinstance(ctx.workspace, Path)
    assert ctx.workspace == tmp_path / "ws"


def test_node_context_copies_mutable_collections(tmp_path):
    adapters = {"a": object()}
    paths = {"out": tmp_path / "p" / "out"}
    refs = {"out"}
    ctx = NodeContext(
        run_id="r",
        node_name="n",
        workdir=tmp_path / "w",
        home=tmp_path / "h",
        adapters=adapters,
        output_paths=paths,
        reference_outputs=refs,
        output_names=("out",),
    )
    adapters["b"] = object()
    refs.add("extra")
    paths["other"] = tmp_path / "other"
    assert "b" not in ctx.adapters
    assert "extra" not in ctx.reference_outputs
    assert "other" not in ctx.output_paths
    assert ctx.output_path("out") == tmp_path / "p" / "out"


def test_output_path_defaults_creates_parents_and_validates_declared_names(tmp_path):
    ctx, _ = _make_context(tmp_path)
    path = ctx.output_path("out")
    assert path == tmp_path / "work" / "outputs" / "out"
    assert path.parent.is_dir()
    assert ctx.output_path("out") == path

    with pytest.raises(KeyError):
        ctx.output_path("undeclared")

    bound_target = tmp_path / "custom" / "nested" / "manifest.json"
    returned = ctx.bind_output_path("manifest", bound_target)
    assert returned == bound_target
    manifest = ctx.output_path("manifest")
    assert manifest == bound_target
    assert manifest.parent.is_dir()

    returned_str = ctx.bind_output_path("out", str(tmp_path / "elsewhere" / "out.bin"))
    assert returned_str == tmp_path / "elsewhere" / "out.bin"
    assert ctx.output_path("out") == tmp_path / "elsewhere" / "out.bin"
    assert (tmp_path / "elsewhere").is_dir()

    with pytest.raises(KeyError):
        ctx.bind_output_path("undeclared", tmp_path / "x")


def test_output_path_without_declared_names_allows_any_name(tmp_path):
    ctx, _ = _make_context(tmp_path, output_names=())
    path = ctx.output_path("anything")
    assert path == tmp_path / "work" / "outputs" / "anything"
    assert path.parent.is_dir()
    ctx.bind_output_path("other", tmp_path / "elsewhere" / "other.txt")
    assert ctx.output_path("other") == tmp_path / "elsewhere" / "other.txt"


def test_reference_output_marks_and_returns_path(tmp_path):
    ctx, _ = _make_context(tmp_path)
    assert ctx.is_reference_output("out") is False

    ctx.mark_reference("out")
    assert ctx.is_reference_output("out") is True
    assert ctx.is_reference_output("manifest") is False

    manifest = ctx.reference_output("manifest")
    assert manifest == tmp_path / "work" / "outputs" / "manifest"
    assert ctx.is_reference_output("manifest") is True
    assert manifest.parent.is_dir()

    with pytest.raises(KeyError):
        ctx.mark_reference("undeclared")
    with pytest.raises(KeyError):
        ctx.reference_output("undeclared")


def test_adapters_lookup_and_helpful_errors(tmp_path):
    teacher = object()
    ctx, _ = _make_context(tmp_path, adapters={"teacher": teacher, "disabled": None})
    assert ctx.get_adapter("teacher") is teacher
    assert ctx.require_adapter("teacher") is teacher

    with pytest.raises(KeyError) as excinfo:
        ctx.get_adapter("missing")
    message = str(excinfo.value)
    assert "missing" in message
    assert "teacher" in message
    assert "work" in message

    with pytest.raises(KeyError):
        ctx.get_adapter("disabled")
    with pytest.raises(KeyError):
        ctx.get_adapter("none")
    with pytest.raises(KeyError):
        ctx.require_adapter("missing")


def test_context_logger_redacts_secrets_and_patterns_without_mutating_base_logger(tmp_path):
    base = logging.getLogger(f"struaxis.test.redact.{tmp_path.name}")
    base.handlers.clear()
    base.filters.clear()
    base.setLevel(logging.DEBUG)
    base.propagate = False
    capture = _CaptureHandler()
    base.addHandler(capture)

    ctx, _ = _make_context(tmp_path, logger=base, secrets=("supersecret", "sk-live-123"))
    assert any(isinstance(f, RedactingFilter) for f in ctx.logger.filters)
    assert base.filters == []

    ctx.log(logging.INFO, "using key %s", "supersecret")
    ctx.logger.warning("Authorization: Bearer sk-live-123")
    ctx.logger.error("url https://user:pw@example.com/db?token=abc")
    ctx.logger.info("api_key=plainvalue and password: hunter2")

    assert len(capture.messages) == 4
    combined = "\n".join(capture.messages)
    for secret in ("supersecret", "sk-live-123", "pw", "plainvalue", "hunter2", "abc"):
        assert secret not in combined, secret
    assert "[REDACTED]" in combined

    # Logging directly on the base logger is unaffected by the context filter.
    base.warning("raw supersecret")
    assert capture.messages[-1] == "raw supersecret"


def test_context_logger_accepts_single_secret_string(tmp_path):
    base = logging.getLogger(f"struaxis.test.single.{tmp_path.name}")
    capture = _CaptureHandler()
    base.addHandler(capture)
    base.setLevel(logging.DEBUG)
    base.propagate = False
    ctx, _ = _make_context(tmp_path, logger=base, secrets="only-secret")
    ctx.log(logging.INFO, "value is %s", "only-secret")
    assert "only-secret" not in capture.messages[-1]
    assert ctx.secrets == ("only-secret",)


def test_redacting_filter_handles_args_and_exception_text():
    redactor = RedactingFilter(secrets=["topsecret"])
    record = logging.LogRecord(
        "x",
        logging.INFO,
        __file__,
        1,
        "token=%s secret=%s",
        ("abc", "topsecret"),
        None,
    )
    assert redactor.filter(record) is True
    rendered = record.getMessage()
    assert "abc" not in rendered
    assert "topsecret" not in rendered
    assert "[REDACTED]" in rendered

    try:
        raise RuntimeError("boom topsecret Bearer sk-123")
    except RuntimeError:
        exc_record = logging.LogRecord(
            "x", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    assert redactor.filter(exc_record) is True
    combined = f"{exc_record.getMessage()}\n{exc_record.exc_text or ''}"
    assert "topsecret" not in combined
    assert "sk-123" not in combined
