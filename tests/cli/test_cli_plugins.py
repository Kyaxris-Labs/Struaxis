"""CLI plugin discovery: listing, malformed/duplicate entries, pipeline and executor plugins."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys

import pytest

from struaxis import JSON, Engine, node
from struaxis.core.pipeline import Pipeline as PipelineClass
from struaxis.plugins import (
    PluginError,
    discover_entry_points,
    discover_executors,
    list_plugins,
    load_pipeline_factory,
)


def _call(argv, capsys):
    from struaxis.cli.main import main

    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


class FakeDist:
    def __init__(self, name: str) -> None:
        self.metadata = {"Name": name}
        self.name = name


class FakeEntryPoint:
    def __init__(
        self,
        name: str,
        value: str,
        group: str,
        *,
        package: str | None = None,
        loader=None,
    ) -> None:
        self.name = name
        self.value = value
        self.group = group
        if package is not None:
            self.dist = FakeDist(package)
        self._loader = loader
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        if self._loader is None:
            raise RuntimeError("no loader configured")
        if isinstance(self._loader, BaseException):
            raise self._loader
        return self._loader()


def _patch_entry_points(monkeypatch: pytest.MonkeyPatch, mapping: dict) -> None:
    def fake_entry_points(*, group=None):
        if group is None:
            return mapping
        return list(mapping.get(group, []))

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)


def test_plugins_listing_preserves_duplicates_and_errors(monkeypatch, capsys):
    pipeline_eps = [
        FakeEntryPoint("dup", "some_mod:one", "struaxis.pipelines", package="pkg-a", loader=lambda: 1),
        FakeEntryPoint("dup", "some_mod:two", "struaxis.pipelines", package="pkg-b", loader=lambda: 2),
        FakeEntryPoint("broken", "not valid!", "struaxis.pipelines", package="pkg-c", loader=lambda: 3),
    ]
    executor_eps = [
        FakeEntryPoint(
            "custom",
            "some_mod:exec",
            "struaxis.executors",
            package="pkg-exec",
            loader=lambda: None,
        )
    ]
    adapter_eps = [object()]
    mapping = {
        "struaxis.pipelines": pipeline_eps,
        "struaxis.executors": executor_eps,
        "struaxis.adapters": adapter_eps,
    }
    _patch_entry_points(monkeypatch, mapping)

    listed = list_plugins()
    assert set(listed) == {"struaxis.pipelines", "struaxis.executors", "struaxis.adapters"}

    duplicates = [entry for entry in listed["struaxis.pipelines"] if entry["name"] == "dup"]
    assert [entry["value"] for entry in duplicates] == ["some_mod:one", "some_mod:two"]
    assert [entry["package"] for entry in duplicates] == ["pkg-a", "pkg-b"]
    assert all(entry["error"] is None for entry in duplicates)

    broken = next(entry for entry in listed["struaxis.pipelines"] if entry["name"] == "broken")
    assert "malformed" in broken["error"]
    assert listed["struaxis.executors"][0]["package"] == "pkg-exec"
    assert listed["struaxis.adapters"][0]["name"] is None
    assert listed["struaxis.adapters"][0]["error"]
    assert all(entry.load_calls == 0 for entry in pipeline_eps + executor_eps)

    code, out, err = _call(["plugins", "--json"], capsys)
    assert code == 0, err
    assert err == ""
    payload = json.loads(out)
    assert payload["groups"]["struaxis.pipelines"] == listed["struaxis.pipelines"]
    assert payload["struaxis.pipelines"] == listed["struaxis.pipelines"]
    assert payload["struaxis.executors"] == listed["struaxis.executors"]
    assert payload["count"] == sum(len(rows) for rows in listed.values())


def test_discover_entry_points_supports_legacy_no_kwarg_mapping_api(monkeypatch):
    ep = FakeEntryPoint("legacy", "legacy_mod:build", "struaxis.pipelines", package="legacy-pkg")
    mapping = {
        "struaxis.pipelines": [ep],
        "struaxis.executors": [],
        "struaxis.adapters": [],
    }
    calls = {"count": 0}

    def fake_entry_points():
        calls["count"] += 1
        return mapping

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    records = discover_entry_points("struaxis.pipelines")
    assert [record["name"] for record in records] == ["legacy"]
    assert records[0]["value"] == "legacy_mod:build"
    assert records[0]["package"] == "legacy-pkg"
    assert calls["count"] >= 1


def test_discover_entry_points_supports_select_api(monkeypatch):
    ep = FakeEntryPoint("selected", "selected_mod:build", "struaxis.adapters", package="sel")

    class FakeEntryPoints:
        def select(self, *, group):
            return [ep] if group == "struaxis.adapters" else []

    def fake_entry_points():
        return FakeEntryPoints()

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    records = discover_entry_points("struaxis.adapters")
    assert [record["name"] for record in records] == ["selected"]


def test_discover_entry_points_reports_discovery_failure_safely(monkeypatch, capsys):
    def broken_entry_points(*, group=None):
        raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(importlib.metadata, "entry_points", broken_entry_points)
    records = discover_entry_points("struaxis.pipelines")
    assert len(records) == 1
    assert records[0]["name"] is None
    assert "metadata unavailable" in records[0]["error"]

    code, out, err = _call(["plugins"], capsys)
    assert code == 0, err
    payload = json.loads(out)
    assert "metadata unavailable" in payload["struaxis.pipelines"][0]["error"]


def test_cli_pipeline_plugin_resolution(monkeypatch, tmp_path, capsys):
    module_path = tmp_path / "plugin_factory_demo.py"
    module_path.write_text(
        "from struaxis import JSON, Pipeline, Value, node\n"
        "\n"
        "@node(name='ok', inputs={'n': Value}, outputs={'out': JSON})\n"
        "def ok(ctx, inputs, config):\n"
        "    return {'out': {'value': inputs['n'] + config.get('bump', 1)}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='plugin-demo', nodes=[ok], inputs={'n': Value},\n"
        "                    bindings={'ok.n': 'n'}, config=dict(config))\n",
        encoding="utf-8",
    )
    sys.modules.pop("plugin_factory_demo", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    imported = importlib.import_module("plugin_factory_demo")
    try:
        entry = FakeEntryPoint(
            "cli_plugin_pipe",
            "plugin_factory_demo:build",
            "struaxis.pipelines",
            package="plugin-demo-pkg",
            loader=lambda: imported.build,
        )
        _patch_entry_points(
            monkeypatch,
            {
                "struaxis.pipelines": [entry],
                "struaxis.executors": [],
                "struaxis.adapters": [],
            },
        )
        home = tmp_path / ".home"
        code, out, err = _call(
            [
                "run",
                "--pipeline",
                "cli_plugin_pipe",
                "--input",
                "n=4",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        result = json.loads(out)
        assert result["status"] == "succeeded"
        assert result["node_states"] == {"ok": "succeeded"}

        code, out, err = _call(
            ["plan", "--pipeline", "missing_plugin_xyz", "--workspace", tmp_path], capsys
        )
        assert code == 2
        assert out == ""
        assert "plugin" in err.lower()
        assert "Traceback" not in err

        duplicate = FakeEntryPoint(
            "cli_plugin_pipe",
            "plugin_factory_demo:build",
            "struaxis.pipelines",
            loader=lambda: imported.build,
        )
        _patch_entry_points(
            monkeypatch,
            {
                "struaxis.pipelines": [entry, duplicate],
                "struaxis.executors": [],
                "struaxis.adapters": [],
            },
        )
        with pytest.raises(PluginError, match="duplicate"):
            load_pipeline_factory("cli_plugin_pipe")
    finally:
        sys.modules.pop("plugin_factory_demo", None)


def test_cli_merges_discovered_executors_and_skips_malformed(monkeypatch, tmp_path, capsys):
    module_path = tmp_path / "plugin_exec_pipeline.py"
    module_path.write_text(
        "from struaxis import JSON, Pipeline, node\n"
        "\n"
        "@node(name='remote', outputs={'out': JSON}, executor='plug_exec')\n"
        "def remote(ctx, inputs, config):\n"
        "    return {'out': {'value': 'builtin-path-should-not-run'}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='plugin-exec', nodes=[remote])\n",
        encoding="utf-8",
    )
    config = tmp_path / "exec.toml"
    config.write_text(
        '[pipeline]\nfactory = "plugin_exec_pipeline:build"\n',
        encoding="utf-8",
    )
    sys.modules.pop("plugin_exec_pipeline", None)
    calls = {"handler": 0}

    def handler(spec, ctx, inputs, config):
        calls["handler"] += 1
        return {"out": {"value": "from-plugin"}}

    entries = [
        FakeEntryPoint(
            "plug_exec",
            "plugin_exec_mod:handler",
            "struaxis.executors",
            package="exec-pkg",
            loader=lambda: handler,
        ),
        FakeEntryPoint(
            "broken_exec",
            "plugin_exec_mod:handler",
            "struaxis.executors",
            loader=RuntimeError("boom"),
        ),
        FakeEntryPoint("bad", "not valid!", "struaxis.executors", loader=lambda: handler),
    ]
    _patch_entry_points(
        monkeypatch,
        {
            "struaxis.pipelines": [],
            "struaxis.executors": entries,
            "struaxis.adapters": [],
        },
    )
    discovered = discover_executors()
    assert discovered == {"plug_exec": handler}
    assert set(discover_executors()) == {"plug_exec"}

    home = tmp_path / ".home"
    code, out, err = _call(
        ["run", "--config", config, "--home", home, "--workspace", tmp_path], capsys
    )
    assert code == 0, err
    result = json.loads(out)
    assert result["status"] == "succeeded"
    assert result["node_states"] == {"remote": "succeeded"}
    assert calls["handler"] == 1
    assert "remote" in result["outputs"]


def test_discover_executors_rejects_duplicate_names(monkeypatch):
    def handler_one(spec, ctx, inputs, config):
        return {"out": 1}

    def handler_two(spec, ctx, inputs, config):
        return {"out": 2}

    entries = [
        FakeEntryPoint("same", "mod:one", "struaxis.executors", loader=lambda: handler_one),
        FakeEntryPoint("same", "mod:two", "struaxis.executors", loader=lambda: handler_two),
    ]
    _patch_entry_points(
        monkeypatch,
        {
            "struaxis.pipelines": [],
            "struaxis.executors": entries,
            "struaxis.adapters": [],
        },
    )
    with pytest.raises(PluginError, match="duplicate executor"):
        discover_executors()


def test_programmatic_engine_does_not_auto_load_plugin_executors(monkeypatch, tmp_path):
    def handler(spec, ctx, inputs, config):
        return {"out": {"from": "plugin"}}

    entry = FakeEntryPoint(
        "plug_exec", "plugin_exec_mod:handler", "struaxis.executors", loader=lambda: handler
    )
    _patch_entry_points(
        monkeypatch,
        {
            "struaxis.pipelines": [],
            "struaxis.executors": [entry],
            "struaxis.adapters": [],
        },
    )

    @node(name="remote", outputs={"out": JSON}, executor="plug_exec")
    def remote(ctx, inputs, config):
        return {"out": {"value": "local"}}

    pipeline = PipelineClass(name="programmatic", nodes=[remote])
    engine = Engine(home=tmp_path / ".home", workspace=tmp_path)
    try:
        assert engine._executors == {}
        result = engine.run(pipeline)
        assert result.status == "failed"
        assert "unknown executor" in result.errors["remote"]
    finally:
        engine.close()
