"""CLI behavior: plan, run, status, resume, graph, doctor, clean."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = tmp_path / "demo_pipe.py"
    module.write_text(
        "from struaxis import JSON, Value, node\n"
        "from struaxis.core.pipeline import Pipeline\n"
        "\n"
        "@node(name='double', inputs={'n': Value}, outputs={'out': JSON})\n"
        "def double(ctx, inputs, config):\n"
        "    return {'out': {'value': inputs['n'] * config.get('factor', 2)}}\n"
        "\n"
        "def build_pipeline(config):\n"
        "    return Pipeline(name='demo', version='1', nodes=[double],\n"
        "                    inputs={'n': Value}, bindings={'double.n': 'n'}, config=config)\n",
        encoding="utf-8",
    )
    config = tmp_path / "pipeline.toml"
    config.write_text(
        '[pipeline]\nfactory = "demo_pipe:build_pipeline"\n'
        "[pipeline.config]\nfactor = 2\n\n"
        "[inputs]\nn = 5\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("demo_pipe", None)
    return config


def _call(argv, capsys):
    from struaxis.cli.main import main

    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_run_status_cache_and_graph(tmp_path, monkeypatch, capsys):
    config = _setup(tmp_path, monkeypatch)
    home = tmp_path / ".home"
    workspace = tmp_path

    code, out, err = _call(
        ["run", "--config", config, "--home", home, "--workspace", workspace], capsys
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["status"] == "succeeded"
    run_id = payload["run_id"]
    assert payload["node_states"] == {"double": "succeeded"}
    assert payload["cached_nodes"] == []

    code2, out2, err2 = _call(
        ["run", "--config", config, "--home", home, "--workspace", workspace], capsys
    )
    assert code2 == 0, err2
    payload2 = json.loads(out2)
    assert payload2["run_id"] != run_id
    assert payload2["cached_nodes"] == ["double"]

    code3, out3, err3 = _call(["status", run_id, "--home", home], capsys)
    assert code3 == 0, err3
    status = json.loads(out3)
    assert status["run"]["run_id"] == run_id
    assert status["nodes"][0]["node_name"] == "double"

    code4, out4, err4 = _call(["graph", "--config", config, "--workspace", workspace], capsys)
    assert code4 == 0, err4
    assert "double" in out4 and ("flowchart" in out4 or "graph TD" in out4 or "digraph" in out4)

    code5, out5, err5 = _call(
        ["resume", run_id, "--config", config, "--home", home, "--workspace", workspace], capsys
    )
    assert code5 == 0, err5
    resumed = json.loads(out5)
    assert resumed["status"] == "succeeded"
    assert resumed["run_id"] == run_id


def test_cli_plan_honors_input_override(tmp_path, monkeypatch, capsys):
    config = _setup(tmp_path, monkeypatch)
    code, out, err = _call(
        ["plan", "--config", config, "--workspace", tmp_path, "--input", "n=9"], capsys
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["name"] == "demo"
    assert payload["order"] == ["double"]
    assert payload["bindings"] == {"double.n": "n"}
    assert payload["inputs"] == {"n": 9}


def test_cli_doctor_and_clean(tmp_path, monkeypatch, capsys):
    config = _setup(tmp_path, monkeypatch)
    home = tmp_path / ".home"
    workspace = tmp_path
    code, out, err = _call(
        ["run", "--config", config, "--home", home, "--workspace", workspace], capsys
    )
    assert code == 0, err
    junk = home / "work" / "junk.txt"
    junk.write_text("old", encoding="utf-8")

    code, out, err = _call(["doctor", "--home", home], capsys)
    assert code == 0, err
    report = json.loads(out)
    assert report["ledger_integrity"] is True
    assert report["schema_version"] >= 1
    assert report["home"] == str(home)

    code, out, err = _call(["clean", "--home", home, "--work", "--yes"], capsys)
    assert code == 0, err
    assert not (home / "work").exists()

    code, out, err = _call(["clean", "--home", home, "--work"], capsys)
    assert code != 0
    assert "confirm" in err.lower() or "yes" in err.lower()


def test_cli_errors_are_safe_and_nonzero(tmp_path, monkeypatch, capsys):
    _setup(tmp_path, monkeypatch)
    bad = tmp_path / "bad.toml"
    bad.write_text('[pipeline]\nfactory = "missing_mod:build"\n', encoding="utf-8")
    code, out, err = _call(
        ["run", "--config", bad, "--home", tmp_path / ".h", "--workspace", tmp_path], capsys
    )
    assert code == 2
    assert out == ""
    assert "missing_mod" in err or "factory" in err.lower()
    assert "Traceback" not in err

    code, out, err = _call(["status", "no-such-run", "--home", tmp_path / ".h"], capsys)
    assert code == 2
    assert "Traceback" not in err


def test_cli_instances_requires_key_safely(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    code, out, err = _call(["instances", "credit"], capsys)
    assert code == 2
    assert "VAST_API_KEY" in err
    assert out == ""
