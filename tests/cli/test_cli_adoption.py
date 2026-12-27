"""CLI first-run adoption: init, validate, completion and ``python -m struaxis``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import struaxis


def _call(argv, capsys):
    from struaxis.cli.main import main

    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def _write_demo_pipeline(tmp_path: Path) -> Path:
    module = tmp_path / "adopt_demo_pipe.py"
    module.write_text(
        "from struaxis import JSON, Pipeline, Value, node\n"
        "\n"
        "@node(name='double', inputs={'n': Value}, outputs={'out': JSON})\n"
        "def double(ctx, inputs, config):\n"
        "    return {'out': {'value': inputs['n'] * config.get('factor', 2)}}\n"
        "\n"
        "def build_pipeline(config):\n"
        "    return Pipeline(name='adopt-demo', nodes=[double], inputs={'n': Value},\n"
        "                    bindings={'double.n': 'n'}, config=config)\n",
        encoding="utf-8",
    )
    config = tmp_path / "adopt.toml"
    config.write_text(
        '[pipeline]\nfactory = "adopt_demo_pipe:build_pipeline"\n'
        "[pipeline.config]\nfactor = 2\n\n"
        "[inputs]\nn = 5\n",
        encoding="utf-8",
    )
    return config


def test_cli_init_creates_runnable_project(tmp_path, capsys):
    project = tmp_path / "hello-project"
    sys.modules.pop("pipeline", None)
    try:
        code, out, err = _call(["init", str(project), "--name", "first_run"], capsys)
        assert code == 0, err
        assert err == ""
        payload = json.loads(out)
        assert payload["name"] == "first_run"
        assert Path(payload["pipeline"]) == (project / "pipeline.py").resolve()
        assert Path(payload["config"]) == (project / "struaxis.toml").resolve()
        assert set(payload["files"]) == {payload["pipeline"], payload["config"]}
        assert (project / "pipeline.py").is_file()
        assert (project / "struaxis.toml").is_file()

        config = project / "struaxis.toml"
        home = project / ".home"
        code, out, err = _call(
            ["validate", "--config", config, "--workspace", project, "--home", home], capsys
        )
        assert code == 0, err
        plan = json.loads(out)
        assert plan["name"] == "first_run"
        assert plan["order"] == ["hello"]

        code, out, err = _call(
            ["run", "--config", config, "--workspace", project, "--home", home], capsys
        )
        assert code == 0, err
        result = json.loads(out)
        assert result["status"] == "succeeded"
        assert result["node_states"] == {"hello": "succeeded"}
    finally:
        sys.modules.pop("pipeline", None)


def test_cli_init_defaults_to_current_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code, out, err = _call(["init"], capsys)
    assert code == 0, err
    payload = json.loads(out)
    assert payload["name"] == "hello"
    assert (tmp_path / "pipeline.py").is_file()
    assert (tmp_path / "struaxis.toml").is_file()


def test_cli_init_refuses_overwrite_without_force(tmp_path, capsys):
    project = tmp_path / "proj"
    project.mkdir()
    custom = project / "pipeline.py"
    custom.write_text("# custom\n", encoding="utf-8")
    code, out, err = _call(["init", str(project)], capsys)
    assert code == 2
    assert out == ""
    assert "force" in err.lower()
    assert custom.read_text(encoding="utf-8") == "# custom\n"
    assert not (project / "struaxis.toml").exists()

    code, out, err = _call(
        ["init", str(project), "--force", "--name", "custom"], capsys
    )
    assert code == 0, err
    payload = json.loads(out)
    assert "pipeline.py" in payload["overwritten"]
    assert "Pipeline(" in custom.read_text(encoding="utf-8")
    assert (project / "struaxis.toml").is_file()

    code, out, err = _call(["init", str(tmp_path / "blank"), "--name", "  "], capsys)
    assert code == 2
    assert out == ""
    assert "--name" in err


def test_cli_validate_matches_plan_and_fails_invalid(tmp_path, monkeypatch, capsys):
    config = _write_demo_pipeline(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("adopt_demo_pipe", None)
    try:
        code_p, out_p, err_p = _call(["plan", "--config", config], capsys)
        assert code_p == 0, err_p
        code_v, out_v, err_v = _call(["validate", "--config", config], capsys)
        assert code_v == 0, err_v
        assert json.loads(out_v) == json.loads(out_p)

        bad = tmp_path / "bad.toml"
        bad.write_text('[pipeline]\nfactory = "adopt_missing_mod:build"\n', encoding="utf-8")
        code, out, err = _call(["validate", "--config", bad], capsys)
        assert code == 2
        assert out == ""
        assert "Traceback" not in err
    finally:
        sys.modules.pop("adopt_demo_pipe", None)


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish", "powershell"])
def test_cli_completion_scripts(shell, capsys):
    code, out, err = _call(["completion", "--shell", shell], capsys)
    assert code == 0, err
    assert err == ""
    assert out.strip()
    for token in (
        "plan",
        "validate",
        "run",
        "resume",
        "init",
        "explain",
        "export",
        "gc",
        "costs",
        "clean",
        "doctor",
        "plugins",
        "instances",
        "runpod",
        "completion",
        "--home",
        "--workspace",
        "--help",
        "--version",
    ):
        assert token in out
    markers = {
        "bash": "complete -F",
        "zsh": "#compdef struaxis",
        "fish": "complete -c struaxis",
        "powershell": "Register-ArgumentCompleter",
    }
    assert markers[shell] in out

    code2, out2, err2 = _call(["completion", "--shell", shell], capsys)
    assert code2 == 0, err2
    assert out2 == out


def test_python_m_struaxis_entrypoint(tmp_path):
    src_root = Path(struaxis.__file__).resolve().parent.parent
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_root) + (os.pathsep + existing if existing else "")
    help_proc = subprocess.run(
        [sys.executable, "-m", "struaxis", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for command in ("init", "validate", "completion", "plugins", "explain", "export", "gc", "costs"):
        assert command in help_proc.stdout

    version_proc = subprocess.run(
        [sys.executable, "-m", "struaxis", "--version"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert version_proc.returncode == 0, version_proc.stderr
    assert "struaxis" in version_proc.stdout

    bad_proc = subprocess.run(
        [sys.executable, "-m", "struaxis", "no-such-command"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert bad_proc.returncode == 2
    assert "Traceback" not in bad_proc.stderr
