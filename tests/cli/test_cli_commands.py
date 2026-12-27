"""CLI commands wired to runtime features: explain, export, gc, costs, doctor, selection."""

from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

from struaxis.adapters.lifecycle import format_timestamp
from struaxis.artifacts.store import ArtifactStore
from struaxis.ledger.store import Ledger


def _call(argv, capsys):
    from struaxis.cli.main import main

    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def _write_echo_pipeline(tmp_path: Path) -> tuple[Path, str]:
    module_name = "cli_echo_pipe"
    (tmp_path / f"{module_name}.py").write_text(
        "from struaxis import JSON, Pipeline, node\n"
        "\n"
        "@node(name='echo', outputs={'out': JSON})\n"
        "def echo(ctx, inputs, config):\n"
        "    ctx.logger.info('echo node ran')\n"
        "    return {'out': {'value': 42}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='echo-demo', nodes=[echo])\n",
        encoding="utf-8",
    )
    config = tmp_path / "echo.toml"
    config.write_text(
        '[pipeline]\nfactory = "cli_echo_pipe:build"\n',
        encoding="utf-8",
    )
    sys.modules.pop(module_name, None)
    return config, module_name


def _write_chain_pipeline(tmp_path: Path, monkeypatch, module_name: str) -> tuple[Path, Path]:
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from struaxis import JSON, Pipeline, Value, node\n"
        "\n"
        "FAIL_FLAG = Path(__file__).with_name('fail_once.flag')\n"
        "\n"
        "@node(name='a', inputs={'n': Value}, outputs={'out': JSON})\n"
        "def a(ctx, inputs, config):\n"
        "    return {'out': {'value': inputs['n'] + 1}}\n"
        "\n"
        "@node(name='b', inputs={'up': JSON}, outputs={'out': JSON})\n"
        "def b(ctx, inputs, config):\n"
        "    if config.get('fail_once') and not FAIL_FLAG.exists():\n"
        "        FAIL_FLAG.write_text('failed', encoding='utf-8')\n"
        "        raise ValueError('b failed once')\n"
        "    payload = json.loads(ctx.artifacts.read_bytes(inputs['up']))\n"
        "    return {'out': {'value': payload['value'] * 2}}\n"
        "\n"
        "@node(name='c', inputs={'up': JSON}, outputs={'out': JSON})\n"
        "def c(ctx, inputs, config):\n"
        "    payload = json.loads(ctx.artifacts.read_bytes(inputs['up']))\n"
        "    return {'out': {'value': payload['value'] + 10}}\n"
        "\n"
        "@node(name='d', outputs={'out': JSON})\n"
        "def d(ctx, inputs, config):\n"
        "    return {'out': {'value': 99}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(\n"
        "        name='chain',\n"
        "        nodes=[a, b, c, d],\n"
        "        inputs={'n': Value},\n"
        "        bindings={'a.n': 'n', 'b.up': 'a.out', 'c.up': 'b.out'},\n"
        "        config=dict(config),\n"
        "    )\n",
        encoding="utf-8",
    )
    config = tmp_path / "chain.toml"
    config.write_text(
        f'[pipeline]\nfactory = "{module_name}:build"\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(module_name, None)
    return config, module_path


def test_cli_explain_reports_cache_key_without_executing(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "executed.marker"
    module_name = "cli_explain_pipe"
    (tmp_path / f"{module_name}.py").write_text(
        "from pathlib import Path\n"
        "from struaxis import JSON, Pipeline, Value, node\n"
        "\n"
        "@node(name='work', inputs={'n': Value}, outputs={'out': JSON}, config_keys=['factor'])\n"
        "def work(ctx, inputs, config):\n"
        f"    Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
        "    return {'out': {'value': inputs['n'] * config.get('factor', 2)}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='explain-demo', nodes=[work], inputs={'n': Value},\n"
        "                    bindings={'work.n': 'n'}, config=dict(config))\n",
        encoding="utf-8",
    )
    config = tmp_path / "explain.toml"
    config.write_text(
        '[pipeline]\nfactory = "cli_explain_pipe:build"\n'
        "[pipeline.config]\nfactor = 3\n\n"
        "[inputs]\nn = 4\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(module_name, None)
    home = tmp_path / ".home"
    try:
        code, out, err = _call(
            [
                "explain",
                "--node",
                "work",
                "--config",
                config,
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["node"] == "work"
        assert payload["reason"] is None
        assert len(payload["cache_key"]) == 64
        assert payload["components"]["config"] == {"factor": 3}
        assert not marker.exists()
        ledger = Ledger(home / "ledger.sqlite3")
        try:
            assert ledger.list_runs() == []
        finally:
            ledger.close()

        code, out, err = _call(
            [
                "explain",
                "--node",
                "missing",
                "--config",
                config,
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "Traceback" not in err
    finally:
        sys.modules.pop(module_name, None)


def test_cli_explain_supports_map_nodes(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "map_executed.marker"
    module_name = "cli_map_explain_pipe"
    (tmp_path / f"{module_name}.py").write_text(
        "from pathlib import Path\n"
        "from struaxis import JSON, Pipeline, map_node\n"
        "\n"
        "@map_node(name='mapper', inputs={'items': JSON}, outputs={'results': JSON}, max_concurrency=3)\n"
        "def mapper(ctx, item, config):\n"
        f"    Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n"
        "    return item * 2\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='map-explain', nodes=[mapper], inputs={'items': JSON},\n"
        "                    bindings={'mapper.items': 'items'}, config=dict(config))\n",
        encoding="utf-8",
    )
    config = tmp_path / "map.toml"
    config.write_text(
        '[pipeline]\nfactory = "cli_map_explain_pipe:build"\n\n'
        "[inputs]\nitems = [1, 2, 3]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(module_name, None)
    try:
        code, out, err = _call(
            [
                "explain",
                "--node",
                "mapper",
                "--config",
                config,
                "--home",
                tmp_path / ".home",
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        payload = json.loads(out)
        assert payload["node"] == "mapper"
        assert payload["components"]["map"]["max_concurrency"] == 3
        assert payload["cache_policy"]["map"]["items_input"] == "items"
        assert not marker.exists()
    finally:
        sys.modules.pop(module_name, None)


def test_cli_export_bundle_zip_and_directory(tmp_path, monkeypatch, capsys):
    config, module_name = _write_echo_pipeline(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    home = tmp_path / ".home"
    try:
        code, out, err = _call(
            ["run", "--config", config, "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 0, err
        run_id = json.loads(out)["run_id"]

        bundle_dir = tmp_path / "bundle-dir"
        code, out, err = _call(
            ["export", run_id, "--out", bundle_dir, "--home", home, "--workspace", tmp_path],
            capsys,
        )
        assert code == 0, err
        report = json.loads(out)
        assert report["ok"] is True
        assert report["format"] == "directory"
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["run_id"] == run_id
        assert manifest["run"]["pipeline_name"] == "echo-demo"
        assert manifest["verification"]["ok"] is True
        assert report["outputs_checked"] == 1

        zip_path = tmp_path / "bundle.zip"
        code, out, err = _call(
            [
                "export",
                run_id,
                "--out",
                zip_path,
                "--no-cas-artifacts",
                "--no-logs",
                "--no-verify",
                "--config",
                config,
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        report2 = json.loads(out)
        assert report2["format"] == "zip"
        assert report2["artifacts_included"] == 0
        assert report2["logs_included"] == 0
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            assert "manifest.json" in names
            manifest2 = json.loads(archive.read("manifest.json").decode("utf-8"))
            assert manifest2["artifact_files"] == []
            assert manifest2["logs"] == []
            assert manifest2["outputs"][0]["bundle_path"] is None

        code, out, err = _call(
            ["export", "missing-run", "--out", tmp_path / "missing.zip", "--home", home],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "Traceback" not in err
    finally:
        sys.modules.pop(module_name, None)


def test_cli_export_reads_secrets_env_from_config_for_redaction(
    tmp_path, monkeypatch, capsys
):
    secret = "S3cr3t-CLI-Value-98765"
    monkeypatch.setenv("STRUAXIS_CLI_TEST_SECRET", secret)
    module_name = "cli_secret_pipe"
    (tmp_path / f"{module_name}.py").write_text(
        "import os\n"
        "from struaxis import JSON, Pipeline, node\n"
        "\n"
        "@node(name='secret', outputs={'out': JSON})\n"
        "def secret(ctx, inputs, config):\n"
        "    ctx.logger.info('secret=%s', os.environ.get('STRUAXIS_CLI_TEST_SECRET', ''))\n"
        "    return {'out': {'value': 'ok'}}\n"
        "\n"
        "def build(config):\n"
        "    return Pipeline(name='secret-demo', nodes=[secret])\n",
        encoding="utf-8",
    )
    config = tmp_path / "secret.toml"
    config.write_text(
        '[pipeline]\nfactory = "cli_secret_pipe:build"\n\n'
        "[run]\nsecrets_env = [\"STRUAXIS_CLI_TEST_SECRET\"]\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(module_name, None)
    home = tmp_path / ".home"
    try:
        code, out, err = _call(
            ["run", "--config", config, "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 0, err
        assert secret not in out + err
        run_id = json.loads(out)["run_id"]

        zip_path = tmp_path / "secret-bundle.zip"
        code, out, err = _call(
            [
                "export",
                run_id,
                "--out",
                zip_path,
                "--config",
                config,
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        assert secret not in out + err
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                content = archive.read(name)
                assert secret.encode("utf-8") not in content
    finally:
        sys.modules.pop(module_name, None)


def test_cli_gc_dry_run_real_and_clean_cas(tmp_path, monkeypatch, capsys):
    config, module_name = _write_echo_pipeline(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    home = tmp_path / ".home"
    try:
        code, out, err = _call(
            ["run", "--config", config, "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 0, err
        store = ArtifactStore(home / "artifacts", workspace=tmp_path)
        orphan = store.put_bytes(b"orphan-bytes")
        orphan_path = store.blob_path(orphan.sha256)

        code, out, err = _call(
            ["gc", "--dry-run", "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 0, err
        dry = json.loads(out)
        assert dry["dry_run"] is True
        assert dry["cas_blobs_deleted"] == 0
        assert orphan.sha256 in dry["cas"]["unreferenced_hashes"]
        assert orphan_path.is_file()

        code, out, err = _call(["gc", "--home", home, "--workspace", tmp_path], capsys)
        assert code == 0, err
        real = json.loads(out)
        assert real["dry_run"] is False
        assert real["cas_blobs_deleted"] == 1
        assert not orphan_path.exists()
        remaining = store.list_cas_blobs()
        assert remaining
        assert all(blob["sha256"] != orphan.sha256 for blob in remaining)

        orphan2 = store.put_bytes(b"orphan-two")
        orphan2_path = store.blob_path(orphan2.sha256)
        code, out, err = _call(
            ["clean", "--cas", "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 2
        assert "yes" in err.lower()
        assert orphan2_path.is_file()

        code, out, err = _call(
            ["clean", "--cas", "--yes", "--home", home, "--workspace", tmp_path], capsys
        )
        assert code == 0, err
        cleaned = json.loads(out)["cleaned"]
        assert cleaned["cas"]["cas_blobs_deleted"] == 1
        assert not orphan2_path.exists()
    finally:
        sys.modules.pop(module_name, None)


def test_cli_cost_report_empty_and_filtered(tmp_path, capsys):
    home = tmp_path / ".home"
    code, out, err = _call(["costs", "--home", home], capsys)
    assert code == 0, err
    empty = json.loads(out)
    assert empty["run_id"] is None
    assert empty["totals"]["spend_usd"] == 0.0
    assert empty["leases"]["count"] == 0

    ledger = Ledger(home / "ledger.sqlite3")
    try:
        ledger.create_run("run-1", "cost-demo")
        ledger.create_run("run-2", "cost-demo")
        ledger.record_usage(
            "run-1",
            provider="openai",
            model="demo",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.5,
            node_name="n1",
            metadata={"token": "should-not-leak"},
        )
        ledger.record_usage(
            "run-2",
            provider="openai",
            model="demo",
            prompt_tokens=2,
            completion_tokens=1,
            cost_usd=0.1,
            node_name="n2",
        )
        now = time.time()
        ledger.upsert_lease(
            "vast:1",
            provider="vast",
            instance_id="1",
            status="active",
            hourly_cost=2.0,
            metadata={
                "run_id": "run-1",
                "opened_at": format_timestamp(now - 3600),
                "expires_at": format_timestamp(now + 3600),
                "api_key": "should-not-leak-2",
            },
        )
    finally:
        ledger.close()

    code, out, err = _call(["costs", "--home", home], capsys)
    assert code == 0, err
    report = json.loads(out)
    assert report["totals"]["requests"] == 2
    assert report["totals"]["total_tokens"] == 18
    assert report["leases"]["count"] == 1
    assert report["leases"]["active"] == 1
    assert "should-not-leak" not in out
    assert "should-not-leak-2" not in out

    code, out, err = _call(["costs", "--run-id", "run-1", "--home", home], capsys)
    assert code == 0, err
    filtered = json.loads(out)
    assert filtered["run_id"] == "run-1"
    assert filtered["totals"]["requests"] == 1
    assert filtered["usage"]["prompt_tokens"] == 10
    assert filtered["leases"]["count"] == 1


def test_cli_doctor_reports_lease_diagnostics(tmp_path, capsys):
    home = tmp_path / ".home"
    now = time.time()
    ledger = Ledger(home / "ledger.sqlite3")
    try:
        ledger.upsert_lease(
            "vast:active",
            provider="vast",
            instance_id="1",
            status="active",
            hourly_cost=1.0,
            metadata={
                "opened_at": format_timestamp(now - 60),
                "heartbeat_at": format_timestamp(now),
                "expires_at": format_timestamp(now + 3600),
            },
        )
        ledger.upsert_lease(
            "vast:expired",
            provider="vast",
            instance_id="2",
            status="active",
            hourly_cost=1.0,
            metadata={
                "opened_at": format_timestamp(now - 7200),
                "heartbeat_at": format_timestamp(now - 3600),
                "expires_at": format_timestamp(now - 60),
            },
        )
        ledger.upsert_lease(
            "runpod:done",
            provider="runpod",
            instance_id="3",
            status="released",
            hourly_cost=1.0,
            metadata={},
            released=True,
        )
    finally:
        ledger.close()

    code, out, err = _call(["doctor", "--home", home], capsys)
    assert code == 0, err
    report = json.loads(out)
    for key in (
        "struaxis_version",
        "python",
        "home",
        "workspace",
        "ledger_path",
        "schema_version",
        "ledger_integrity",
        "run_count",
        "artifacts_dir",
        "httpx_available",
    ):
        assert key in report
    leases = report["leases"]
    assert leases["total"] == 3
    assert leases["active"] == 2
    assert leases["expired_active"] == 1
    assert leases["expired"] == 1
    assert leases["active_unexpired"] == 1
    assert set(leases["active_lease_ids"]) == {"vast:active", "vast:expired"}
    assert leases["expired_active_lease_ids"] == ["vast:expired"]


def test_cli_run_to_selection_and_validation(tmp_path, monkeypatch, capsys):
    module_name = "cli_chain_pipe_to"
    config, _module_path = _write_chain_pipeline(tmp_path, monkeypatch, module_name)
    home = tmp_path / ".home"
    try:
        code, out, err = _call(
            [
                "run",
                "--config",
                config,
                "--to",
                "c",
                "--input",
                "n=1",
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
        assert result["node_states"] == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "skipped",
        }
        assert set(result["outputs"]) == {"a", "b", "c"}

        code, out, err = _call(
            [
                "run",
                "--config",
                config,
                "--only",
                "FutureNode",
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "unknown node" in err.lower()

        code, out, err = _call(
            [
                "run",
                "--config",
                config,
                "--only",
                "a",
                "--to",
                "c",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "mutually exclusive" in err.lower()
        assert "Traceback" not in err

        code, out, err = _call(
            [
                "run",
                "--config",
                config,
                "--retry-failed",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "Traceback" not in err
    finally:
        sys.modules.pop(module_name, None)


def test_cli_resume_only_and_failed_selection(tmp_path, monkeypatch, capsys):
    module_name = "cli_chain_pipe_resume"
    config, _module_path = _write_chain_pipeline(tmp_path, monkeypatch, module_name)
    home = tmp_path / ".home"
    try:
        fail_config = tmp_path / "chain-fail.toml"
        fail_config.write_text(
            f'[pipeline]\nfactory = "{module_name}:build"\n\n'
            "[pipeline.config]\nfail_once = true\n",
            encoding="utf-8",
        )
        code, out, err = _call(
            [
                "run",
                "--config",
                fail_config,
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 1, err
        failed = json.loads(out)
        assert failed["status"] == "failed"
        assert failed["node_states"]["a"] == "succeeded"
        assert failed["node_states"]["b"] == "failed"
        run_id = failed["run_id"]

        code, out, err = _call(
            [
                "resume",
                run_id,
                "--only",
                "b",
                "--config",
                fail_config,
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        resumed = json.loads(out)
        assert resumed["status"] == "succeeded"
        assert resumed["node_states"]["a"] == "succeeded"
        assert resumed["node_states"]["b"] == "succeeded"
        assert resumed["node_states"]["c"] == "skipped"
        assert resumed["node_states"]["d"] == "skipped"

        code, out, err = _call(
            [
                "resume",
                run_id,
                "--only",
                "b",
                "--failed",
                "--config",
                fail_config,
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 2
        assert out == ""
        assert "mutually exclusive" in err.lower()
        assert "Traceback" not in err
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.parametrize("flag", ["--failed", "--retry-failed"])
def test_cli_resume_failed_retries_failed_and_pending(tmp_path, monkeypatch, capsys, flag):
    module_name = f"cli_chain_pipe_failed_{flag.lstrip('-').replace('-', '_')}"
    config, _module_path = _write_chain_pipeline(tmp_path, monkeypatch, module_name)
    home = tmp_path / ".home"
    try:
        fail_config = tmp_path / "chain-fail.toml"
        fail_config.write_text(
            f'[pipeline]\nfactory = "{module_name}:build"\n\n'
            "[pipeline.config]\nfail_once = true\n",
            encoding="utf-8",
        )
        code, out, err = _call(
            [
                "run",
                "--config",
                fail_config,
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 1, err
        run_id = json.loads(out)["run_id"]

        code, out, err = _call(
            [
                "resume",
                run_id,
                flag,
                "--config",
                fail_config,
                "--input",
                "n=1",
                "--home",
                home,
                "--workspace",
                tmp_path,
            ],
            capsys,
        )
        assert code == 0, err
        resumed = json.loads(out)
        assert resumed["status"] == "succeeded"
        assert resumed["node_states"] == {
            "a": "succeeded",
            "b": "succeeded",
            "c": "succeeded",
            "d": "succeeded",
        }
    finally:
        sys.modules.pop(module_name, None)
