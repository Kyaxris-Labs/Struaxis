"""Run provenance: verification, portable bundles and garbage collection."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from struaxis import JSON, File, Pipeline, node
from struaxis.redaction import REDACTED
from struaxis.runtime.engine import Engine
from struaxis.runtime.provenance import (
    BUNDLE_SCHEMA_VERSION,
    ProvenanceError,
    export_run_bundle,
    garbage_collect,
    verify_run,
)

SECRETS = (
    "opaque-secret-456",
    "hunter2-secret",
    "token-secret-xyz",
    "pipeline-secret-key",
    "usage-secret-key",
    "event-secret",
    "event-password",
    "log-secret-value",
)


def _engine(tmp_path: Path, *, secrets: tuple[str, ...] = ()) -> Engine:
    return Engine(home=tmp_path / "home", workspace=tmp_path / "workspace", secrets=secrets)


def _demo_pipeline() -> Pipeline:
    @node(name="produce", outputs={"report": File, "meta": JSON, "ref": File})
    def produce(ctx, inputs, config):
        ctx.logger.info("produced report token=log-secret-value")
        report = ctx.output_path("report")
        report.write_bytes(b"cas report content\n")
        ref_path = ctx.workspace / "exports" / "dataset.bin"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_bytes(b"reference dataset bytes")
        ctx.reference_output("ref")
        return {"report": report, "ref": ref_path, "meta": {"rows": 3, "status": "ok"}}

    return Pipeline(
        name="provenance-demo",
        nodes=[produce],
        config={"api_key": "pipeline-secret-key"},
    )


def _run_demo(engine: Engine) -> str:
    result = engine.run(
        _demo_pipeline(),
        config={
            "opaque": "opaque-secret-456",
            "password": "hunter2-secret",
            "note": "authorization: Bearer token-secret-xyz",
        },
    )
    assert result.status == "succeeded"
    return result.run_id


def _outputs_by_name(ledger, run_id: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for node_run in ledger.list_node_runs(run_id):
        for output in ledger.list_outputs(node_run["node_run_id"]):
            rows[output["name"]] = output
    return rows


def _read_bundle(path: Path) -> dict[str, bytes]:
    if path.is_dir():
        return {
            item.relative_to(path).as_posix(): item.read_bytes()
            for item in sorted(path.rglob("*"))
            if item.is_file()
        }
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_verify_run_ok_with_cas_and_reference_outputs(tmp_path):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        report = verify_run(engine.ledger, engine.workspace, run_id)
        assert report["ok"] is True
        assert report["run_id"] == run_id
        assert report["checked"] == 3
        assert report["missing"] == 0
        assert report["corrupt"] == 0
        assert report["reference_missing"] == 0
        assert report["reference_corrupt"] == 0
        assert report["error"] is None
        assert [detail["output"] for detail in report["details"]] == ["meta", "ref", "report"]
        assert all(detail["status"] == "ok" and detail["ok"] for detail in report["details"])

        by_name = {detail["output"]: detail for detail in report["details"]}
        outputs = _outputs_by_name(engine.ledger, run_id)
        for name in ("meta", "report"):
            assert by_name[name]["storage"] == "cas"
            assert by_name[name]["path"] == str(engine.artifacts.blob_path(outputs[name]["sha256"]))
            assert by_name[name]["actual_sha256"] == outputs[name]["sha256"]
        assert by_name["ref"]["storage"] == "reference"
        ref_path = (engine.workspace / "exports" / "dataset.bin").resolve()
        assert by_name["ref"]["path"] == str(ref_path)
        assert by_name["ref"]["actual_sha256"] == outputs["ref"]["sha256"]
        # Reference files are not copied into the CAS.
        assert not engine.artifacts.blob_path(outputs["ref"]["sha256"]).exists()
        cas_hashes = {blob["sha256"] for blob in engine.artifacts.list_cas_blobs()}
        assert cas_hashes == {outputs["meta"]["sha256"], outputs["report"]["sha256"]}

        explicit = verify_run(
            engine.ledger, engine.workspace, run_id, artifacts=engine.artifacts
        )
        assert explicit == report
        missing_run = verify_run(engine.ledger, engine.workspace, "no-such-run")
        assert missing_run["ok"] is False
        assert missing_run["run_id"] == "no-such-run"
        assert missing_run["checked"] == 0
        assert missing_run["details"] == []
        assert "not found" in missing_run["error"]


@pytest.mark.parametrize("bundle_name", ["bundle-dir", "bundle.zip"])
def test_export_run_bundle_directory_and_zip(tmp_path, bundle_name):
    with _engine(tmp_path, secrets=SECRETS) as engine:
        run_id = _run_demo(engine)
        engine.ledger.record_usage(
            run_id,
            provider="unit",
            model="demo",
            prompt_tokens=100,
            completion_tokens=50,
            cost_usd=0.01,
            node_name="produce",
            metadata={"api_key": "usage-secret-key", "region": "local"},
        )
        engine.ledger.record_event(
            run_id,
            "custom_event",
            node_name="produce",
            message="token=event-secret",
            data={"password": "event-password", "safe": 1},
        )
        outputs = _outputs_by_name(engine.ledger, run_id)
        ref_file = engine.workspace / "exports" / "dataset.bin"
        assert ref_file.read_bytes() == b"reference dataset bytes"

        out = tmp_path / bundle_name
        report = export_run_bundle(
            engine.ledger,
            engine.workspace,
            run_id,
            out,
            secrets=SECRETS,
        )
        expected_format = "zip" if bundle_name.endswith(".zip") else "directory"
        assert report["ok"] is True
        assert report["format"] == expected_format
        assert report["run_id"] == run_id
        assert report["path"] == str(out)
        assert report["outputs_checked"] == 3
        assert report["artifacts_included"] == 2
        assert report["logs_included"] == 1
        assert len(report["manifest_sha256"]) == 64
        if expected_format == "zip":
            assert report["archive_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
        else:
            assert report["archive_sha256"] is None
        assert out.exists()
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(f".{bundle_name}")]

        files = _read_bundle(out)
        report_sha = outputs["report"]["sha256"]
        meta_sha = outputs["meta"]["sha256"]
        ref_sha = outputs["ref"]["sha256"]
        artifact_paths = {f"artifacts/{report_sha}", f"artifacts/{meta_sha}"}
        assert artifact_paths <= set(files)
        assert f"artifacts/{ref_sha}" not in files
        assert set(files) == artifact_paths | {
            "manifest.json",
            "README.md",
            "logs/produce/attempt-1.log",
        }
        assert files[f"artifacts/{report_sha}"] == b"cas report content\n"
        assert json.loads(files[f"artifacts/{meta_sha}"].decode("utf-8")) == {
            "rows": 3,
            "status": "ok",
        }
        assert b"produced report" in files["logs/produce/attempt-1.log"]
        assert b"log-secret-value" not in files["logs/produce/attempt-1.log"]
        assert REDACTED.encode() in files["logs/produce/attempt-1.log"]

        manifest_text = files["manifest.json"].decode("utf-8")
        manifest = json.loads(manifest_text)
        assert manifest_text == (
            json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        )
        assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION == 1
        exported_at = manifest["exported_at"]
        assert exported_at.endswith("Z")
        parsed = datetime.fromisoformat(exported_at[:-1] + "+00:00")
        assert parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0
        assert manifest["run_id"] == run_id
        assert manifest["run"]["run_id"] == run_id
        assert manifest["run"]["status"] == "succeeded"
        assert manifest["run"]["config"]["api_key"] == REDACTED
        assert manifest["run"]["config"]["password"] == REDACTED
        assert manifest["run"]["config"]["opaque"] == REDACTED
        assert REDACTED in manifest["run"]["config"]["note"]
        assert manifest["run"]["config"]["api_key"] == REDACTED

        assert len(manifest["node_runs"]) == 1
        assert manifest["node_runs"][0]["node_name"] == "produce"
        assert len(manifest["attempts"]) == 1
        assert manifest["attempts"][0]["log_bundle_path"] == "logs/produce/attempt-1.log"
        event_types = [event["event_type"] for event in manifest["events"]]
        assert "run_started" in event_types and "custom_event" in event_types
        custom_event = next(e for e in manifest["events"] if e["event_type"] == "custom_event")
        assert custom_event["data"]["password"] == REDACTED
        assert custom_event["data"]["safe"] == 1
        assert REDACTED in custom_event["message"]

        assert manifest["usage"]["totals"] == {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "cost_usd": 0.01,
            "calls": 1,
            "cache_hits": 0,
        }
        assert len(manifest["usage"]["rows"]) == 1
        usage_row = manifest["usage"]["rows"][0]
        assert usage_row["prompt_tokens"] == 100
        assert usage_row["completion_tokens"] == 50
        assert usage_row["metadata"]["api_key"] == REDACTED
        assert usage_row["metadata"]["region"] == "local"

        manifest_outputs = {item["name"]: item for item in manifest["outputs"]}
        assert set(manifest_outputs) == {"meta", "ref", "report"}
        report_out = manifest_outputs["report"]
        assert report_out["storage"] == "cas"
        assert report_out["sha256"] == report_sha
        assert report_out["size"] == outputs["report"]["size"]
        assert report_out["media_type"] == outputs["report"]["media_type"]
        assert report_out["verified"] is True
        assert report_out["verification_status"] == "ok"
        assert report_out["bundle_path"] == f"artifacts/{report_sha}"
        assert report_out["path"] == str(engine.artifacts.blob_path(report_sha))
        ref_out = manifest_outputs["ref"]
        assert ref_out["storage"] == "reference"
        assert ref_out["sha256"] == ref_sha
        assert ref_out["relative_path"] == "exports/dataset.bin"
        assert ref_out["bundle_path"] is None
        assert ref_out["verified"] is True
        assert ref_out["verification_status"] == "ok"
        assert ref_out["path"] == str(ref_file.resolve())

        expected_artifact_files = sorted(
            [
                {
                    "path": f"artifacts/{meta_sha}",
                    "sha256": meta_sha,
                    "size": len(files[f"artifacts/{meta_sha}"]),
                },
                {
                    "path": f"artifacts/{report_sha}",
                    "sha256": report_sha,
                    "size": len(b"cas report content\n"),
                },
            ],
            key=lambda item: item["path"],
        )
        assert manifest["artifact_files"] == expected_artifact_files
        listed = {item["path"]: item for item in manifest["files"]}
        assert set(listed) == artifact_paths | {"README.md", "logs/produce/attempt-1.log"}
        for relative, item in listed.items():
            payload = files[relative]
            assert item["sha256"] == hashlib.sha256(payload).hexdigest()
            assert item["size"] == len(payload)
        assert manifest["verification"] == {
            "ok": True,
            "checked": 3,
            "missing": 0,
            "corrupt": 0,
            "reference_missing": 0,
            "reference_corrupt": 0,
        }
        assert len(manifest["logs"]) == 1
        log_entry = manifest["logs"][0]
        assert log_entry["bundle_path"] == "logs/produce/attempt-1.log"
        assert log_entry["sha256"] == hashlib.sha256(files["logs/produce/attempt-1.log"]).hexdigest()

        readme = files["README.md"].decode("utf-8")
        assert run_id in readme
        assert "Verification: passed" in readme
        assert "produce/report" in readme
        assert "exports/dataset.bin" in readme

        returned_files = {item["path"]: item for item in report["files"]}
        assert returned_files["manifest.json"]["sha256"] == report["manifest_sha256"]
        assert set(returned_files) == set(files)

        # No known secret appears anywhere in textual bundle files.
        all_text = "\n".join(
            payload.decode("utf-8", errors="ignore")
            for relative, payload in files.items()
            if not relative.startswith("artifacts/")
        )
        for secret in SECRETS:
            assert secret not in all_text, secret
        assert "log-secret-value" not in all_text


def test_export_bundle_default_redaction_and_cas_metadata_only(tmp_path):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        outputs = _outputs_by_name(engine.ledger, run_id)
        out = tmp_path / "meta-only"
        report = export_run_bundle(
            engine.ledger,
            engine.workspace,
            run_id,
            out,
            include_cas_artifacts=False,
        )
        assert report["artifacts_included"] == 0
        assert report["outputs_checked"] == 3
        files = _read_bundle(out)
        assert set(files) == {
            "manifest.json",
            "README.md",
            "logs/produce/attempt-1.log",
        }
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
        assert manifest["artifact_files"] == []
        assert manifest["verification"]["ok"] is True
        for item in manifest["outputs"]:
            assert item["verified"] is True
            assert item["verification_status"] == "ok"
            assert item["bundle_path"] is None
        assert manifest["run"]["config"]["api_key"] == REDACTED
        assert manifest["run"]["config"]["password"] == REDACTED
        # Reference bytes are never copied even when CAS artifacts are skipped.
        assert not any(name.startswith("artifacts/") for name in files)
        assert outputs["ref"]["storage"] == "reference"


def test_export_bundle_include_logs_false_and_missing_logs_tolerated(tmp_path):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        attempts = [
            attempt
            for node_run in engine.ledger.list_node_runs(run_id)
            for attempt in engine.ledger.list_attempts(node_run["node_run_id"])
        ]
        assert len(attempts) == 1
        log_path = Path(attempts[0]["log_path"])
        assert log_path.is_file()

        no_logs = tmp_path / "no-logs"
        report = export_run_bundle(
            engine.ledger, engine.workspace, run_id, no_logs, include_logs=False
        )
        assert report["logs_included"] == 0
        manifest = json.loads((no_logs / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["logs"] == []
        assert manifest["attempts"][0]["log_bundle_path"] is None
        assert not (no_logs / "logs").exists()

        log_path.unlink()
        missing_logs = tmp_path / "missing-logs.zip"
        report2 = export_run_bundle(engine.ledger, engine.workspace, run_id, missing_logs)
        assert report2["logs_included"] == 0
        files = _read_bundle(missing_logs)
        manifest2 = json.loads(files["manifest.json"].decode("utf-8"))
        assert manifest2["logs"] == []
        assert "logs" not in {name.split("/")[0] for name in files}


@pytest.mark.parametrize("failure", ["missing", "corrupt"])
def test_verify_and_export_detect_cas_damage(tmp_path, failure):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        outputs = _outputs_by_name(engine.ledger, run_id)
        report_sha = outputs["report"]["sha256"]
        blob = engine.artifacts.blob_path(report_sha)
        if failure == "missing":
            blob.unlink()
        else:
            blob.write_bytes(b"x" * len(b"cas report content\n"))

        verification = verify_run(engine.ledger, engine.workspace, run_id)
        assert verification["ok"] is False
        assert verification["checked"] == 3
        if failure == "missing":
            assert verification["missing"] == 1
            assert verification["corrupt"] == 0
        else:
            assert verification["missing"] == 0
            assert verification["corrupt"] == 1
        assert verification["reference_missing"] == 0
        assert verification["reference_corrupt"] == 0
        detail = next(d for d in verification["details"] if d["output"] == "report")
        assert detail["status"] == failure
        assert detail["ok"] is False
        assert detail["sha256"] == report_sha
        assert detail["reason"]

        target = tmp_path / f"rejected-{failure}.zip"
        with pytest.raises(ProvenanceError) as exc_info:
            export_run_bundle(engine.ledger, engine.workspace, run_id, target)
        assert exc_info.value.report is not None
        assert exc_info.value.report["ok"] is False
        assert not target.exists()
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(f".{target.name}")]

        # verify=False still writes a manifest that records the failed status,
        # but never copies damaged CAS bytes into the bundle.
        unverified = tmp_path / f"unverified-{failure}"
        report = export_run_bundle(
            engine.ledger,
            engine.workspace,
            run_id,
            unverified,
            verify=False,
        )
        assert report["artifacts_included"] == 1
        files = _read_bundle(unverified)
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
        assert manifest["verification"]["ok"] is False
        assert manifest["verification"][failure] == 1
        report_out = next(o for o in manifest["outputs"] if o["name"] == "report")
        assert report_out["verified"] is False
        assert report_out["verification_status"] == failure
        assert report_out["bundle_path"] is None
        assert f"artifacts/{report_sha}" not in files
        assert f"artifacts/{outputs['meta']['sha256']}" in files


def test_verify_and_export_detect_reference_missing_and_corrupt(tmp_path):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        ref_file = engine.workspace / "exports" / "dataset.bin"
        ref_file.unlink()

        missing = verify_run(engine.ledger, engine.workspace, run_id)
        assert missing["ok"] is False
        assert missing["reference_missing"] == 1
        assert missing["reference_corrupt"] == 0
        assert missing["missing"] == 0
        assert missing["corrupt"] == 0
        detail = next(d for d in missing["details"] if d["output"] == "ref")
        assert detail["status"] == "reference_missing"
        assert detail["path"] == str(ref_file.resolve())

        target = tmp_path / "reject-ref"
        with pytest.raises(ProvenanceError):
            export_run_bundle(engine.ledger, engine.workspace, run_id, target)
        assert not target.exists()

        ref_file.write_bytes(b"tampered reference bytes")
        corrupt = verify_run(engine.ledger, engine.workspace, run_id)
        assert corrupt["ok"] is False
        assert corrupt["reference_missing"] == 0
        assert corrupt["reference_corrupt"] == 1
        assert corrupt["missing"] == 0
        assert corrupt["corrupt"] == 0
        detail = next(d for d in corrupt["details"] if d["output"] == "ref")
        assert detail["status"] == "reference_corrupt"
        assert detail["actual_size"] == len(b"tampered reference bytes")
        assert detail["actual_sha256"] != detail["sha256"]

        with pytest.raises(ProvenanceError):
            export_run_bundle(engine.ledger, engine.workspace, run_id, tmp_path / "reject-ref.zip")
        assert not (tmp_path / "reject-ref.zip").exists()

        # verify=False allows metadata-only export and records the failure.
        out = tmp_path / "ref-corrupt-unverified"
        export_run_bundle(
            engine.ledger, engine.workspace, run_id, out, verify=False, include_logs=False
        )
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        ref_out = next(o for o in manifest["outputs"] if o["name"] == "ref")
        assert ref_out["verified"] is False
        assert ref_out["verification_status"] == "reference_corrupt"
        assert manifest["verification"]["reference_corrupt"] == 1


def test_export_rejects_missing_run_and_non_empty_directory(tmp_path):
    with _engine(tmp_path) as engine:
        with pytest.raises(ProvenanceError, match="not found"):
            export_run_bundle(engine.ledger, engine.workspace, "missing-run", tmp_path / "out")

        run_id = _run_demo(engine)
        existing = tmp_path / "existing"
        existing.mkdir()
        (existing / "keep.txt").write_text("keep", encoding="utf-8")
        with pytest.raises(ProvenanceError, match="not empty"):
            export_run_bundle(engine.ledger, engine.workspace, run_id, existing)
        assert (existing / "keep.txt").read_text(encoding="utf-8") == "keep"
        assert sorted(p.name for p in existing.iterdir()) == ["keep.txt"]

        # An existing empty directory is allowed.
        empty = tmp_path / "empty"
        empty.mkdir()
        report = export_run_bundle(engine.ledger, engine.workspace, run_id, empty)
        assert report["ok"] is True
        assert (empty / "manifest.json").is_file()


def test_garbage_collect_combined_dry_run_and_real(tmp_path):
    with _engine(tmp_path) as engine:
        run_id = _run_demo(engine)
        outputs = _outputs_by_name(engine.ledger, run_id)
        live_hashes = {outputs["report"]["sha256"], outputs["meta"]["sha256"]}
        assert engine.ledger.live_cas_hashes() == live_hashes

        # Orphan CAS blob with no ledger row.
        unrecorded = engine.artifacts.put_bytes(b"unrecorded orphan blob")
        # Orphan CAS artifact row (recorded then unlinked from node outputs).
        recorded = engine.artifacts.put_bytes(
            b"recorded orphan blob", logical_name="scratch.bin"
        )
        scratch = engine.ledger.create_node_run(run_id, "scratch", "ck-scratch", "local")
        engine.ledger.record_output(run_id, scratch, "out", recorded)
        engine.ledger.reset_node_run(scratch, clear_outputs=True)
        # Orphan reference artifact row; workspace file must never be touched.
        ref_file = engine.workspace / "exports" / "scratch-ref.bin"
        ref_file.write_bytes(b"workspace reference stays")
        scratch_ref = engine.ledger.create_node_run(
            run_id, "scratch-ref", "ck-scratch-ref", "local"
        )
        ref_artifact = engine.artifacts.put_file(
            ref_file, logical_name="scratch-ref", reference=True
        )
        engine.ledger.record_output(run_id, scratch_ref, "ref", ref_artifact)
        engine.ledger.reset_node_run(scratch_ref, clear_outputs=True)

        assert len(engine.ledger.list_artifacts()) == 5
        assert len(engine.ledger.unreferenced_artifacts()) == 2
        assert len(engine.artifacts.list_cas_blobs()) == 4
        workspace_ref = engine.workspace / "exports" / "dataset.bin"
        assert workspace_ref.read_bytes() == b"reference dataset bytes"

        dry = garbage_collect(engine.ledger, engine.artifacts, dry_run=True)
        assert dry["dry_run"] is True
        assert dry["live_hashes"] == 2
        assert dry["artifacts_deleted"] == 0
        assert dry["cas_blobs_deleted"] == 0
        assert dry["freed_bytes"] == 0
        assert dry["would_delete_artifacts"] == 2
        assert dry["would_delete_cas_blobs"] == 2
        assert dry["would_free_bytes"] == len(b"unrecorded orphan blob") + len(
            b"recorded orphan blob"
        )
        assert dry["artifacts"]["dry_run"] is True
        assert dry["artifacts"]["deleted"] == 0
        assert dry["artifacts"]["unreferenced"] == 2
        assert dry["cas"]["dry_run"] is True
        assert dry["cas"]["deleted"] == 0
        assert dry["cas"]["unreferenced"] == 2
        assert dry["cas"]["kept"] == 2
        assert engine.artifacts.blob_path(unrecorded.sha256).is_file()
        assert engine.artifacts.blob_path(recorded.sha256).is_file()
        assert len(engine.ledger.list_artifacts()) == 5

        real = garbage_collect(engine.ledger, engine.artifacts)
        assert real["dry_run"] is False
        assert real["live_hashes"] == 2
        assert real["artifacts_deleted"] == 2
        assert real["cas_blobs_deleted"] == 2
        assert real["freed_bytes"] == dry["would_free_bytes"]
        assert real["would_delete_artifacts"] == 2
        assert real["would_delete_cas_blobs"] == 2
        assert real["artifacts"]["hashes"] == sorted(
            [recorded.sha256, ref_artifact.sha256]
        )
        assert sorted(real["cas"]["deleted_hashes"]) == sorted(
            [unrecorded.sha256, recorded.sha256]
        )
        assert not engine.artifacts.blob_path(unrecorded.sha256).exists()
        assert not engine.artifacts.blob_path(recorded.sha256).exists()
        assert {blob["sha256"] for blob in engine.artifacts.list_cas_blobs()} == live_hashes
        assert ref_file.read_bytes() == b"workspace reference stays"
        assert workspace_ref.read_bytes() == b"reference dataset bytes"
        assert len(engine.ledger.list_artifacts()) == 3
        assert engine.ledger.unreferenced_artifacts() == []
        assert engine.ledger.check_integrity() is True
        assert verify_run(engine.ledger, engine.workspace, run_id)["ok"] is True

        again = garbage_collect(engine.ledger, engine.artifacts)
        assert again["artifacts_deleted"] == 0
        assert again["cas_blobs_deleted"] == 0
        assert again["freed_bytes"] == 0
        assert again["would_delete_artifacts"] == 0
        assert again["would_delete_cas_blobs"] == 0
        assert again["would_free_bytes"] == 0
