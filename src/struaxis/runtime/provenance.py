"""Run provenance: garbage collection, verification and portable run bundles."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from struaxis.artifacts.refs import ArtifactRef, sha256_bytes, sha256_file
from struaxis.artifacts.store import ArtifactStore
from struaxis.core.errors import ArtifactError, StruaxisError
from struaxis.ledger.schema import utc_now
from struaxis.ledger.store import Ledger
from struaxis.redaction import redact_text, redact_value

BUNDLE_SCHEMA_VERSION = 1

_CHUNK_SIZE = 1024 * 1024
_SAFE_SLUG = re.compile(r"[^A-Za-z0-9_.-]+")


class ProvenanceError(StruaxisError):
    """Run verification, bundle export or provenance maintenance failed."""

    def __init__(self, message: str, report: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, Any] | None = dict(report) if report is not None else None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _resolve_store(
    ledger: Ledger,
    workspace: Path | str | ArtifactStore | None,
    artifacts: ArtifactStore | None,
) -> tuple[ArtifactStore, Path | None]:
    """Return the artifact store to use and the workspace for references."""

    workspace_value: Path | str | None
    store: ArtifactStore | None
    if isinstance(workspace, ArtifactStore):
        workspace_value = workspace.workspace
        store = artifacts if artifacts is not None else workspace
    else:
        workspace_value = workspace
        store = artifacts
    ws = Path(workspace_value).expanduser().resolve() if workspace_value is not None else None
    if store is None:
        root = Path(ledger.path).expanduser().resolve().parent / "artifacts"
        if not root.is_dir() and ws is not None:
            alternative = ws / "artifacts"
            if alternative.is_dir():
                root = alternative
        store = ArtifactStore(root, workspace=ws)
    return store, ws


def _safe_slug(name: str) -> str:
    slug = _SAFE_SLUG.sub("_", str(name)).strip("._-")
    return slug or hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:12]


def _artifact_ref_from_output(output: Mapping[str, Any]) -> ArtifactRef:
    storage = output.get("storage")
    media_type = output.get("media_type")
    raw_meta = output.get("meta")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    return ArtifactRef(
        sha256=output["sha256"],
        size=int(output["size"]),
        media_type=str(media_type) if media_type not in (None, "") else "application/octet-stream",
        logical_name=output.get("logical_name"),
        relative_path=output.get("relative_path") or None,
        storage=str(storage) if storage not in (None, "") else "cas",
        meta=meta,
    )


def _verify_output(
    store: ArtifactStore,
    workspace: Path | None,
    node_run: Mapping[str, Any],
    output: Mapping[str, Any],
) -> dict[str, Any]:
    raw_storage = output.get("storage")
    storage = str(raw_storage) if raw_storage not in (None, "") else "cas"
    detail: dict[str, Any] = {
        "node_run_id": int(node_run["node_run_id"]),
        "node_name": str(node_run["node_name"]),
        "output": str(output["name"]),
        "artifact_id": (
            int(output["artifact_id"]) if output.get("artifact_id") is not None else None
        ),
        "logical_name": output.get("logical_name"),
        "storage": storage,
        "sha256": output.get("sha256"),
        "size": output.get("size"),
        "path": None,
        "status": "corrupt",
        "ok": False,
        "reason": None,
        "actual_sha256": None,
        "actual_size": None,
    }
    try:
        ref = _artifact_ref_from_output(output)
    except (KeyError, TypeError, ValueError) as exc:
        detail["status"] = "reference_corrupt" if storage == "reference" else "corrupt"
        detail["reason"] = f"invalid artifact metadata: {exc}"
        return detail

    detail["sha256"] = ref.sha256
    detail["size"] = ref.size

    if ref.storage == "cas":
        try:
            path = store.blob_path(ref.sha256)
        except ValueError as exc:
            detail["status"] = "corrupt"
            detail["reason"] = f"invalid CAS sha256: {exc}"
            return detail
        detail["path"] = str(path)
        if not path.is_file():
            detail["status"] = "missing"
            detail["reason"] = f"CAS blob is missing: {path}"
            return detail
        try:
            actual_sha, actual_size = _hash_file(path)
        except FileNotFoundError:
            detail["status"] = "missing"
            detail["reason"] = f"CAS blob is missing: {path}"
            return detail
        except OSError as exc:
            detail["status"] = "corrupt"
            detail["reason"] = f"CAS blob is unreadable: {exc}"
            return detail
        detail["actual_sha256"] = actual_sha
        detail["actual_size"] = actual_size
        if actual_sha != ref.sha256 or actual_size != ref.size:
            detail["status"] = "corrupt"
            detail["reason"] = (
                f"CAS blob mismatch: expected sha256={ref.sha256} size={ref.size}, "
                f"got sha256={actual_sha} size={actual_size}"
            )
            return detail
        detail["status"] = "ok"
        detail["ok"] = True
        return detail

    # reference artifact
    try:
        path = store.resolve(ref, workspace=workspace)
    except (ArtifactError, ValueError) as exc:
        detail["status"] = "reference_missing"
        detail["reason"] = f"invalid reference path: {exc}"
        return detail
    detail["path"] = str(path)
    if not path.is_file():
        detail["status"] = "reference_missing"
        detail["reason"] = f"reference file is missing: {path}"
        return detail
    try:
        actual_sha, actual_size = _hash_file(path)
    except FileNotFoundError:
        detail["status"] = "reference_missing"
        detail["reason"] = f"reference file is missing: {path}"
        return detail
    except OSError as exc:
        detail["status"] = "reference_corrupt"
        detail["reason"] = f"reference file is unreadable: {exc}"
        return detail
    detail["actual_sha256"] = actual_sha
    detail["actual_size"] = actual_size
    if actual_sha != ref.sha256 or actual_size != ref.size:
        detail["status"] = "reference_corrupt"
        detail["reason"] = (
            f"reference file mismatch: expected sha256={ref.sha256} size={ref.size}, "
            f"got sha256={actual_sha} size={actual_size}"
        )
        return detail
    detail["status"] = "ok"
    detail["ok"] = True
    return detail


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


# ---------------------------------------------------------------------------
# Garbage collection
# ---------------------------------------------------------------------------


def garbage_collect(
    ledger: Ledger,
    artifacts: ArtifactStore,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prune unreferenced artifact rows, then collect unreferenced CAS blobs.

    Live CAS hashes are read before pruning rows. Artifact rows not referenced
    by any ``node_outputs`` row are removed (or reported in dry-run mode), and
    then CAS blobs whose digest is not in that live set are removed. Reference
    workspace files are never touched.
    """

    live_hashes = ledger.live_cas_hashes()
    ledger_report = ledger.prune_unreferenced_artifacts(dry_run=dry_run)
    cas_report = artifacts.garbage_collect(live_hashes, dry_run=dry_run)
    return {
        "dry_run": bool(dry_run),
        "live_hashes": len(live_hashes),
        "artifacts": ledger_report,
        "cas": cas_report,
        "artifacts_deleted": ledger_report["deleted"],
        "cas_blobs_deleted": cas_report["deleted"],
        "freed_bytes": cas_report["freed_bytes"],
        "would_delete_artifacts": ledger_report["unreferenced"],
        "would_delete_cas_blobs": cas_report["unreferenced"],
        "would_free_bytes": cas_report["unreferenced_bytes"],
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_run(
    ledger: Ledger,
    workspace: Path | str | ArtifactStore | None,
    run_id: str,
    *,
    artifacts: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Verify every artifact output recorded for ``run_id``.

    CAS outputs are checked against their blob filename hash and recorded size;
    reference outputs are resolved safely inside ``workspace`` and hashed.
    Missing or corrupt files never raise: they are counted and described in
    ``details`` in deterministic ``(node_run_id, output)`` order.
    """

    store, ws = _resolve_store(ledger, workspace, artifacts)
    run = ledger.get_run(run_id)
    if run is None:
        return {
            "ok": False,
            "run_id": run_id,
            "checked": 0,
            "missing": 0,
            "corrupt": 0,
            "reference_missing": 0,
            "reference_corrupt": 0,
            "details": [],
            "error": f"run not found: {run_id}",
        }

    details: list[dict[str, Any]] = []
    counts = {"missing": 0, "corrupt": 0, "reference_missing": 0, "reference_corrupt": 0}
    for node_run in ledger.list_node_runs(run_id):
        node_run_id = int(node_run["node_run_id"])
        # Inspect attempts as part of the run's recorded history; artifact
        # verification itself only depends on outputs.
        ledger.list_attempts(node_run_id)
        for output in ledger.list_outputs(node_run_id):
            detail = _verify_output(store, ws, node_run, output)
            details.append(detail)
            status = detail["status"]
            if status in counts:
                counts[status] += 1
    details.sort(key=lambda item: (item["node_run_id"], item["output"]))
    return {
        "ok": all(value == 0 for value in counts.values()),
        "run_id": run_id,
        "checked": len(details),
        "missing": counts["missing"],
        "corrupt": counts["corrupt"],
        "reference_missing": counts["reference_missing"],
        "reference_corrupt": counts["reference_corrupt"],
        "details": details,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Bundle export
# ---------------------------------------------------------------------------


def _redact_usage_row(row: Mapping[str, Any], secrets: Iterable[str]) -> dict[str, Any]:
    # Redact metadata only: ``prompt_tokens``/``completion_tokens`` are metric
    # keys and must not be confused with secret ``token`` keys by redact_value.
    item = dict(row)
    metadata = item.get("metadata")
    item["metadata"] = redact_value(metadata if metadata is not None else {}, secrets)
    for field in ("node_name", "provider", "model"):
        value = item.get(field)
        if isinstance(value, str):
            item[field] = redact_text(value, secrets)
    return item


def _safe_log_path(
    raw_log: Any,
    ledger: Ledger,
    workspace: Path | None,
) -> Path | None:
    """Return a resolved log path only when it stays inside home or workspace."""

    try:
        raw = Path(str(raw_log)).expanduser()
    except (TypeError, ValueError):
        return None
    try:
        home = Path(ledger.path).expanduser().resolve().parent
    except OSError:
        return None
    roots = [home]
    if workspace is not None:
        with contextlib.suppress(OSError):
            roots.append(workspace.resolve())
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(home / raw)
        if workspace is not None:
            candidates.append(workspace / raw)
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            if not resolved.is_file():
                continue
        except (OSError, RuntimeError):
            continue
        if any(resolved == root or resolved.is_relative_to(root) for root in roots):
            return resolved
    return None


def _manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    text = json.dumps(
        manifest,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8") + b"\n"


def _render_readme(
    run_id: str,
    run: Mapping[str, Any],
    outputs: list[dict[str, Any]],
    totals: Mapping[str, Any],
    verification: Mapping[str, Any],
    exported_at: str,
) -> str:
    lines = [
        f"# Struaxis run {run_id}",
        "",
        f"- Pipeline: {run.get('pipeline_name')} (version {run.get('pipeline_version')})",
        f"- Status: {run.get('status')}",
        f"- Started: {run.get('started_at')}",
        f"- Finished: {run.get('finished_at') or 'not finished'}",
        f"- Exported: {exported_at}",
        (
            "- Verification: "
            f"{'passed' if verification.get('ok') else 'failed'} "
            f"({verification.get('checked', 0)} outputs checked)"
        ),
        "",
        "## Outputs",
    ]
    if outputs:
        for item in outputs:
            line = (
                f"- {item['node_name']}/{item['name']}: storage={item['storage']} "
                f"sha256={item['sha256']} size={item['size']} "
                f"status={item['verification_status']}"
            )
            if item.get("bundle_path"):
                line += f" bundle={item['bundle_path']}"
            elif item.get("relative_path"):
                line += f" workspace={item['relative_path']}"
            lines.append(line)
    else:
        lines.append("- (none)")
    lines.extend(
        [
            "",
            "## Usage",
            f"- Calls: {totals.get('calls', 0)}",
            f"- Prompt tokens: {totals.get('prompt_tokens', 0)}",
            f"- Completion tokens: {totals.get('completion_tokens', 0)}",
            f"- Cost USD: {totals.get('cost_usd', 0.0)}",
            "",
            "Reference artifacts are recorded by workspace-relative path and hash only; "
            "their bytes are not copied into this bundle.",
            "",
        ]
    )
    return "\n".join(lines)


def _zip_info(arcname: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def _copy_verified_file(source: Path, destination: Path, expected_sha: str, expected_size: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    try:
        with source.open("rb") as src, destination.open("wb") as dst:
            while True:
                chunk = src.read(_CHUNK_SIZE)
                if not chunk:
                    break
                dst.write(chunk)
                digest.update(chunk)
                total += len(chunk)
    except OSError as exc:
        raise ProvenanceError(f"cannot copy artifact {source}: {exc}") from exc
    if total != expected_size or digest.hexdigest() != expected_sha:
        raise ProvenanceError(
            f"artifact changed during export: {source} expected sha256={expected_sha} "
            f"size={expected_size}, got sha256={digest.hexdigest()} size={total}"
        )


def _write_directory_bundle(
    target: Path,
    metadata_files: Mapping[str, bytes],
    artifact_sources: Mapping[str, tuple[Path, str, int]],
) -> None:
    if target.exists():
        if target.is_symlink() or not target.is_dir():
            raise ProvenanceError(f"export directory target is not a directory: {target}")
        if any(target.iterdir()):
            raise ProvenanceError(f"export directory target is not empty: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ProvenanceError(f"cannot create export parent directory: {exc}") from exc
    try:
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        )
    except OSError as exc:
        raise ProvenanceError(f"cannot create temporary export directory: {exc}") from exc
    try:
        for relative, data in sorted(metadata_files.items()):
            destination = temp_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        for relative, (source, expected_sha, expected_size) in sorted(
            artifact_sources.items()
        ):
            _copy_verified_file(source, temp_dir / relative, expected_sha, expected_size)
        if target.exists():
            target.rmdir()
        os.replace(temp_dir, target)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _write_zip_bundle(
    target: Path,
    metadata_files: Mapping[str, bytes],
    artifact_sources: Mapping[str, tuple[Path, str, int]],
) -> str:
    if target.exists() and target.is_dir():
        raise ProvenanceError(f"export archive target is a directory: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(fd)
    except OSError as exc:
        raise ProvenanceError(f"cannot create temporary export archive: {exc}") from exc
    temp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative, data in sorted(metadata_files.items()):
                archive.writestr(_zip_info(relative), data)
            for relative, (source, expected_sha, expected_size) in sorted(
                artifact_sources.items()
            ):
                digest = hashlib.sha256()
                total = 0
                try:
                    with source.open("rb") as src, archive.open(
                        _zip_info(relative), "w"
                    ) as dst:
                        while True:
                            chunk = src.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            dst.write(chunk)
                            digest.update(chunk)
                            total += len(chunk)
                except OSError as exc:
                    raise ProvenanceError(f"cannot add artifact {source}: {exc}") from exc
                if total != expected_size or digest.hexdigest() != expected_sha:
                    raise ProvenanceError(
                        f"artifact changed during export: {source} expected "
                        f"sha256={expected_sha} size={expected_size}, got "
                        f"sha256={digest.hexdigest()} size={total}"
                    )
        os.replace(temp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temp_path.unlink()
        raise
    return sha256_file(target)


def export_run_bundle(
    ledger: Ledger,
    workspace: Path | str | ArtifactStore | None,
    run_id: str,
    out_path: Path | str,
    *,
    include_cas_artifacts: bool = True,
    verify: bool = True,
    include_logs: bool = True,
    secrets: Iterable[str] = (),
    artifacts: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Export a portable run bundle as a directory or ``.zip`` archive.

    ``out_path`` ending in ``.zip`` writes a zip archive atomically; any other
    path is treated as a directory target (it must not exist or be empty).
    The bundle contains ``manifest.json`` (deterministic sorted-key JSON),
    ``README.md``, CAS artifact blobs under ``artifacts/<sha256>`` and readable
    attempt logs under ``logs/``. Reference artifacts are metadata-only.

    With ``verify=True`` an invalid/missing output raises :class:`ProvenanceError`
    before anything is written. ``secrets`` is passed to the redaction helpers
    for defense-in-depth above the redaction already applied by the ledger.
    """

    run_id = str(run_id)
    raw_run = ledger.get_run(run_id)
    if raw_run is None:
        raise ProvenanceError(f"run not found: {run_id}")

    store, ws = _resolve_store(ledger, workspace, artifacts)
    verification = verify_run(ledger, workspace, run_id, artifacts=store)
    if verify and not verification["ok"]:
        problems = {
            "missing": verification["missing"],
            "corrupt": verification["corrupt"],
            "reference_missing": verification["reference_missing"],
            "reference_corrupt": verification["reference_corrupt"],
        }
        raise ProvenanceError(
            f"run {run_id} failed artifact verification: {problems}",
            report=verification,
        )

    secret_list = tuple(str(secret) for secret in secrets if secret)
    target = Path(out_path)
    bundle_format = "zip" if target.suffix.lower() == ".zip" else "directory"
    exported_at = utc_now()

    redacted_run = redact_value(raw_run, secret_list)
    if not isinstance(redacted_run, dict):  # pragma: no cover - defensive
        redacted_run = dict(raw_run)
    raw_node_runs = ledger.list_node_runs(run_id)
    node_runs_manifest = [redact_value(item, secret_list) for item in raw_node_runs]

    # Attempts + readable logs (logs are redacted and bounded to home/workspace).
    attempts_manifest: list[dict[str, Any]] = []
    log_files: dict[str, bytes] = {}
    log_entries: list[dict[str, Any]] = []
    log_bundle_by_source: dict[Path, str] = {}
    for node_run in raw_node_runs:
        node_run_id = int(node_run["node_run_id"])
        node_name = str(node_run["node_name"])
        for attempt in ledger.list_attempts(node_run_id):
            attempt_redacted = redact_value(attempt, secret_list)
            if not isinstance(attempt_redacted, dict):  # pragma: no cover - defensive
                attempt_redacted = dict(attempt)
            attempt_redacted["log_bundle_path"] = None
            raw_log = attempt.get("log_path")
            if include_logs and raw_log:
                resolved_log = _safe_log_path(raw_log, ledger, ws)
                if resolved_log is not None:
                    cached = log_bundle_by_source.get(resolved_log)
                    if cached is not None:
                        attempt_redacted["log_bundle_path"] = cached
                    else:
                        try:
                            raw_text = resolved_log.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            raw_text = None
                        if raw_text is not None:
                            log_data = redact_text(raw_text, secret_list).encode("utf-8")
                            relative = (
                                f"logs/{_safe_slug(node_name)}/attempt-{attempt['attempt']}.log"
                            )
                            if relative in log_files:
                                relative = (
                                    f"logs/{_safe_slug(node_name)}/"
                                    f"attempt-{attempt['attempt']}-{attempt['attempt_id']}.log"
                                )
                            log_files[relative] = log_data
                            log_bundle_by_source[resolved_log] = relative
                            attempt_redacted["log_bundle_path"] = relative
                            log_entries.append(
                                {
                                    "node_run_id": node_run_id,
                                    "node_name": redact_text(node_name, secret_list),
                                    "attempt_id": int(attempt["attempt_id"]),
                                    "attempt": int(attempt["attempt"]),
                                    "source_path": str(resolved_log),
                                    "bundle_path": relative,
                                    "sha256": sha256_bytes(log_data),
                                    "size": len(log_data),
                                }
                            )
            attempts_manifest.append(attempt_redacted)

    events_manifest = [
        redact_value(event, secret_list) for event in ledger.list_events(run_id, limit=None)
    ]
    usage_rows_raw = ledger.list_usage(run_id)
    usage_rows_manifest = [_redact_usage_row(row, secret_list) for row in usage_rows_raw]
    usage_totals = ledger.sum_usage(run_id)

    detail_map = {
        (int(detail["node_run_id"]), str(detail["output"])): detail
        for detail in verification["details"]
    }
    outputs_manifest: list[dict[str, Any]] = []
    artifact_sources: dict[str, tuple[Path, str, int]] = {}
    artifact_files: list[dict[str, Any]] = []
    included_cas_hashes: set[str] = set()
    for node_run in raw_node_runs:
        node_run_id = int(node_run["node_run_id"])
        node_name = str(node_run["node_name"])
        for output in ledger.list_outputs(node_run_id):
            name = str(output["name"])
            detail = detail_map.get((node_run_id, name))
            storage = str(output.get("storage") or "cas")
            sha = str(output.get("sha256") or "")
            try:
                size = int(output.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            bundle_path: str | None = None
            if (
                include_cas_artifacts
                and storage == "cas"
                and detail is not None
                and detail.get("ok")
            ):
                if sha not in included_cas_hashes:
                    try:
                        source = store.blob_path(sha)
                    except ValueError:
                        source = None
                    if source is not None:
                        relative = f"artifacts/{sha}"
                        artifact_sources[relative] = (source, sha, size)
                        artifact_files.append({"path": relative, "sha256": sha, "size": size})
                        included_cas_hashes.add(sha)
                if sha in included_cas_hashes:
                    bundle_path = f"artifacts/{sha}"

            raw_meta = output.get("meta")
            meta = raw_meta if isinstance(raw_meta, Mapping) else {}
            reason = detail.get("reason") if detail is not None else None
            logical_name = output.get("logical_name")
            relative_path = output.get("relative_path")
            outputs_manifest.append(
                {
                    "node_run_id": node_run_id,
                    "node_name": redact_text(node_name, secret_list),
                    "name": name,
                    "artifact_id": output.get("artifact_id"),
                    "logical_name": (
                        redact_text(str(logical_name), secret_list)
                        if logical_name is not None
                        else None
                    ),
                    "storage": storage,
                    "path": detail.get("path") if detail is not None else None,
                    "relative_path": (
                        redact_text(str(relative_path), secret_list)
                        if relative_path not in (None, "")
                        else None
                    ),
                    "sha256": sha,
                    "size": output.get("size"),
                    "media_type": output.get("media_type"),
                    "meta": redact_value(meta, secret_list),
                    "verified": bool(detail.get("ok")) if detail is not None else False,
                    "verification_status": (
                        str(detail.get("status")) if detail is not None else "unverified"
                    ),
                    "verification_reason": (
                        redact_text(str(reason), secret_list)
                        if reason not in (None, "")
                        else None
                    ),
                    "bundle_path": bundle_path,
                }
            )
    outputs_manifest.sort(key=lambda item: (int(item["node_run_id"]), str(item["name"])))
    artifact_files.sort(key=lambda item: str(item["path"]))

    readme_bytes = _render_readme(
        run_id,
        redacted_run,
        outputs_manifest,
        usage_totals,
        verification,
        exported_at,
    ).encode("utf-8")
    payload_files: dict[str, bytes] = {"README.md": readme_bytes}
    payload_files.update(log_files)

    files_list = [
        {"path": relative, "sha256": sha256_bytes(data), "size": len(data)}
        for relative, data in sorted(payload_files.items())
    ]
    files_list.extend(artifact_files)
    files_list.sort(key=lambda item: str(item["path"]))

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "exported_at": exported_at,
        "run_id": run_id,
        "run": redacted_run,
        "node_runs": node_runs_manifest,
        "attempts": attempts_manifest,
        "events": events_manifest,
        "usage": {
            "totals": usage_totals,
            "rows": usage_rows_manifest,
        },
        "outputs": outputs_manifest,
        "artifact_files": artifact_files,
        "logs": log_entries,
        "files": files_list,
        "verification": {
            "ok": verification["ok"],
            "checked": verification["checked"],
            "missing": verification["missing"],
            "corrupt": verification["corrupt"],
            "reference_missing": verification["reference_missing"],
            "reference_corrupt": verification["reference_corrupt"],
        },
    }
    manifest_bytes = _manifest_bytes(manifest)
    manifest_sha = sha256_bytes(manifest_bytes)

    metadata_files = dict(payload_files)
    metadata_files["manifest.json"] = manifest_bytes
    archive_sha: str | None
    if bundle_format == "zip":
        archive_sha = _write_zip_bundle(target, metadata_files, artifact_sources)
    else:
        _write_directory_bundle(target, metadata_files, artifact_sources)
        archive_sha = None

    written_files = list(files_list)
    written_files.append(
        {"path": "manifest.json", "sha256": manifest_sha, "size": len(manifest_bytes)}
    )
    written_files.sort(key=lambda item: str(item["path"]))
    return {
        "ok": True,
        "run_id": run_id,
        "format": bundle_format,
        "path": str(target),
        "manifest_sha256": manifest_sha,
        "archive_sha256": archive_sha,
        "outputs_checked": verification["checked"],
        "artifacts_included": len(artifact_files),
        "logs_included": len(log_entries),
        "files": written_files,
        "verification": verification,
    }
