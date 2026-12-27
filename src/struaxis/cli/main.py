"""struaxis CLI.

Commands: plan, validate, run, resume, status, logs, graph, explain, export,
gc, costs, clean, doctor, init, plugins, completion, instances and runpod.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import struaxis
import struaxis.plugins as plugins
from struaxis.artifacts.refs import ArtifactRef
from struaxis.artifacts.store import ArtifactStore
from struaxis.cli.completion import completion_script
from struaxis.config import ConfigError, load_config, parse_inputs
from struaxis.core.errors import StruaxisError
from struaxis.core.pipeline import Pipeline
from struaxis.costs import cost_report
from struaxis.ledger.store import Ledger
from struaxis.redaction import redact_text
from struaxis.runtime.engine import Engine
from struaxis.runtime.provenance import (
    ProvenanceError,
    export_run_bundle,
    garbage_collect,
)


class CliError(Exception):
    """User-facing CLI failure (reported without a traceback)."""


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._-")
    return slug or "node"


def _add_common(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--home", default=default, help="Struaxis home directory (ledger/CAS/work/logs).")
    parser.add_argument("--workspace", default=default, help="Workspace root for relative paths.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="struaxis",
        description="Local-first, adapter-driven DAG runtime for AI data and training workflows.",
    )
    parser.add_argument("--version", action="version", version=f"struaxis {struaxis.__version__}")
    _add_common(parser, suppress=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, suppress=True)

    def add_config_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", help="TOML/JSON pipeline config file.")
        sub.add_argument(
            "--pipeline",
            help="Pipeline factory as module:callable (overrides [pipeline].factory in config).",
        )
        sub.add_argument(
            "--input",
            action="append",
            default=[],
            metavar="NAME=VALUE",
            help="Pipeline input override (repeatable; use @path for relative paths, :=json for JSON).",
        )

    plan = subparsers.add_parser("plan", parents=[common], help="Validate and show the execution DAG.")
    add_config_options(plan)

    validate = subparsers.add_parser(
        "validate", parents=[common], help="Validate a pipeline and print the plan JSON."
    )
    add_config_options(validate)

    run = subparsers.add_parser("run", parents=[common], help="Execute a pipeline DAG.")
    add_config_options(run)
    run.add_argument("--run-id", default=None, help="Explicit run identifier.")
    run.add_argument("--force", action="store_true", help="Bypass cache lookup for every node.")
    run.add_argument(
        "--force-node", action="append", default=[], metavar="NAME", help="Bypass cache for one node."
    )
    run.add_argument("--no-cache", action="store_true", help="Disable cache lookup (still records outputs).")
    run.add_argument("--max-parallel", type=int, default=None, help="Override DAG parallelism.")
    run.add_argument(
        "--no-fail-fast",
        action="store_true",
        help="Continue independent nodes after a failure and cancel only its dependents.",
    )
    run.add_argument(
        "--only",
        dest="only_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Run only the named node(s) (repeatable; mutually exclusive with --from/--to).",
    )
    run.add_argument(
        "--from",
        dest="from_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Run the named node(s) and all descendants (repeatable; mutually exclusive with --only/--to).",
    )
    run.add_argument(
        "--to",
        dest="to_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Run the named node(s) and all ancestors (repeatable; mutually exclusive with --only/--from).",
    )

    explain = subparsers.add_parser(
        "explain", parents=[common], help="Explain a node's cache key and dependencies without running it."
    )
    add_config_options(explain)
    explain.add_argument("--node", required=True, metavar="NAME", help="Node name to explain.")

    status = subparsers.add_parser("status", parents=[common], help="Show one run or recent runs.")
    status.add_argument("run_id", nargs="?", default=None)
    status.add_argument("--limit", type=int, default=50)

    resume = subparsers.add_parser("resume", parents=[common], help="Resume a run, skipping valid completed nodes.")
    resume.add_argument("run_id")
    add_config_options(resume)
    resume.add_argument("--force-node", action="append", default=[], metavar="NAME")
    resume.add_argument("--no-cache", action="store_true")
    resume.add_argument("--max-parallel", type=int, default=None)
    resume.add_argument("--no-fail-fast", action="store_true")
    resume.add_argument(
        "--only",
        dest="only_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Resume only the named node(s) (repeatable; mutually exclusive with --from/--to/--failed).",
    )
    resume.add_argument(
        "--from",
        dest="from_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Resume the named node(s) and all descendants (repeatable; mutually exclusive with --only/--to/--failed).",
    )
    resume.add_argument(
        "--to",
        dest="to_nodes",
        action="append",
        default=[],
        metavar="NAME",
        help="Resume the named node(s) and all ancestors (repeatable; mutually exclusive with --only/--from/--failed).",
    )
    resume.add_argument(
        "--failed",
        "--retry-failed",
        dest="retry_failed",
        action="store_true",
        help="Retry failed/cancelled/pending nodes and their non-succeeded descendants.",
    )

    logs = subparsers.add_parser("logs", parents=[common], help="Print node attempt logs for a run.")
    logs.add_argument("run_id")
    logs.add_argument("--node", default=None)

    export = subparsers.add_parser(
        "export", parents=[common], help="Export a portable run bundle as a directory or zip archive."
    )
    export.add_argument("run_id")
    export.add_argument(
        "--out", required=True, metavar="PATH", help="Destination directory or .zip archive."
    )
    export.add_argument(
        "--no-cas-artifacts", action="store_true", help="Do not include CAS artifact bytes in the bundle."
    )
    export.add_argument("--no-logs", action="store_true", help="Do not include attempt logs in the bundle.")
    export.add_argument(
        "--no-verify", action="store_true", help="Skip pre-export artifact verification."
    )
    export.add_argument(
        "--config", help="Optional config file used to read run.secrets_env for redaction."
    )

    gc = subparsers.add_parser(
        "gc", parents=[common], help="Garbage-collect unreferenced artifact rows and CAS blobs."
    )
    gc.add_argument(
        "--dry-run", action="store_true", help="Report what would be deleted without changing anything."
    )

    costs = subparsers.add_parser("costs", parents=[common], help="Report token and cost usage from the ledger.")
    costs.add_argument("--run-id", default=None, help="Limit usage and lease reporting to one run.")

    clean = subparsers.add_parser(
        "clean",
        parents=[common],
        help="Remove work/log files, garbage-collect CAS or delete one run.",
    )
    clean.add_argument("--work", action="store_true", help="Remove the work directory (CAS is kept).")
    clean.add_argument("--logs", action="store_true", help="Remove the logs directory.")
    clean.add_argument(
        "--cas",
        action="store_true",
        help="Garbage-collect unreferenced artifact rows and CAS blobs.",
    )
    clean.add_argument("--run", dest="delete_run_id", default=None, metavar="RUN_ID")
    clean.add_argument("--yes", action="store_true", help="Confirm destructive cleanup.")

    graph = subparsers.add_parser("graph", parents=[common], help="Export the pipeline DAG.")
    add_config_options(graph)
    graph.add_argument("--format", choices=["mermaid", "dot", "json"], default="mermaid")

    doctor = subparsers.add_parser("doctor", parents=[common], help="Check local runtime health.")
    doctor.add_argument("--json", action="store_true", help="Accepted for compatibility (JSON is default).")

    init = subparsers.add_parser(
        "init", parents=[common], help="Create a minimal working Struaxis project."
    )
    init.add_argument(
        "directory", nargs="?", default=".", help="Project directory (default: current directory)."
    )
    init.add_argument("--name", default="hello", help="Pipeline name for the generated project.")
    init.add_argument(
        "--force", action="store_true", help="Overwrite existing generated files."
    )

    plugins_cmd = subparsers.add_parser(
        "plugins", parents=[common], help="List discovered plugin entry points."
    )
    plugins_cmd.add_argument(
        "--json", action="store_true", help="Accepted for compatibility (JSON is default)."
    )

    completion = subparsers.add_parser(
        "completion", parents=[common], help="Print a shell completion script."
    )
    completion.add_argument(
        "--shell",
        required=True,
        choices=["bash", "zsh", "fish", "powershell"],
        help="Target shell for the completion script.",
    )

    instances = subparsers.add_parser("instances", parents=[common], help="Vast.ai instance lifecycle helpers.")
    inst_sub = instances.add_subparsers(dest="instances_command", required=True)
    inst_sub.add_parser("credit", help="Show Vast.ai credit.")
    inst_sub.add_parser("list", help="List Vast.ai instances.")
    for name in ("start", "stop"):
        sub = inst_sub.add_parser(name)
        sub.add_argument("instance_id", type=int)
        if name == "start":
            sub.add_argument("--min-credit", type=float, default=5.0)
            sub.add_argument("--max-hourly", type=float, default=2.0)
            sub.add_argument("--max-runtime-hours", type=float, default=6.0)
            sub.add_argument("--max-total", type=float, default=None)

    runpod = subparsers.add_parser("runpod", parents=[common], help="Runpod v2 pod lifecycle helpers.")
    runpod_sub = runpod.add_subparsers(dest="runpod_command", required=True)
    runpod_sub.add_parser("balance", help="Show Runpod account balance and billing mode.")
    runpod_sub.add_parser("list", help="List Runpod pods.")
    rp_start = runpod_sub.add_parser("start", help="Start a Runpod pod after guard preflight.")
    rp_start.add_argument("pod_id")
    rp_start.add_argument("--min-balance", type=float, default=5.0)
    rp_start.add_argument("--max-hourly", type=float, default=2.0)
    rp_start.add_argument("--max-runtime-hours", type=float, default=6.0)
    rp_start.add_argument("--max-total", type=float, default=None)
    rp_start.add_argument(
        "--require-postpaid-balance",
        action="store_true",
        help="Apply the minimum balance check to POSTPAID accounts too.",
    )
    rp_start.add_argument(
        "--allow-postpaid-low-balance",
        action="store_true",
        help="Allow POSTPAID accounts below the minimum balance (default).",
    )
    rp_stop = runpod_sub.add_parser("stop", help="Stop a Runpod pod.")
    rp_stop.add_argument("pod_id")
    rp_terminate = runpod_sub.add_parser(
        "terminate", help="Permanently terminate a Runpod pod (requires --yes)."
    )
    rp_terminate.add_argument("pod_id")
    rp_terminate.add_argument("--yes", action="store_true", help="Confirm destructive termination.")
    return parser


def _resolve_workspace(args: argparse.Namespace, data: Mapping[str, Any]) -> Path:
    raw = getattr(args, "workspace", None) or data.get("run", {}).get("workspace") or os.getcwd()
    return Path(str(raw)).expanduser().resolve()


def _resolve_home(args: argparse.Namespace, data: Mapping[str, Any], workspace: Path) -> Path:
    raw = getattr(args, "home", None) or data.get("run", {}).get("home") or ".struaxis"
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = workspace / path
    return path.resolve()


def _secret_values(config: Mapping[str, Any]) -> tuple[str, ...]:
    run_cfg = config.get("run", {}) if isinstance(config.get("run"), Mapping) else {}
    names = run_cfg.get("secrets_env", []) if isinstance(run_cfg, Mapping) else []
    if isinstance(names, str):
        names = [names]
    values: list[str] = []
    if isinstance(names, Sequence):
        for name in names:
            value = os.environ.get(str(name), "")
            if value:
                values.append(value)
    return tuple(values)


def _load_config_data(args: argparse.Namespace) -> tuple[dict[str, Any], Path | None]:
    path = getattr(args, "config", None)
    if not path:
        return {}, None
    config_path = Path(str(path)).expanduser().resolve()
    data = load_config(config_path)
    return data, config_path


def _import_factory(spec: str, search_paths: Sequence[Path]) -> Any:
    for path in search_paths:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    raw_spec = str(spec).strip()
    if not raw_spec:
        raise CliError("pipeline factory must be module:callable or a plugin name")
    if ":" not in raw_spec:
        try:
            factory = plugins.load_pipeline_factory(raw_spec)
        except Exception as exc:  # noqa: BLE001 - sanitized CLI error
            raise CliError(
                f"could not load pipeline plugin {raw_spec!r}: {type(exc).__name__}: {exc}"
            ) from exc
        if not callable(factory):
            raise CliError(f"pipeline plugin factory is not callable: {raw_spec!r}")
        return factory
    module_name, attr_path = raw_spec.split(":", 1)
    if not module_name or not attr_path:
        raise CliError(f"pipeline factory must be module:callable, got {spec!r}")
    try:
        module = importlib.import_module(module_name)
        factory = module
        for part in attr_path.split("."):
            factory = getattr(factory, part)
    except Exception as exc:  # noqa: BLE001 - sanitized CLI error
        raise CliError(f"could not load pipeline factory {spec!r}: {type(exc).__name__}: {exc}") from exc
    if not callable(factory):
        raise CliError(f"pipeline factory is not callable: {spec!r}")
    return factory


def _call_factory(factory: Any, pipeline_config: Mapping[str, Any]) -> Pipeline:
    try:
        signature = inspect.signature(factory)
        positional = [
            p
            for p in signature.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]
        result = factory() if not positional else factory(dict(pipeline_config))
    except Exception as exc:  # noqa: BLE001 - sanitized CLI error
        raise CliError(f"pipeline factory failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(result, Pipeline):
        raise CliError(
            f"pipeline factory must return a Pipeline, got {type(result).__name__}"
        )
    return result


def _load_pipeline_context(
    args: argparse.Namespace,
) -> tuple[Pipeline, dict[str, Any], Path, Path, dict[str, Any], dict[str, Any]]:
    data, config_path = _load_config_data(args)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    pipeline_cfg = data.get("pipeline", {}) if isinstance(data.get("pipeline"), Mapping) else {}
    factory_spec = getattr(args, "pipeline", None) or pipeline_cfg.get("factory")
    if not factory_spec:
        raise CliError("no pipeline factory: pass --config with [pipeline].factory or --pipeline module:callable")
    pipeline_config = pipeline_cfg.get("config", {}) if isinstance(pipeline_cfg, Mapping) else {}
    if pipeline_config is None:
        pipeline_config = {}
    if not isinstance(pipeline_config, Mapping):
        raise CliError("[pipeline].config must be a table/mapping")
    base_inputs = data.get("inputs", {})
    if base_inputs is None:
        base_inputs = {}
    if not isinstance(base_inputs, Mapping):
        raise CliError("[inputs] must be a table/mapping")
    try:
        inputs = parse_inputs(list(getattr(args, "input", []) or []), base=base_inputs, base_dir=workspace)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    search_paths = [workspace]
    if config_path is not None:
        search_paths.append(config_path.parent)
    factory = _import_factory(str(factory_spec), search_paths)
    pipeline = _call_factory(factory, pipeline_config)
    return pipeline, data, workspace, home, inputs, dict(pipeline_config)


def _engine(
    home: Path,
    workspace: Path,
    data: Mapping[str, Any],
) -> Engine:
    executors: dict[str, Any] = {}
    try:
        executors.update(plugins.discover_executors())
    except StruaxisError as exc:
        raise CliError(f"could not load executor plugins: {exc}") from exc
    return Engine(
        home=home,
        workspace=workspace,
        secrets=_secret_values(data),
        executors=executors,
    )


def _selection_kwargs(args: argparse.Namespace, *, resume: bool) -> dict[str, Any]:
    only_nodes = list(getattr(args, "only_nodes", []) or [])
    from_nodes = list(getattr(args, "from_nodes", []) or [])
    to_nodes = list(getattr(args, "to_nodes", []) or [])
    retry_failed = bool(getattr(args, "retry_failed", False))
    active = [
        label
        for label, present in (
            ("--only", bool(only_nodes)),
            ("--from", bool(from_nodes)),
            ("--to", bool(to_nodes)),
            ("--failed/--retry-failed", retry_failed),
        )
        if present
    ]
    if len(active) > 1:
        raise CliError("selection options are mutually exclusive: " + ", ".join(active))
    if retry_failed and not resume:
        raise CliError("--failed/--retry-failed is only valid with resume")
    return {
        "only_nodes": only_nodes,
        "from_nodes": from_nodes,
        "to_nodes": to_nodes,
        "retry_failed": retry_failed,
    }


def _ref_payload(ref: ArtifactRef) -> dict[str, Any]:
    return ref.to_dict()


def _result_payload(result: Any) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "status": result.status,
        "ok": result.ok,
        "node_states": dict(result.node_states),
        "errors": dict(result.errors),
        "cached_nodes": list(result.cached_nodes),
        "resumed_nodes": list(result.resumed_nodes),
        "outputs": {
            node: {name: _ref_payload(ref) for name, ref in outputs.items()}
            for node, outputs in result.outputs.items()
        },
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, ArtifactRef):
        return value.to_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=_json_default))


def _public_billing_mode(value: object) -> str | None:
    """Return an allowlisted billing mode label for display."""

    normalized = value.strip().upper() if isinstance(value, str) else ""
    if normalized == "PREPAID":
        return "PREPAID"
    if normalized == "POSTPAID":
        return "POSTPAID"
    return None


def _fail_fast_setting(args: argparse.Namespace, data: Mapping[str, Any]) -> bool | None:
    if getattr(args, "no_fail_fast", False):
        return False
    run_cfg = data.get("run")
    if isinstance(run_cfg, Mapping) and "fail_fast" in run_cfg:
        return bool(run_cfg["fail_fast"])
    return None


def _max_parallel_setting(args: argparse.Namespace, data: Mapping[str, Any]) -> int | None:
    value = getattr(args, "max_parallel", None)
    if value is None:
        run_cfg = data.get("run")
        if isinstance(run_cfg, Mapping):
            value = run_cfg.get("max_parallel")
    return int(value) if value is not None else None


def _cmd_plan(args: argparse.Namespace) -> int:
    pipeline, _, _, _, inputs, pipeline_config = _load_pipeline_context(args)
    pipeline.validate()
    payload = {
        "name": pipeline.name,
        "version": str(pipeline.version),
        "order": list(pipeline.topological_order()),
        "bindings": dict(pipeline.bindings),
        "inputs": inputs,
        "config": pipeline_config,
        "max_parallel": int(pipeline.max_parallel),
        "fail_fast": bool(pipeline.fail_fast),
        "nodes": [
            {
                "name": node.name,
                "version": str(node.version),
                "executor": str(node.executor),
                "inputs": {
                    k: getattr(getattr(v, "kind", None), "value", str(getattr(v, "kind", v)))
                    for k, v in node.inputs.items()
                },
                "outputs": {
                    k: getattr(getattr(v, "kind", None), "value", str(getattr(v, "kind", v)))
                    for k, v in node.outputs.items()
                },
                "resources": list(node.resources),
                "config_keys": list(node.config_keys),
                "cache": bool(node.cache),
            }
            for node in _ordered_nodes(pipeline)
        ],
    }
    _print_json(payload)
    return 0


def _ordered_nodes(pipeline: Pipeline) -> list[Any]:
    raw = pipeline.nodes
    by_name = dict(raw) if isinstance(raw, Mapping) else {node.name: node for node in raw}
    return [by_name[name] for name in pipeline.topological_order()]


def _cmd_run(args: argparse.Namespace) -> int:
    selection = _selection_kwargs(args, resume=False)
    pipeline, data, workspace, home, inputs, _ = _load_pipeline_context(args)
    engine = _engine(home, workspace, data)
    try:
        result = engine.run(
            pipeline,
            inputs=inputs,
            run_id=getattr(args, "run_id", None),
            force=bool(getattr(args, "force", False)),
            force_nodes=list(getattr(args, "force_node", []) or []),
            no_cache=bool(getattr(args, "no_cache", False)),
            max_parallel=_max_parallel_setting(args, data),
            fail_fast=_fail_fast_setting(args, data),
            only_nodes=selection["only_nodes"],
            from_nodes=selection["from_nodes"],
            to_nodes=selection["to_nodes"],
            retry_failed=selection["retry_failed"],
        )
    finally:
        engine.close()
    _print_json(_result_payload(result))
    return 0 if result.ok else 1


def _cmd_status(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    engine = Engine(home=home, workspace=workspace)
    try:
        if args.run_id:
            try:
                payload = engine.status(args.run_id)
            except KeyError as exc:
                raise CliError(f"run not found: {args.run_id}") from exc
            enriched_nodes = []
            for node_row in payload["nodes"]:
                item = dict(node_row)
                item["outputs"] = engine.ledger.list_outputs(int(node_row["node_run_id"]))
                enriched_nodes.append(item)
            payload["nodes"] = enriched_nodes
        else:
            runs = engine.ledger.list_runs(limit=int(getattr(args, "limit", 50)))
            payload = {"runs": runs}
    finally:
        engine.close()
    _print_json(payload)
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    selection = _selection_kwargs(args, resume=True)
    pipeline, data, workspace, home, inputs, _ = _load_pipeline_context(args)
    engine = _engine(home, workspace, data)
    try:
        result = engine.resume(
            args.run_id,
            pipeline,
            inputs=inputs,
            force_nodes=list(getattr(args, "force_node", []) or []),
            no_cache=bool(getattr(args, "no_cache", False)),
            max_parallel=_max_parallel_setting(args, data),
            fail_fast=_fail_fast_setting(args, data),
            only_nodes=selection["only_nodes"],
            from_nodes=selection["from_nodes"],
            to_nodes=selection["to_nodes"],
            retry_failed=selection["retry_failed"],
        )
    except KeyError as exc:
        raise CliError(f"run not found: {args.run_id}") from exc
    finally:
        engine.close()
    _print_json(_result_payload(result))
    return 0 if result.ok else 1


def _cmd_logs(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    home = _resolve_home(args, data, _resolve_workspace(args, data))
    logs_dir = home / "logs" / str(args.run_id)
    if args.node:
        files = [logs_dir / f"{_safe_slug(args.node)}.log"]
    else:
        files = sorted(logs_dir.glob("*.log")) if logs_dir.is_dir() else []
    existing = [p for p in files if p.is_file()]
    if not existing:
        raise CliError(f"no logs found for run {args.run_id}" + (f" node {args.node}" if args.node else ""))
    for index, path in enumerate(existing):
        if len(existing) > 1:
            if index:
                print()
            print(f"==> {path.stem} <==")
        text = path.read_text(encoding="utf-8", errors="replace")
        if text:
            print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    clean_cas = bool(getattr(args, "cas", False))
    if not (args.work or args.logs or clean_cas or args.delete_run_id):
        raise CliError("clean requires at least one of --work, --logs, --cas or --run RUN_ID")
    if not args.yes:
        raise CliError("clean is destructive: pass --yes to confirm")
    removed: dict[str, Any] = {}
    if args.work:
        target = home / "work"
        if target.exists():
            shutil.rmtree(target)
        removed["work"] = str(target)
    if args.logs:
        target = home / "logs"
        if target.exists():
            shutil.rmtree(target)
        removed["logs"] = str(target)
    if args.delete_run_id or clean_cas:
        ledger = Ledger(home / "ledger.sqlite3")
        try:
            if args.delete_run_id:
                if hasattr(ledger, "delete_run"):
                    deleted = bool(ledger.delete_run(args.delete_run_id))
                else:
                    raise CliError("installed ledger does not support deleting runs")
                if not deleted:
                    raise CliError(f"run not found: {args.delete_run_id}")
                removed["run"] = args.delete_run_id
            if clean_cas:
                artifacts = ArtifactStore(home / "artifacts", workspace=workspace)
                removed["cas"] = garbage_collect(ledger, artifacts, dry_run=False)
        finally:
            ledger.close()
    _print_json({"cleaned": removed})
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    pipeline, *_ = _load_pipeline_context(args)
    pipeline.validate()
    fmt = str(args.format)
    graph = pipeline.graph
    if fmt == "mermaid":
        print(graph.to_mermaid())
    elif fmt == "dot":
        print(graph.to_dot())
    else:
        edges: list[dict[str, str]] = []
        for node in _ordered_nodes(pipeline):
            for input_name in node.inputs:
                source = pipeline.bindings.get(f"{node.name}.{input_name}")
                if source:
                    edges.append({"from": str(source), "to": f"{node.name}.{input_name}"})
        _print_json({"name": pipeline.name, "order": list(pipeline.topological_order()), "edges": edges})
    return 0


def _lease_diagnostics(ledger: Ledger) -> dict[str, Any]:
    from struaxis.adapters.lifecycle import LeaseRecord, lease_is_active, parse_timestamp

    try:
        rows = ledger.list_leases()
    except Exception:
        rows = []
    now_epoch = time.time()
    active_items: list[dict[str, Any]] = []
    expired_items: list[dict[str, Any]] = []
    released_count = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            record = LeaseRecord.from_ledger(row)
        except Exception:
            continue
        if not lease_is_active(record):
            released_count += 1
            continue
        expires_raw: Any = record.expires_at or record.metadata.get("expires_at")
        expired = False
        if expires_raw is not None:
            try:
                expired = parse_timestamp(expires_raw) <= now_epoch
            except (TypeError, ValueError):
                expired = False
        item = {
            "lease_id": redact_text(record.lease_id),
            "provider": redact_text(record.provider),
            "instance_id": (
                redact_text(record.instance_id) if record.instance_id is not None else None
            ),
            "status": redact_text(record.status),
            "hourly_cost": record.hourly_cost,
            "expires_at": str(expires_raw) if expires_raw is not None else None,
            "heartbeat_at": record.heartbeat_at,
            "expired": expired,
        }
        active_items.append(item)
        if expired:
            expired_items.append(item)
    active_ids = [item["lease_id"] for item in active_items]
    expired_ids = [item["lease_id"] for item in expired_items]
    return {
        "total": len(rows),
        "total_count": len(rows),
        "active": len(active_items),
        "active_count": len(active_items),
        "released": released_count,
        "expired_active": len(expired_items),
        "expired_active_count": len(expired_items),
        "expired": len(expired_items),
        "expired_count": len(expired_items),
        "active_unexpired": len(active_items) - len(expired_items),
        "active_lease_ids": active_ids,
        "active_ids": active_ids,
        "expired_active_lease_ids": expired_ids,
        "expired_active_ids": expired_ids,
        "active_leases": active_items,
        "expired_active_leases": expired_items,
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    home.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(home / "ledger.sqlite3")
    try:
        schema_version = getattr(ledger, "schema_version", None)
        if callable(schema_version):
            schema_version = schema_version()
        integrity = bool(ledger.check_integrity()) if hasattr(ledger, "check_integrity") else True
        run_count = len(ledger.list_runs(limit=100000))
        lease_diagnostics = _lease_diagnostics(ledger)
    finally:
        ledger.close()
    payload = {
        "struaxis_version": struaxis.__version__,
        "python": sys.version.split()[0],
        "home": str(home),
        "workspace": str(workspace),
        "ledger_path": str(home / "ledger.sqlite3"),
        "schema_version": schema_version,
        "ledger_integrity": integrity,
        "run_count": run_count,
        "artifacts_dir": str(home / "artifacts"),
        "httpx_available": importlib.util.find_spec("httpx") is not None,
        "leases": lease_diagnostics,
    }
    _print_json(payload)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    return _cmd_plan(args)


def _cmd_explain(args: argparse.Namespace) -> int:
    pipeline, data, workspace, home, inputs, _ = _load_pipeline_context(args)
    engine = _engine(home, workspace, data)
    try:
        info = engine.explain(pipeline, str(args.node), inputs=inputs)
    finally:
        engine.close()
    _print_json(info)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    out_path = Path(str(args.out)).expanduser()
    if not out_path.is_absolute():
        out_path = workspace / out_path
    out_path = out_path.resolve()
    ledger = Ledger(home / "ledger.sqlite3")
    try:
        artifacts = ArtifactStore(home / "artifacts", workspace=workspace)
        try:
            report = export_run_bundle(
                ledger,
                workspace,
                str(args.run_id),
                out_path,
                include_cas_artifacts=not bool(getattr(args, "no_cas_artifacts", False)),
                verify=not bool(getattr(args, "no_verify", False)),
                include_logs=not bool(getattr(args, "no_logs", False)),
                secrets=_secret_values(data),
                artifacts=artifacts,
            )
        except ProvenanceError as exc:
            raise CliError(str(exc)) from exc
    finally:
        ledger.close()
    _print_json(report)
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    ledger = Ledger(home / "ledger.sqlite3")
    try:
        artifacts = ArtifactStore(home / "artifacts", workspace=workspace)
        report = garbage_collect(ledger, artifacts, dry_run=bool(getattr(args, "dry_run", False)))
    finally:
        ledger.close()
    _print_json(report)
    return 0


def _cmd_costs(args: argparse.Namespace) -> int:
    data, _ = _load_config_data(args) if getattr(args, "config", None) else ({}, None)
    workspace = _resolve_workspace(args, data)
    home = _resolve_home(args, data, workspace)
    ledger = Ledger(home / "ledger.sqlite3")
    try:
        report = cost_report(ledger, run_id=getattr(args, "run_id", None))
    finally:
        ledger.close()
    _print_json(report)
    return 0


def _init_pipeline_source(name: str) -> str:
    name_literal = json.dumps(name, ensure_ascii=False)
    return f'''"""Struaxis pipeline generated by `struaxis init`.

Run it with:
    struaxis plan --config struaxis.toml
    struaxis run --config struaxis.toml
"""

from __future__ import annotations

from struaxis import JSON, Pipeline, node


@node(name="hello", outputs={{"message": JSON}})
def hello(ctx, inputs, config):
    greeting = config.get("greeting", "Hello")
    return {{"message": {{"text": f"{{greeting}}, Struaxis!"}}}}


def build_pipeline(config):
    return Pipeline(
        name={name_literal},
        version="1",
        nodes=[hello],
        config=dict(config),
    )
'''


def _init_config_source() -> str:
    return """# Struaxis project configuration generated by `struaxis init`.
[pipeline]
factory = "pipeline:build_pipeline"

[pipeline.config]
greeting = "Hello"
"""


def _cmd_init(args: argparse.Namespace) -> int:
    directory = Path(str(getattr(args, "directory", ".") or ".")).expanduser()
    name = str(getattr(args, "name", "hello") or "").strip()
    if not name:
        raise CliError("--name must be a non-empty pipeline name")
    if directory.exists() and not directory.is_dir():
        raise CliError(f"init target is not a directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory.resolve()
    pipeline_path = target / "pipeline.py"
    config_path = target / "struaxis.toml"
    generated = (pipeline_path, config_path)
    for path in generated:
        if path.is_dir():
            raise CliError(f"cannot write generated file over a directory: {path}")
    existing = [path for path in generated if path.exists()]
    if existing and not bool(getattr(args, "force", False)):
        names = ", ".join(str(path) for path in existing)
        raise CliError(f"refusing to overwrite existing file(s): {names}; pass --force to overwrite")
    pipeline_path.write_text(_init_pipeline_source(name), encoding="utf-8")
    config_path.write_text(_init_config_source(), encoding="utf-8")
    created_files = [str(pipeline_path), str(config_path)]
    payload = {
        "name": name,
        "directory": str(target),
        "pipeline": str(pipeline_path),
        "config": str(config_path),
        "files": created_files,
        "created": created_files,
        "overwritten": [path.name for path in existing],
    }
    _print_json(payload)
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    groups = plugins.list_plugins()
    payload: dict[str, Any] = {"groups": groups, "count": sum(len(rows) for rows in groups.values())}
    payload.update(groups)
    _print_json(payload)
    return 0


def _cmd_completion(args: argparse.Namespace) -> int:
    script = completion_script(str(args.shell))
    sys.stdout.write(script)
    return 0


def _cmd_instances(args: argparse.Namespace) -> int:
    from struaxis.adapters.vast import BudgetPolicy, VastClient, VastCreditGuard

    client = VastClient()
    try:
        command = args.instances_command
        if command == "credit":
            account = client.account()
            _print_json({"credit": account.credit, "balance": account.balance})
            return 0
        if command == "list":
            rows = []
            for inst in client.list_instances():
                rows.append(
                    {
                        "id": inst.id,
                        "status": inst.status,
                        "gpu_name": inst.gpu_name,
                        "hourly_cost": inst.hourly_cost,
                        "ssh_host": inst.ssh_host,
                        "ssh_port": inst.ssh_port,
                    }
                )
            _print_json({"instances": rows})
            return 0
        if command == "start":
            policy = BudgetPolicy(
                min_credit_usd=float(args.min_credit),
                max_hourly_usd=float(args.max_hourly),
                max_runtime_hours=float(args.max_runtime_hours),
                max_total_usd=args.max_total,
            )
            guard = VastCreditGuard(client, policy)
            decision = guard.safe_start(int(args.instance_id))
            _print_json(
                {
                    "allowed": decision.allowed,
                    "reasons": list(decision.reasons),
                    "credit_usd": decision.credit_usd,
                    "hourly_cost_usd": decision.hourly_cost_usd,
                }
            )
            return 0 if decision.allowed else 1
        if command == "stop":
            client.stop_instance(int(args.instance_id))
            _print_json({"stopped": int(args.instance_id)})
            return 0
        raise CliError(f"unknown instances command: {command}")
    finally:
        client.close()


def _cmd_runpod(args: argparse.Namespace) -> int:
    from struaxis.adapters.runpod import RunpodBalanceGuard, RunpodClient, RunpodGuardPolicy

    command = args.runpod_command
    if command == "terminate" and not bool(getattr(args, "yes", False)):
        raise CliError("runpod terminate is destructive: pass --yes to confirm")
    client = RunpodClient()
    try:
        if command == "balance":
            account = client.account()
            _print_json(
                {
                    "balance_usd": account.balance,
                    "billing_mode": _public_billing_mode(account.billing_mode),
                }
            )
            return 0
        if command == "list":
            rows = []
            for pod in client.list_pods():
                rows.append(
                    {
                        "id": pod.id,
                        "name": pod.name,
                        "status": pod.status,
                        "hourly_cost": pod.hourly_cost,
                        "data_center_id": pod.data_center_id,
                        "ssh_host": pod.ssh_host,
                        "ssh_port": pod.ssh_port,
                    }
                )
            _print_json({"pods": rows})
            return 0
        if command == "start":
            policy = RunpodGuardPolicy(
                min_balance_usd=float(args.min_balance),
                max_hourly_usd=float(args.max_hourly),
                max_runtime_hours=float(args.max_runtime_hours),
                max_total_usd=args.max_total,
                require_balance_when_postpaid=bool(args.require_postpaid_balance)
                and not bool(args.allow_postpaid_low_balance),
            )
            guard = RunpodBalanceGuard(client, policy)
            decision = guard.safe_start(str(args.pod_id))
            _print_json(
                {
                    "allowed": decision.allowed,
                    "reasons": list(decision.reasons),
                    "balance_usd": decision.balance_usd,
                    "hourly_cost_usd": decision.hourly_cost_usd,
                    "estimated_max_cost_usd": decision.estimated_max_cost_usd,
                    "billing_mode": _public_billing_mode(decision.billing_mode),
                }
            )
            return 0 if decision.allowed else 1
        if command == "stop":
            RunpodBalanceGuard(client).safe_stop(str(args.pod_id))
            _print_json({"stopped": str(args.pod_id)})
            return 0
        if command == "terminate":
            client.terminate_pod(str(args.pod_id))
            _print_json({"terminated": str(args.pod_id)})
            return 0
        raise CliError(f"unknown runpod command: {command}")
    finally:
        client.close()


def _dispatch(args: argparse.Namespace) -> int:
    command = args.command
    handlers = {
        "plan": _cmd_plan,
        "validate": _cmd_validate,
        "run": _cmd_run,
        "explain": _cmd_explain,
        "status": _cmd_status,
        "resume": _cmd_resume,
        "logs": _cmd_logs,
        "export": _cmd_export,
        "gc": _cmd_gc,
        "costs": _cmd_costs,
        "clean": _cmd_clean,
        "graph": _cmd_graph,
        "doctor": _cmd_doctor,
        "init": _cmd_init,
        "plugins": _cmd_plugins,
        "completion": _cmd_completion,
        "instances": _cmd_instances,
        "runpod": _cmd_runpod,
    }
    handler = handlers.get(command)
    if handler is None:
        raise CliError(f"unknown command: {command}")
    return handler(args)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
    try:
        return int(_dispatch(args))
    except CliError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except StruaxisError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
