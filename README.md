# Struaxis

**Local-first, adapter-driven DAG runtime for AI data, training, evaluation and remote GPU jobs.**

> **Status: v0.1.0 alpha.** The implementation and tests match the design in [`docs/design.md`](docs/design.md); APIs may still evolve before 1.0.

Struaxis runs reproducible, cached, resumable pipelines on a single machine without a server, scheduler service or control plane. A stdlib-only core handles DAG validation, scheduling, content-addressed artifacts, reference artifacts and a SQLite run ledger. Optional adapters add OpenAI-compatible teacher batches, Vast.ai GPU lifecycle management and HTTP-backed workflows.

## Why Struaxis?

Most workflow engines ask you to stand up a server before running a two-step pipeline. Struaxis takes the opposite approach:

- **Local-first.** A run is a workspace of ordinary output files plus a SQLite ledger and content-addressed store under `<struaxis-home>`. Nothing needs hosting.
- **Cached and resumable by construction.** Node transitions are recorded as they happen. Cache hits require a prior succeeded run with the same key and intact outputs; `resume` skips valid successes, reruns failed/interrupted nodes and reports drift.
- **Safe defaults around paid and remote resources.** Secrets stay in environment variables, logs/ledger metadata are redacted, and paid-resource adapters enforce credit, budget and runtime guardrails.
- **Model-agnostic core.** Model names, endpoints, paths and commands live in consuming projects (such as `s1sec`), never in the runtime core.
- **Zero mandatory dependencies.** `pip install struaxis` installs no third-party packages; HTTP adapters import `httpx` lazily behind an optional extra.

## Features

- **Core runtime** — `@struaxis.node`, `Pipeline`, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`), explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`, cancellation tokens and typed errors.
- **SQLite ledger** — WAL-mode `<home>/ledger.sqlite3` with versioned migrations and tables for runs, node runs, attempts, artifacts, outputs, events, usage, leases and cached LLM responses.
- **Artifacts** — atomic local CAS at `<home>/artifacts/sha256/<first2>/<sha256>` plus reference artifacts that keep large files in place (workspace-relative path + SHA-256).
- **Executors** — inline local, subprocess worker (`python -m struaxis._worker`), bounded thread/async pools, and a generic SSH remote job runner with detached jobs, heartbeat/status polling, incremental logs, timeouts, cancellation and cleanup.
- **Teacher adapter (`[http]`)** — async OpenAI-compatible `chat/completions` batches with bounded concurrency, response cache, retry/backoff honoring `Retry-After`, usage/cost accounting and secret-safe errors.
- **Vast.ai adapter (`[http]`)** — instance list/start/stop, credit/balance query, wait-ready, and budget/credit/runtime guardrails that never auto-start when denied and stop on runtime violations.
- **Admission gates** — dependency-free JSON-schema subset, frozen-file hash locks, license/provenance registry checks and normalized-text overlap checks.
- **Generic AI presets** — gate nodes, external command nodes (corpus build/train/eval/archive) and teacher batch nodes; model specifics come from configuration.
- **CLI** — `struaxis` with `plan`, `run`, `status`, `resume`, `logs`, `clean`, `graph`, `doctor` and `instances`.

## Install

Requires Python 3.11+ (CI covers 3.11–3.13 on Ubuntu and Windows).

```bash
pip install struaxis              # core + CLI, no third-party dependencies
pip install "struaxis[http]"      # adds httpx for teacher and Vast.ai adapters
pip install "struaxis[all]"       # all runtime extras (currently [http])

# From a checkout:
python -m pip install -e ".[all,dev]"
```

## Quickstart

`pipeline.py`:

```python
import json
import struaxis
from struaxis import JSON, Pipeline, Value


@struaxis.node(name="double", inputs={"n": Value}, outputs={"out": JSON})
def double(ctx, inputs, config):
    return {"out": {"value": inputs["n"] * 2}}


@struaxis.node(
    name="label",
    inputs={"data": JSON},
    outputs={"text": JSON},
    config_keys=["label"],
)
def label(ctx, inputs, config):
    payload = json.loads(ctx.artifacts.read_bytes(inputs["data"]))
    return {"text": {"label": config["label"], "value": payload["value"]}}


def build_pipeline(config):
    return Pipeline(
        name="hello",
        nodes=[double, label],
        inputs={"n": Value},
        bindings={"double.n": "n", "label.data": "double.out"},
        config=config,
    )
```

`struaxis.toml`:

```toml
[pipeline]
factory = "pipeline:build_pipeline"

[pipeline.config]
label = "example"

[inputs]
n = 21

[run]
workspace = "."
home = ".struaxis"
max_parallel = 1
fail_fast = true
```

```bash
struaxis plan --config struaxis.toml
struaxis run --config struaxis.toml        # executes both nodes
struaxis run --config struaxis.toml        # both nodes served from cache
struaxis status                             # recent runs (or pass a run_id)
struaxis graph --config struaxis.toml       # Mermaid export (also --format dot|json)
```

Or use the Python API:

```python
from struaxis import Engine
from pipeline import build_pipeline

with Engine(home=".struaxis", workspace=".") as engine:
    result = engine.run(build_pipeline({"label": "example"}), inputs={"n": 21})
    print(result.status, result.cached_nodes)
```

See [`docs/quickstart.md`](docs/quickstart.md) and the runnable files in [`examples/`](examples/README.md).

## Adapters at a glance

| Area | What it provides | Extra |
| --- | --- | --- |
| Core/runtime | Nodes, pipelines, graph validation, bindings, scheduling, resource locks, cache/resume engine | none |
| Artifacts + ledger | CAS + reference artifacts, SQLite ledger, redaction | none |
| Executors | Inline local, subprocess worker, thread/async pools, SSH remote job runner | none |
| Gates | Schema subset, frozen hash locks, license registry, overlap checks | none |
| Teacher | Async OpenAI-compatible batches with cache, retries and cost accounting | `[http]` |
| Vast.ai | Lifecycle, credit query, wait-ready, budget/runtime guardrails | `[http]` |
| AI presets | Gate, command and teacher-batch node factories | none |

HTTP adapters raise `AdapterUnavailableError` with an install hint when `httpx` is missing. See [`docs/adapters.md`](docs/adapters.md).

## Safety and secrets

- **Secrets live in environment variables only.** Config refers to the variable *name* (for example `api_key_env = "OPENAI_API_KEY"` or `VAST_API_KEY`). Resolved values stay out of config, logs, events and ledger rows.
- **Paid resources have guardrails, not guarantees.** Vast.ai preflight checks block auto-start when credit or budget checks fail; runtime checks stop instances on violation. Monitor your own spend.
- **Local and remote code is trusted code.** Nodes execute Python or subprocess commands with your privileges; the SSH runner executes commands on remote hosts with your credentials. Only run pipelines you trust and never commit keys or `.env` files.

## Documentation

- [`docs/design.md`](docs/design.md) — design and boundaries
- [`docs/quickstart.md`](docs/quickstart.md) — install, configuration, CLI, cache/resume, testing
- [`docs/adapters.md`](docs/adapters.md) — executor, teacher, Vast.ai, gates, presets and custom adapters
- [`examples/README.md`](examples/README.md) — runnable examples
- [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`CHANGELOG.md`](CHANGELOG.md)

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Copyright 2026 Kyaxris Labs.
