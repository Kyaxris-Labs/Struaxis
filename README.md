# Struaxis

**Local-first, adapter-driven DAG runtime for AI data, training, evaluation and remote GPU jobs.**

> **Status: v1.0.0 stable.** The implementation, documentation and tests match the design in [`docs/design.md`](docs/design.md); the public APIs described here are the 1.0 surface.

Struaxis runs reproducible, cached, resumable pipelines on a single machine without a server, scheduler service or control plane. A stdlib-only core handles DAG validation, scheduling, content-addressed artifacts, reference artifacts and a SQLite run ledger. Optional adapters add teacher model clients (OpenAI-compatible, Anthropic and Gemini) with a local budget guard, Vast.ai and Runpod GPU lifecycle management, S3-compatible object storage, provider batch APIs, Kubernetes Jobs, Hugging Face Hub transfers, secret backends, webhook notifications, admission gates and observability.

## Why Struaxis?

Most workflow engines ask you to stand up a server before running a two-step pipeline. Struaxis takes the opposite approach:

- **Local-first.** A run is a workspace of ordinary output files plus a SQLite ledger and content-addressed store under `<struaxis-home>`. Nothing needs hosting.
- **Cached and resumable by construction.** Node transitions are recorded as they happen. Cache hits require a prior succeeded run with the same key and intact outputs; `resume` skips valid successes, reruns failed/interrupted nodes and reports drift.
- **Safe defaults around paid and remote resources.** Secrets stay behind environment variables or explicit secret backends, logs/ledger metadata are redacted, and paid-resource adapters enforce credit, budget and runtime guardrails.
- **Model-agnostic core.** Model names, endpoints, paths and commands belong in consuming projects or configuration, never in the runtime core.
- **Zero mandatory dependencies.** `pip install struaxis` installs no third-party packages; optional adapters import their dependencies lazily behind extras (`[http]`, `[hf]`, `[k8s]`, `[otel]`).

## Features

- **Core runtime** — `@struaxis.node`, `Pipeline`, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`), explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`, cancellation tokens and typed errors.
- **SQLite ledger** — WAL-mode `<home>/ledger.sqlite3` with versioned migrations and tables for runs, node runs, attempts, artifacts, outputs, events, usage, leases and cached LLM responses.
- **Artifacts** — atomic local CAS at `<home>/artifacts/sha256/<first2>/<sha256>` plus reference artifacts that keep large files in place (workspace-relative path + SHA-256).
- **Executors** — inline local, subprocess worker (`python -m struaxis._worker`), bounded thread/async pools, and a generic SSH remote job runner with detached jobs, heartbeat/status polling, incremental logs, timeouts, cancellation and cleanup.
- **Teacher adapter (`[http]`)** — async OpenAI-compatible `chat/completions`, Anthropic Messages and Gemini `generateContent` clients with bounded concurrency, response cache, retry/backoff honoring `Retry-After`, usage/cost accounting, secret-safe errors and an optional `TeacherBudgetGuard` for spend/request/token caps.
- **Vast.ai adapter (`[http]`)** — instance list/start/stop, credit/balance query, wait-ready, and budget/credit/runtime guardrails that never auto-start when denied and stop on runtime violations.
- **Runpod adapter (`[http]`)** — Runpod v2 pod list/get/start/stop/restart/terminate, balance/billing-mode query, wait-ready, and balance/hourly/runtime guardrails that never auto-start when denied and stop on runtime violations.
- **Object store adapter (`[http]`)** — S3-compatible storage over REST with stdlib SigV4 signing, path-style addressing by default, prefix keys, paginated listing and redacted errors.
- **Provider batch APIs (`[http]`)** — synchronous OpenAI, Anthropic and Gemini batch clients with shared request/result models, polling `wait()`, cancellation and normalized per-request results.
- **Kubernetes Jobs (`[k8s]`)** — Batch v1 Job submit/get/list/wait/logs/cancel/delete with a lazily imported client, dict manifests, secure env handling and terminal condition-based status.
- **Hugging Face Hub (`[hf]`)** — repository info, snapshot/single-file downloads, SHA-256 verification and explicit single-file uploads with request-time token lookup.
- **Secrets** — dependency-free `EnvSecrets`, `FileSecrets`, `CommandSecrets` and `ChainedSecrets` backends with a common `get`/`maybe_get`/`has` interface and redacted errors/reprs.
- **Webhook notifier (`[http]`)** — generic JSON, Slack and Discord webhooks with URL/header/body redaction, retries, backoff and `Retry-After` handling.
- **Admission gates** — dependency-free JSON-schema subset, frozen-file hash locks, license/provenance registry checks, normalized-text overlap checks, PII detection/masking and exact/near-duplicate deduplication.
- **Observability** — structured events, metrics and spans with redaction and fail-open sinks (`JsonlSink`, `MemorySink`), plus an optional OpenTelemetry bridge (`[otel]`).
- **Generic AI presets** — schema/overlap/hash-lock/PII/dedup gate nodes, external command nodes (corpus build/train/eval/archive) and teacher batch nodes; model specifics come from configuration.
- **CLI** — `struaxis` with `plan`, `run`, `status`, `resume`, `logs`, `clean`, `graph`, `doctor`, `instances` and `runpod`.

## Install

Requires Python 3.11+ (CI covers 3.11–3.13 on Ubuntu and Windows).

```bash
pip install struaxis              # core + CLI, no third-party dependencies
pip install "struaxis[http]"      # adds httpx for HTTP-backed adapters
pip install "struaxis[hf]"        # adds huggingface_hub for the Hub adapter
pip install "struaxis[k8s]"       # adds kubernetes for the Job backend
pip install "struaxis[otel]"      # adds opentelemetry-api for the OTel bridge
pip install "struaxis[all]"       # all runtime extras

# From a checkout:
python -m pip install -e ".[all,dev]"
```

| Extra | Installs | Enables |
| --- | --- | --- |
| none | stdlib only | core, artifacts, ledger, runtime, stdlib executors, gates, secrets, AI presets, JSONL/memory observability, CLI |
| `http` | `httpx>=0.27` | teacher (OpenAI-compatible, Anthropic, Gemini), Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier |
| `hf` | `huggingface_hub>=0.27` | Hugging Face Hub adapter |
| `k8s` | `kubernetes>=30` | Kubernetes Batch v1 Job backend |
| `otel` | `opentelemetry-api>=1.25` | OpenTelemetry observer |
| `all` | all runtime extras above | everything runtime-related |
| `dev` | pytest, pytest-cov, ruff, mypy | development tooling (no runtime extras) |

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
| Gates | Schema subset, frozen hash locks, license registry, overlap, PII, dedup | none |
| Secrets | Env, file, command and chained secret backends | none |
| Observability | Events, metrics, spans, JSONL/memory sinks, fail-open facade | none (`[otel]` for OTel) |
| Teacher | OpenAI-compatible, Anthropic and Gemini clients with cache, retries, cost accounting and budget guard | `[http]` |
| Vast.ai | Lifecycle, credit query, wait-ready, budget/runtime guardrails | `[http]` |
| Runpod | Runpod v2 lifecycle, balance/billing mode, wait-ready, balance/runtime guardrails | `[http]` |
| Object store | S3-compatible put/get/head/list/delete with stdlib SigV4 | `[http]` |
| Batch APIs | OpenAI, Anthropic and Gemini provider batch jobs and results | `[http]` |
| Webhook notify | Generic, Slack and Discord webhook delivery with redaction and retries | `[http]` |
| Kubernetes | Batch v1 Job submit/get/list/wait/logs/cancel/delete | `[k8s]` |
| Hugging Face | Hub info, snapshot/file downloads, hash verification, single-file upload | `[hf]` |
| AI presets | Gate, command and teacher-batch node factories | none |

Optional adapters raise `AdapterUnavailableError` with an install hint when their dependency is missing. See [`docs/adapters.md`](docs/adapters.md).

## Safety and secrets

- **Secrets stay out of configuration.** Config refers to environment variable names (for example `api_key_env = "OPENAI_API_KEY"`, `VAST_API_KEY`, `RUNPOD_API_KEY`) or uses the explicit secret backends (`EnvSecrets`, `FileSecrets`, `CommandSecrets`, `ChainedSecrets`). Resolved values stay out of config, logs, events, errors and ledger rows.
- **Paid resources have guardrails, not guarantees.** Vast.ai and Runpod preflight checks block auto-start when balance/credit or budget checks fail; runtime checks stop instances or pods on violation. The teacher budget guard is a local client-side cap. Monitor your own spend.
- **Webhook URLs and headers are treated as secrets.** Notifications redact URLs, header values and secret-like fields before errors/logs; they are not encrypted at rest in your own sink.
- **Local and remote code is trusted code.** Nodes execute Python or subprocess commands with your privileges; the SSH runner executes commands on remote hosts with your credentials. Only run pipelines you trust and never commit keys or `.env` files.

## Documentation

- [`docs/design.md`](docs/design.md) — design and boundaries
- [`docs/quickstart.md`](docs/quickstart.md) — install, configuration, CLI, cache/resume, testing
- [`docs/adapters.md`](docs/adapters.md) — executor, teacher/budget, Vast.ai, Runpod, object store, batch, Kubernetes, Hugging Face, secrets, webhook, gates, observability, presets and custom adapters
- [`examples/README.md`](examples/README.md) — runnable examples
- [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`CHANGELOG.md`](CHANGELOG.md)

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Copyright 2026 Kyaxris Labs.
