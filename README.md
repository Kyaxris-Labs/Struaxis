# Struaxis

Local-first, adapter-driven DAG runtime for AI data, training, evaluation and remote GPU jobs.

Version 1.0.0 is the first stable release. The public API, CLI and adapter surface described here and in [`docs/`](docs/index.md) make up the 1.0 contract.

Struaxis runs cached, resumable pipelines on one machine. A run leaves ordinary files in your workspace plus a SQLite ledger, content-addressed artifacts, work directories and redacted logs under `<home>`. You don't need a server, scheduler daemon or control plane. The runtime core imports only the Python standard library; optional adapters for HTTP services, Hugging Face Hub, Kubernetes and OpenTelemetry load their dependencies lazily.

## Why local-first

- **Your run state is a directory.** `<home>/ledger.sqlite3` records runs, node attempts, outputs, events, usage and leases. `<home>/artifacts/sha256/<first2>/<sha256>` holds content-addressed blobs, and large workspace files can stay in place as reference artifacts. Work files and logs stay on disk where you can inspect them.
- **Cache keys follow the code and data they depend on.** Nodes can declare `source_files`, `config_files` and `env_keys` alongside `config_keys`, so a changed helper module, config file or environment value changes the key. `struaxis explain` prints the key components without running anything. Cache hits still require intact outputs.
- **Failures are recoverable.** Nodes record each attempt as it happens. Resume reuses valid completed nodes in the same run, reports `node_drift` when a cache key changed, and reruns failed or interrupted work. Partial selection (`--only`, `--from`, `--to`, `resume --failed`) narrows a run further.
- **Paid and remote resources get guardrails.** Secrets stay in environment variables or explicit secret backends and are redacted from logs, errors, events and ledger metadata. Teacher budgets can persist across runs, batch adapters record usage to the ledger, and Vast.ai/Runpod lifecycle helpers preflight credit or balance before starting anything.
- **The core stays generic.** Model names, endpoints, commands and dataset paths belong in your project or TOML config. Nothing in `struaxis.core` or `struaxis.ai` names a model provider.

## Features in 1.0

- **Core runtime:** `@node`, `@map_node`, `Pipeline`, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`), explicit bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, resource locks, `fail_fast`, cooperative cancellation, retries for `RetryableError`, and per-node `timeout_seconds`.
- **Map and fan-out (`@map_node`):** one input list, one JSON/`Value` output list, bounded per-item concurrency, per-item retry policy and a per-item cache at `<home>/map_cache` keyed by item content and the node signature. Results stay in input order.
- **Caching and resume (cache schema `struaxis-node-v2`):** cache keys include source fingerprint, `source_files`/`config_files` hashes, `env_keys` digests, declared config subset, input hashes and executor identity. `resume` skips valid successes, records `node_drift`, and supports `--only`, `--from`, `--to` and `--failed`/`--retry-failed`.
- **Explain and provenance:** `Engine.explain()` / `struaxis explain` shows cache-key components and pending upstream inputs. `verify_run`, `export_run_bundle` and `struaxis export` produce a portable directory or `.zip` with manifest, redacted logs and CAS artifacts. `garbage_collect`, `struaxis gc` and `clean --cas` prune unreferenced artifact rows and CAS blobs without touching reference files.
- **Teacher models (`[http]`):** async OpenAI-compatible, Anthropic and Gemini clients with response cache, retries honoring numeric `Retry-After`, usage/cost accounting, provider prompt-cache token counters (`cached_tokens`, `cache_creation_tokens`), local `TeacherBudgetGuard` and ledger-backed `PersistentTeacherBudgetGuard` (alias `LedgerTeacherBudgetGuard`).
- **Remote GPU lifecycle (`[http]`):** Vast.ai and Runpod clients and guards plus `RemoteLeaseManager` for ledger-backed leases. Guards expose `lease_manager()` and `managed_start(...)` to start under a lease and stop on exit. Leases track TTL, heartbeat metadata, expiry reaping (`enforce_expired` / `reap_orphans`) and spend estimates. `cost_report` / `struaxis costs` aggregate usage and lease estimates.
- **S3-compatible object store (`[http]`):** stdlib SigV4 signing, path-style or virtual-host addressing, prefix keys, paginated listing, multipart uploads for files at or above `multipart_threshold`, streaming `get_file`, inclusive `get_range`, and retries honoring numeric `Retry-After`.
- **Provider batch APIs (`[http]`):** OpenAI, Anthropic and Gemini batch clients with shared request/job/result models, `attach`/`resume`, ledger events and idempotent aggregate usage, per-million pricing, budget preflight/recording, and `BatchExecutor` with `resume_from_event`.
- **Kubernetes Jobs (`[k8s]`):** Batch v1 Job submit/get/list/wait/logs/cancel/delete plus `env_from_secrets`, `env_from_config_maps`, volumes and mounts, `node_selector`, `tolerations`, `affinity`, `priority_class_name` and per-call overrides.
- **Other adapters:** Hugging Face Hub downloads and explicit uploads (`[hf]`), webhook notifier, env/file/command/chained secret backends, admission and data-quality gates (schema, hash lock, license registry, overlap, PII, dedup), observability sinks and OpenTelemetry bridge (`[otel]`), and generic AI preset nodes.
- **CLI and plugins:** `struaxis` and `python -m struaxis` expose `init`, `plan`, `validate`, `run`, `explain`, `status`, `resume`, `logs`, `graph`, `export`, `gc`, `costs`, `clean`, `doctor`, `plugins`, `completion`, `instances` and `runpod`. Plugin entry points cover pipeline factories and custom executors.

## Install

Requires Python 3.11 or newer.

```bash
pip install struaxis              # stdlib core and CLI
pip install "struaxis[http]"      # httpx for HTTP-backed adapters
pip install "struaxis[hf]"        # huggingface_hub for the Hub adapter
pip install "struaxis[k8s]"       # kubernetes for the Job backend
pip install "struaxis[otel]"      # opentelemetry-api for the OTel bridge
pip install "struaxis[all]"       # all runtime extras

# From a checkout:
python -m pip install -e ".[all,dev]"
```

| Extra | Installs | Enables |
| --- | --- | --- |
| none | stdlib only | core runtime, map nodes, cache/resume, explain, provenance/GC, artifacts, ledger, executors, gates, secrets, AI presets, JSONL/memory observability, CLI |
| `http` | `httpx>=0.27` | teacher clients and budgets, Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier |
| `hf` | `huggingface_hub>=0.27` | Hugging Face Hub adapter |
| `k8s` | `kubernetes>=30` | Kubernetes Batch v1 Job backend |
| `otel` | `opentelemetry-api>=1.25` | OpenTelemetry observer |
| `all` | all runtime extras above | everything runtime-related |
| `dev` | pytest, pytest-cov, ruff, mypy | development tooling (no runtime extras) |

## Quickstart

Use `struaxis init` to generate a runnable project, or run `python -m struaxis` if the console script isn't on your `PATH`:

```bash
struaxis init my-first-pipeline
cd my-first-pipeline

python -m struaxis plan --config struaxis.toml    # validates and prints the plan JSON
python -m struaxis run --config struaxis.toml     # executes the generated hello node
python -m struaxis run --config struaxis.toml     # second run: cached_nodes == ["hello"]
python -m struaxis status                         # recent runs
python -m struaxis graph --config struaxis.toml   # Mermaid DAG (also dot or json)
```

`init` writes `pipeline.py` and `struaxis.toml`. It refuses to overwrite existing files unless you pass `--force`; pass `--name NAME` to change the generated pipeline name. You can use `struaxis` instead of `python -m struaxis` for every command.

The generated project has one `hello` node and a `greeting` config value. Edit `pipeline.py` or point `struaxis.toml` at your own `module:callable` factory. Adding run overrides to the generated config looks like this:

```toml
[pipeline]
factory = "pipeline:build_pipeline"

[pipeline.config]
greeting = "Hello"

[run]
workspace = "."
home = ".struaxis"
max_parallel = 1
fail_fast = true
secrets_env = ["OPENAI_API_KEY", "VAST_API_KEY", "RUNPOD_API_KEY"]
```

Have a look at the cache key before running, then export a run or check spend:

```bash
python -m struaxis explain --node hello --config struaxis.toml
python -m struaxis export <run-id> --out run-bundle.zip
python -m struaxis gc --dry-run
python -m struaxis costs --run-id <run-id>
```

The Python API is the same engine:

```python
from struaxis import Engine
from pipeline import build_pipeline

with Engine(home=".struaxis", workspace=".") as engine:
    result = engine.run(build_pipeline({"greeting": "Hi"}))
    print(result.status, result.cached_nodes)
    print(engine.explain(build_pipeline({"greeting": "Hi"}), "hello"))
```

For dependency-aware cache keys, `@map_node`, partial resume, secrets and troubleshooting, see [`docs/quickstart.md`](docs/quickstart.md). Runnable projects and complete adapter snippets live in [`docs/recipes.md`](docs/recipes.md) and [`examples/`](examples/README.md).

## CLI commands

| Command | What it does |
| --- | --- |
| `init [DIR] [--name NAME] [--force]` | Create `pipeline.py` and `struaxis.toml` in a directory (default: current directory). |
| `plan` / `validate` | Validate the pipeline and print DAG order, bindings, inputs, config and nodes as JSON. Both print the same plan. |
| `run` | Execute a pipeline. Flags include `--force`, `--force-node NAME`, `--no-cache`, `--max-parallel N`, `--no-fail-fast`, `--run-id ID`, `--only NAME`, `--from NAME`, `--to NAME`. |
| `explain --node NAME` | Show a node's cache key, dependency file/env hashes and redacted config subset without running it. |
| `resume RUN_ID` | Resume a run. Supports the same selection flags plus `--failed` (alias `--retry-failed`). |
| `status [RUN_ID]` | List recent runs, or show one run with nodes, outputs, events and usage. |
| `logs RUN_ID [--node NAME]` | Print redacted attempt logs. |
| `graph` | Export the DAG as `mermaid`, `dot` or `json`. |
| `export RUN_ID --out PATH` | Write a run bundle directory or `.zip`; flags `--no-cas-artifacts`, `--no-logs`, `--no-verify`, `--config`. |
| `gc [--dry-run]` | Prune unreferenced artifact rows and CAS blobs. Reference workspace files are never deleted. |
| `costs [--run-id RUN_ID]` | Report usage tokens, spend, cached/uncached buckets and lease estimates from the ledger. |
| `clean` | Remove `--work`, `--logs`, `--cas` or `--run RUN_ID`; requires `--yes`. |
| `doctor` | Print Python, ledger schema/integrity, home/workspace, `httpx` availability and lease diagnostics. |
| `plugins` | List discovered entry points in `struaxis.pipelines`, `struaxis.executors` and `struaxis.adapters`. |
| `completion --shell bash\|zsh\|fish\|powershell` | Print a static completion script. |
| `instances credit\|list\|start\|stop` | Vast.ai lifecycle helpers with budget flags on `start`. |
| `runpod balance\|list\|start\|stop\|terminate` | Runpod v2 pod helpers; `terminate` requires `--yes`. |

Common options `--home` and `--workspace` work before or after a subcommand. `--input NAME=VALUE` accepts bare JSON or text, `@path` for a workspace-relative path and `:=json` for explicit JSON.

## Adapters at a glance

| Area | What it provides | Extra |
| --- | --- | --- |
| Core/runtime | Nodes, map nodes, pipelines, validation, scheduling, locks, cache v2, explain, selection, resume, timeouts | none |
| Artifacts, ledger, provenance | CAS and reference artifacts, SQLite ledger, verify/export bundles, CAS GC, cost report | none |
| Executors | Inline local, subprocess worker, bounded thread/async pools, SSH remote job runner | none |
| Gates and secrets | Schema subset, frozen hash locks, license registry, overlap, PII, dedup; env/file/command/chained secret backends | none |
| Observability | Events, metrics, spans, JSONL/memory sinks, fail-open facade | none (`[otel]` for OTel) |
| Teacher | OpenAI-compatible, Anthropic and Gemini clients, cache, retries, cost accounting, cache token counters, local and persistent budget guards | `[http]` |
| Vast.ai / Runpod | Lifecycle clients, credit/balance and runtime guardrails, managed leases, expiry and cost estimates | `[http]` |
| Object store | S3-compatible put/get/head/list/delete, SigV4, multipart upload, streaming download, byte ranges | `[http]` |
| Batch APIs | OpenAI, Anthropic and Gemini batch jobs, attach/resume, ledger usage, pricing, budget guard, `BatchExecutor` | `[http]` |
| Kubernetes | Batch v1 Jobs with secret/configMap env refs, volumes, mounts, scheduling constraints and priority class | `[k8s]` |
| Hugging Face | Hub repo info, snapshot/file downloads, SHA-256 verification, explicit single-file upload | `[hf]` |
| Webhook notify | Generic, Slack and Discord webhook delivery with redaction and retries | `[http]` |
| AI presets | Gate, command and teacher-batch node factories | none |

Adapters raise `AdapterUnavailableError` with an install hint when their optional package is missing. Exact signatures and caveats are in [`docs/adapters.md`](docs/adapters.md).

## Safety and secrets

- **Config names secrets; it doesn't hold them.** Use environment variable names (`api_key_env = "OPENAI_API_KEY"`, `VAST_API_KEY`, `RUNPOD_API_KEY`, `HF_TOKEN`, `STRUAXIS_WEBHOOK_URL`, AWS credential variables) or the explicit secret backends. Resolved values stay out of config, logs, events, errors, ledger rows and exported bundles; `[run].secrets_env` adds your own variables to redaction.
- **Budgets and guardrails are client-side checks.** Vast.ai and Runpod preflight calls block auto-start when credit, balance or hourly/total limits fail, and runtime checks stop the instance or pod on violation. Teacher budget guards count local requests and persist from the ledger when configured. Lease expiry is explicit (`enforce_expired`/`reap_orphans` or `managed_start` exit), not a background daemon. Monitor your own spend.
- **Webhook URLs and headers count as secrets.** Notifications mask them in reprs, errors and payload logs, but delivery is not encrypted beyond your HTTP setup.
- **Nodes and remote commands are trusted code.** Local nodes, subprocess workers, custom executors and the SSH runner execute with your privileges and credentials. Run pipelines you trust, and never commit keys or `.env` files.

## Documentation

- [`docs/index.md`](docs/index.md): docs landing page (MkDocs config in [`mkdocs.yml`](mkdocs.yml), readthedocs theme, no extra plugins)
- [`docs/quickstart.md`](docs/quickstart.md): install, first project, node contract, cache/resume, selection, secrets
- [`docs/recipes.md`](docs/recipes.md): complete snippets for cache dependencies, map nodes, managed GPU leases, batch ledger/resume, provenance/GC and Kubernetes Jobs
- [`docs/design.md`](docs/design.md): package boundaries and runtime contracts
- [`docs/adapters.md`](docs/adapters.md): teacher/budget, Vast.ai, Runpod, S3, batch, Kubernetes, Hugging Face, secrets, webhooks, gates, observability, presets
- [`examples/README.md`](examples/README.md): runnable examples
- [`AGENTS.md`](AGENTS.md): contributor and agent notes
- [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Copyright 2026 Kyaxris Labs.
