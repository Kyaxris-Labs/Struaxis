# Struaxis v1.0 design

Struaxis is a local-first, adapter-driven DAG runtime for AI data curation, teacher
authoring, model training/evaluation and remote GPU jobs. It is a standalone
Apache-2.0 package (`struaxis`, CLI `struaxis`) with a strict stdlib-only core and
lazy optional adapters. Model-specific logic stays in consuming projects; the core
knows nothing about any particular model family, vendor endpoint or dataset.

## Package boundaries

```text
src/struaxis/
  core/        nodes, pipelines, DAG validation, contexts, errors, type markers
  artifacts/   ArtifactRef, content-addressed store, reference artifacts
  ledger/      SQLite schema and run/attempt/artifact/usage/lease ledger
  runtime/     scheduler, cache/resume engine, subprocess worker protocol
  adapters/
    executors/    local primitives, async/thread pools, SSH remote jobs
    teacher/      OpenAI-compatible, Anthropic and Gemini clients, budget guard, cache/cost ledger
    vast/         Vast.ai instance lifecycle client and budget/credit guardrails
    runpod/       Runpod v2 pod lifecycle client and balance/budget guardrails
    object_store/ object-store protocol and S3-compatible client (stdlib SigV4 + httpx)
    secrets/      Env, File, Command and Chained secret backends
    batch/        OpenAI, Anthropic and Gemini provider batch APIs
    k8s/          Kubernetes Batch v1 Job backend
    huggingface/  Hugging Face Hub repo info, downloads and uploads
    notify/       generic, Slack and Discord webhook notifier
    gates/        schema, frozen-hash, license registry, overlap, PII and dedup gates
    observability/ events/metrics/spans facade, JSONL/memory sinks, OpenTelemetry bridge
  ai/          generic AI-workflow presets; no vendor/model names
  cli/         plan/run/status/resume/logs/clean/graph/doctor/instances/runpod
```

Core and standard-library adapters work with no third-party packages. Optional
adapters (`[http]`, `[hf]`, `[k8s]`, `[otel]`) import their dependency lazily and
raise a useful `AdapterUnavailableError` with the matching install hint when it
is absent.

## Node contract

```python
@struaxis.node(
    name="build_corpus",
    version="1",
    inputs={"records": File, "config": Value},
    outputs={"corpus": File, "manifest": JSON},
    config_keys=["data.paths", "family_cap"],
    executor="local",              # local | subprocess
    retries=0,
    cache=True,
    resources=["cpu:data"],
)
def build_corpus(ctx, inputs, config):
    return {"corpus": ctx.output_path("corpus"), "manifest": {...}}
```

- Inputs come from upstream node outputs or pipeline inputs through explicit
  `bindings` (`"node.input": "pipeline_input"` or `"node.input": "upstream.output"`).
- File paths and bytes/strings for `File` become file artifacts. Dict/list/scalar
  values for `JSON`/`Value` become canonical JSON artifacts. `ArtifactRef` returns
  are respected directly. `ctx.reference_output(name)` marks a large file output
  as a reference artifact (hash + path recorded, not copied into CAS).
- `NodeContext` provides `run_id`, `node_run_id`, `attempt`, `workdir`, `home`,
  `config`, `logger`, `output_path(name)`, `reference_output(name)`, `artifacts`
  and named `adapters`. Secrets stay in environment variables or explicit secret
  backends and are redacted from logs and ledger metadata.
- Retries occur only for `RetryableError` / configured transient failures, with
  exponential backoff and jitter. Validation/permanent errors stop immediately.

## Artifacts, cache and resume

- Local CAS: `<struaxis-home>/artifacts/sha256/<first2>/<sha256>`, written
  atomically. References record a workspace-relative path + SHA-256.
- Cache key:
  `sha256(prefix + name + version + source fingerprint + declared config subset +
  resolved input hashes/values + executor fingerprint/options)`.
- A cache hit requires a succeeded prior node run with the same key and all
  recorded outputs still present and hash-valid. Cache hits do not execute node
  code, copy outputs into the new run's ledger, and materialize expected paths if
  missing/corrupt. `--force`/`--no-cache` re-executes; `resume` skips valid
  successful nodes, reruns interrupted/failed/cancelled nodes and reports drift.
- Output paths stay normal filesystem paths so existing scripts/manifests keep
  working; the CAS/ledger add integrity and reuse.

## SQLite ledger

`<struaxis-home>/ledger.sqlite3` in WAL mode, versioned via migrations. Tables:
`runs`, `node_runs`, `node_attempts`, `artifacts`, `node_outputs`, `events`,
`usage`, `leases`, `llm_responses`. Statuses follow
`pending -> running -> succeeded | failed | cancelled`; cached nodes are
`succeeded` with `cached_from` provenance. Every transition is recorded before
execution continues so crashes are resumable.

## Scheduling and safety

- DAG validation happens at `plan` time (duplicate/unknown nodes, bad bindings,
  missing inputs/outputs, cycles). Ready nodes are scheduled in deterministic
  topological order up to `max_parallel`.
- Exclusive resource locks (such as `gpu`, `ssh:gpu1`, `vast:account`,
  `runpod:pod`, `cpu:data`) prevent two selected nodes from running concurrently.
- `fail_fast` defaults true (downstream paused); false allows independent nodes
  to finish and reports all failed nodes.
- Cancellation skips pending nodes, signals local workers and requests remote
  cancel/auto-stop according to adapter policy.
- Pipeline config is plain TOML/dict. Secrets are referenced by environment
  variable name only; logs/ledger store redacted config and hashes.

## Adapters

- **Executors:** local inline, subprocess worker, bounded thread/async pools,
  generic SSH remote job runner with detached job id, heartbeat/status polling,
  incremental logs, timeout, cancellation and cleanup.
- **Teacher and budget:** async OpenAI-compatible, Anthropic and Gemini clients
  with bounded concurrency, request-level response cache, retry/backoff/Retry-After,
  usage and cost accounting, secret-safe errors/logs and an optional local
  `TeacherBudgetGuard` for spend/request/token caps.
- **Vast.ai / Runpod:** instance or pod lifecycle, credit/balance queries,
  wait-ready and preflight/runtime guardrails. Lifecycle hooks are optional and
  never auto-start when credit/balance or budget checks fail.
- **Object store:** S3-compatible storage over REST with stdlib SigV4 signing,
  path-style addressing by default, prefix keys and paginated listing.
- **Provider batch APIs:** synchronous OpenAI, Anthropic and Gemini batch clients
  with shared request/result models, terminal-state wait semantics and no ledger
  integration (callers record usage).
- **Secrets:** dependency-free Env/File/Command/Chained backends with redacted
  errors and reprs.
- **Kubernetes:** Batch v1 Job backend over plain dict manifests with lazily
  imported client, terminal condition-based status, logs, cancellation and
  secret-safe errors.
- **Hugging Face Hub:** repo info, snapshot/file downloads with hash verification
  and explicit single-file uploads with request-time token lookup.
- **Webhooks:** generic/Slack/Discord notifier with URL/header/body redaction,
  retries/backoff and best-effort or raising delivery modes.
- **Gates:** dependency-free JSON-schema subset, frozen-file hash locks, source
  license/provenance registry checks, normalized/text overlap checks, PII
  detection/masking and exact/near-duplicate deduplication.
- **Observability:** redacted events/metrics/spans with fail-open JSONL/memory
  sinks and an optional OpenTelemetry bridge.
- **AI presets:** generic gate nodes (schema, overlap, hash lock, PII, dedup),
  teacher-authoring batch node, external command nodes for corpus build, remote
  training, frozen-test evaluation and archive steps. Model configurations supply
  paths/commands; no model identities live in the core.
