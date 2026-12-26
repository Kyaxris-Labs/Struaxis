# Struaxis v0.1 design

Struaxis is a local-first, adapter-driven DAG runtime for AI data curation, teacher
authoring, model training/evaluation and remote GPU jobs. It is a standalone
Apache-2.0 package (`struaxis`, CLI `struaxis`) with a strict stdlib-only core and
lazy optional adapters. Model-specific logic stays in consuming projects such as
`s1sec`; the core knows nothing about Nano, Mini, Gemma, Muse or any other model.

## Package boundaries

```text
src/struaxis/
  core/        nodes, pipelines, DAG validation, contexts, errors, type markers
  artifacts/   ArtifactRef, content-addressed store, reference artifacts
  ledger/      SQLite schema and run/attempt/artifact/usage/lease ledger
  runtime/     scheduler, cache/resume engine, subprocess worker protocol
  adapters/
    executors/ local primitives, async/thread pools, SSH remote jobs
    teacher/   async OpenAI-compatible batch client with cache/cost ledger
    vast/      Vast.ai instance lifecycle client and budget/credit guardrails
    gates/     schema, frozen-hash, license registry, overlap gates
  ai/          generic AI-workflow presets; no vendor/model names
  cli/         plan/run/status/resume/logs/clean/graph/doctor/instances
```

Core and all first-party imports must work with no third-party packages. HTTP
adapters (`[http]`/`[all]`) import `httpx` lazily and raise a useful error when it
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
  and named `adapters`. Secrets stay in environment variables and are redacted
  from logs and ledger metadata.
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
  `cpu:data`) prevent two selected nodes from running concurrently.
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
- **Teacher:** async OpenAI-compatible `chat/completions` client with bounded
  concurrency, request-level response cache, retry/backoff/Retry-After, usage and
  cost accounting, and secret-safe errors/logs.
- **Vast.ai:** instance list/start/stop, credit/balance query, wait-ready and
  preflight/postflight budget+runtime guardrails. Lifecycle hooks are optional and
  never auto-start jobs when credit or budget checks fail.
- **Gates:** dependency-free JSON-schema subset, frozen-file hash locks, source
  license/provenance registry checks, and normalized/text overlap checks that
  enforce zero overlap against eval/sealed sets.
- **AI presets:** generic teacher-authoring batch, validation/dedupe/gate chain,
  corpus build, remote training, frozen-test evaluation and archive nodes. Model
  configurations supply paths/commands; no model identities live in the core.
