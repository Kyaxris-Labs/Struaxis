# Struaxis design

Struaxis is a local-first, adapter-driven DAG runtime for AI data curation, teacher authoring, model training and evaluation, and remote GPU jobs. It ships as the Apache-2.0 package `struaxis` (CLI `struaxis`, also `python -m struaxis`) with a stdlib-only core and lazy optional adapters. Model-specific logic stays in consuming projects; the core names no model family, vendor endpoint or dataset.

## Package boundaries

```text
src/struaxis/
  __init__.py    public exports: Engine, Pipeline, node, map_node, markers, errors
  __main__.py    python -m struaxis entry point
  config.py      TOML/JSON config loading, dotted lookup, CLI input parsing
  redaction.py   secret-pattern and explicit-value redaction helpers
  costs.py       read-only cost_report over ledger usage and leases
  plugins.py     entry point discovery for pipelines, executors and adapters
  core/          nodes, pipelines, DAG validation, contexts, errors, type markers
  artifacts/     ArtifactRef, content-addressed store, reference artifacts, normalization
  ledger/        SQLite schema/migrations and run/attempt/output/event/usage/lease ledger
  runtime/
    engine.py    scheduler, cache/resume, explain, selection, timeout, subprocess worker
    map_runner.py bounded per-item map execution and item cache
    provenance.py verify_run, export_run_bundle, garbage_collect
    worker.py    subprocess worker protocol (python -m struaxis._worker)
  adapters/
    lifecycle.py  provider-agnostic ledger leases, TTL/heartbeat, expiry, spend estimates
    executors/    local primitives, async/thread pools, SSH remote jobs
    teacher/      OpenAI-compatible, Anthropic and Gemini clients, budget guards, cache/cost ledger
    vast/         Vast.ai instance lifecycle client and budget/credit guardrails
    runpod/       Runpod v2 pod lifecycle client and balance/budget guardrails
    object_store/ object-store protocol and S3-compatible client (stdlib SigV4 + httpx)
    secrets/      Env, File, Command and Chained secret backends
    batch/        provider batch clients, base framework and BatchExecutor
    k8s/          Kubernetes Batch v1 Job backend
    huggingface/  Hugging Face Hub repo info, downloads and uploads
    notify/       generic, Slack and Discord webhook notifier
    gates/        schema, frozen-hash, license registry, overlap, PII and dedup gates
    observability/ events/metrics/spans facade, JSONL/memory sinks, OpenTelemetry bridge
  ai/            generic AI-workflow presets; no vendor or model names
  cli/
    main.py      init, plan, validate, run, explain, status, resume, logs, graph,
                 export, gc, costs, clean, doctor, plugins, completion, instances, runpod
    completion.py static bash/zsh/fish/PowerShell completion scripts
```

Core and stdlib-only adapters work with no third-party packages; `pyproject.toml` keeps `dependencies = []`. Optional adapters (`[http]`, `[hf]`, `[k8s]`, `[otel]`) import their dependency lazily and raise `AdapterUnavailableError` naming the matching extra when it's absent. `httpx` stays inside HTTP adapters, `kubernetes` inside `k8s/`, `huggingface_hub` inside `huggingface/` and `opentelemetry-api` inside the OTel bridge.

The standing constraints are local-first state (files, SQLite, CAS under `<home>`; no server or daemon), a model-agnostic `core/` and `ai/`, secrets referenced by environment variable name only, redaction across logs/events/errors/ledger, and offline deterministic tests.

## Node contract

```python
@struaxis.node(
    name="build_corpus",
    version="1",
    inputs={"records": File, "config": Value},
    outputs={"corpus": File, "manifest": JSON},
    config_keys=["data.paths", "family_cap"],
    executor="local",              # local | subprocess | custom key
    retries=0,                     # or retry_policy=RetryPolicy(...)
    cache=True,
    resources=["cpu:data"],
    source_files=["src/etl/*.py"],
    config_files=["config/corpus.toml"],
    env_keys=["CORPUS_MODE"],
    timeout_seconds=600,
)
def build_corpus(ctx, inputs, config):
    return {"corpus": ctx.output_path("corpus"), "manifest": {...}}
```

- Inputs come from upstream node outputs or pipeline inputs through explicit `bindings` (`"node.input": "pipeline_input"` or `"node.input": "upstream.output"`). Every declared input needs a binding, and bindings must reference declared outputs or inputs.
- File paths and bytes/strings for `File` become file artifacts. Dict/list/scalar values for `JSON`/`Value` become canonical JSON artifacts. `ArtifactRef` returns are used directly. `ctx.reference_output(name)` marks a large file output as a reference artifact (workspace-relative path and SHA-256 recorded, bytes not copied into CAS).
- `NodeContext` provides `run_id`, `node_run_id`, `attempt`, `workdir`, `workspace`, `home`, `config`, `logger`, `output_path(name)`, `reference_output(name)`, `artifacts` and named `adapters` (the Engine adds `ledger` and `run_id`). Secrets stay in environment variables or explicit secret backends and are redacted from logs and ledger metadata.
- Retries happen only for `RetryableError` (including `NodeTimeoutError`), up to `retry_policy.max_retries`, with exponential backoff and jitter. Validation and other permanent errors stop immediately.
- `config_keys` selects dotted paths from the merged pipeline config for the cache key. A literal top-level key such as `"a.b"` wins over nested lookup.

### Timeout semantics

`timeout_seconds` must be positive and finite, or `None`, and bounds each attempt. It is also part of the cache key, so changing it changes the key.

- `local`, custom Python executors and `@map_node` run through `_call_with_timeout`: the call runs in a daemon thread and the engine stops waiting at the deadline, raising `NodeTimeoutError` and marking the attempt failed. Python can't forcibly kill a thread, so the callable may keep running in the background until it returns. Use `executor="subprocess"` when a hard kill matters.
- For `subprocess`, the engine polls `communicate()` against the deadline. On timeout it terminates the worker, kills it if it hasn't exited within 2 seconds, appends captured output to the redacted attempt log and raises `NodeTimeoutError` saying the subprocess was terminated. Cancellation terminates the worker the same way.
- Because `NodeTimeoutError` subclasses `RetryableError`, the node's retry policy applies. Once retries are exhausted the node fails; if more than one attempt ran, the error includes `(after N attempts)`.

## Cache key v2 and explain

Cache key schema is `struaxis-node-v2`. `Engine.cache_key(node_spec, config=..., resolved_inputs=...)` hashes the canonical JSON of this payload:

| Component | Contents |
| --- | --- |
| identity | schema, node name, node version, source fingerprint |
| file deps | `source_files` and `config_files` entries with workspace-relative path (or absolute fallback), SHA-256 and `missing` flag; globs expand in sorted order and an unmatched glob records the pattern as missing |
| env deps | `env_keys` entries with name, `present` flag and SHA-256 of the value; raw values aren't stored |
| config | selected subset for `config_keys` |
| inputs | per input: artifact `sha256` and `storage`, or `sha256` of canonical JSON for values |
| execution | executor name, empty `executor_options`, `timeout_seconds` |
| map | for `MapNodeSpec`, `items_input` and `results_output` |

The source fingerprint (schema version 2) is computed at decoration time and is path-free: it hashes module/qualname metadata, a digest of the defining module's source file when readable, normalized function source (or code-object metadata), bounded fingerprints of referenced globals (helper functions, classes, constants), defaults and safely repr-able closure values.

`Engine.explain(pipeline, node_name, inputs=..., config=...)` validates the pipeline and prepares inputs with the same rules as `run`, then reports `node`, `cache_key`, `reason`, `components`, and `cache_policy`. File dependencies include both `sha256` and `sha`; env entries keep only presence and digest; selected config passes through redaction using `Engine(secrets=...)`. If an input binds to an upstream node output, `explain` marks it `pending`, sets `cache_key` to `None` and explains why. Explain doesn't execute upstream nodes and creates no run or ledger rows. For map nodes, `components["map"]` and `cache_policy["map"]` include `max_concurrency`, `items_input` and `results_output`.

A cache hit requires a prior succeeded node run with the same key and all recorded outputs present and hash-valid. The new run copies output mappings, materializes CAS outputs into its own work directory, and skips node code. Reference artifacts must still exist at their workspace path with the recorded hash. `force`, `force_nodes`, `no_cache`, and `cache=False` control bypass behavior; outputs are still recorded unless cache is off for the node.

## Map nodes and per-item cache

`@map_node` returns a `MapNodeSpec` (a `NodeSpec` subclass). The decorator enforces one declared input and one declared `JSON` or `Value` output; defaults are `{"items": JSON}` and `{"results": JSON}`, and custom names can be set with `items_input`/`results_output` or directly in the mappings. `max_concurrency` defaults to 4 and must be an integer >= 1. Only `executor="local"` is accepted at invocation time.

The callable is `fn(ctx, item, config)` and returns one JSON-serializable value per item. The node input must be a list, or an artifact decoding to a JSON list; non-list input fails before any item runs. `runtime/map_runner.py` runs items in a bounded thread pool, preserves input order, and retries each item's `RetryableError` under the node's retry policy. An exhausted retry or any other item exception becomes a `NodeExecutionError` naming the item index (and `id` if the item is a mapping with `id`), which is permanent at the node level. Empty input lists succeed with `[]`. The node's `timeout_seconds` wraps the whole map invocation, not individual items.

Per-item results are cached under `<home>/map_cache/<key>.json` with schema `struaxis-map-item-v1`. The key hashes canonical item JSON plus the node signature: name, version, source fingerprint, `source_files`, `config_files`, `env_keys`, selected config subset, executor, `items_input`, `results_output` and `timeout_seconds`. Cache files are written atomically through a temp file and replace; unreadable, malformed or stale-schema entries count as misses and are recomputed; write failures are ignored so cache persistence can't fail a node. Item cache reads and writes are enabled only when `node_spec.cache` is true and neither `no_cache`, `force` nor the node's entry in `force_nodes` is active.

Whole-node caching still applies first: an unchanged input list is served from the ledger cache without entering the map runner. When the list changes, the node runs and only new or changed items execute. Each map invocation logs a summary and records a `node_map_stats` event with `items`, `cached_items`, `executed_items` and `retries`. `gc` handles ledger artifact rows and CAS blobs only; `<home>/map_cache` has no collector.

## Scheduling, cancellation and partial selection

DAG validation runs at `plan`/`run`/`resume`/`explain` time and rejects duplicate or unknown nodes, bad bindings, missing inputs/outputs and cycles. Ready nodes launch in deterministic topological order up to `max_parallel`. Nodes sharing any `resources` string never run concurrently. `fail_fast=true` (default) stops scheduling after a failure and leaves remaining nodes pending; `fail_fast=false` finishes independent nodes and marks descendants of a failed node `cancelled`. `CancelToken` / `Engine.cancel(run_id)` stops scheduling, marks pending nodes cancelled and signals subprocess cancellation.

Statuses are `pending -> running -> succeeded | failed | cancelled`. Cache hits are succeeded rows with `cached_from_node_run_id`; resumed unchanged nodes stay succeeded and appear in `resumed_nodes`. `resume` reopens the run (`Ledger.reopen_run` clears status, error and `finished_at`), skips valid successes with matching keys, records `node_drift` before rerunning a node whose key changed, records `node_cache_invalid` when outputs are missing or corrupt, and resets node rows while keeping attempt history (`reset_node_run`).

Partial selection is implemented in `Engine._resolve_selection` and shared by `run`/`resume`:

- `only_nodes` (`--only`) selects the named nodes exactly. `from_nodes` (`--from`) selects them plus all descendants. `to_nodes` (`--to`) selects them plus all ancestors. Each is repeatable and they are mutually exclusive. `retry_failed` (`--failed`/`--retry-failed`) is valid only with `resume` and selects failed, cancelled and pending nodes plus their non-succeeded descendants.
- On a fresh run, selected nodes that need outputs from unselected upstream nodes fail validation before the run row is created. Unselected nodes show as `skipped` and aren't executed or written to the ledger. Including ancestors with `to_nodes` avoids the error.
- On resume, unselected succeeded nodes with valid outputs are reused to resolve downstream inputs; unselected nodes that never ran show `skipped`, and other unselected nodes keep their status. Selected nodes needing an unselected upstream output that is missing or invalid fail validation before the run is reopened. `retry_failed` on a fully succeeded run is a no-op.

## Artifacts, ledger, GC and provenance

Local CAS blobs live at `<home>/artifacts/sha256/<first2>/<sha256>` and are written atomically; reference artifacts store a workspace-relative POSIX path plus SHA-256 and resolve inside the workspace only. Output paths remain normal filesystem paths so existing scripts keep working.

`<home>/ledger.sqlite3` runs in WAL mode with foreign keys and versioned migrations. Tables are `runs`, `node_runs`, `node_attempts`, `artifacts`, `node_outputs`, `events`, `usage`, `leases` and `llm_responses`. Every transition is recorded before execution continues so crashes are resumable. Ledger helpers added for maintenance include `reopen_run`, `reset_node_run`, `delete_run` (cascades), `live_cas_hashes`, `list_artifacts`, `unreferenced_artifacts` and `prune_unreferenced_artifacts`.

`runtime/provenance.py` provides three operations over the ledger, workspace and artifact store:

- `verify_run(ledger, workspace, run_id, *, artifacts=None)` checks every artifact output recorded for the run. CAS blobs are hashed and compared with the recorded SHA-256 and size; reference files resolve safely inside the workspace and are hashed. Missing or corrupt files don't raise; the report has `ok`, `checked`, `missing`, `corrupt`, `reference_missing`, `reference_corrupt`, `details` (sorted by `node_run_id`, output name) and `error`. An unknown run returns `ok: false` with an error.
- `export_run_bundle(ledger, workspace, run_id, out_path, *, include_cas_artifacts=True, verify=True, include_logs=True, secrets=(), artifacts=None)` writes a directory (target must not exist or must be empty) or a `.zip` archive (written atomically to a temp file and replaced). It always verifies first when `verify=True` and raises `ProvenanceError` with the report attached before writing if anything is missing or corrupt. The bundle contains `manifest.json` (sorted-key deterministic JSON, `schema_version: 1`), `README.md`, each live CAS blob once under `artifacts/<sha256>`, and readable attempt logs under `logs/<node>/attempt-N.log`. Reference artifacts stay metadata-only; unknown or out-of-tree log paths are skipped. Run config, node runs, attempts, events, usage rows, output metadata and log text pass through redaction using existing ledger redaction plus the supplied `secrets`.
- `garbage_collect(ledger, artifacts, *, dry_run=False)` reads live CAS hashes before pruning, deletes artifact rows unreferenced by any `node_outputs` row, then deletes CAS blobs whose digest isn't live. Reference workspace files are never touched, malformed or temp CAS entries are ignored, and `dry_run=True` reports `would_delete_artifacts`, `would_delete_cas_blobs` and `would_free_bytes` with zero deletions. `ArtifactStore` also exposes `list_cas_blobs`, `cas_stats`, `verify_cas` and `garbage_collect`.

`struaxis export`, `struaxis gc` and `struaxis clean --cas --yes` call the same functions; `export --config` loads `[run].secrets_env` for redaction and resolves relative `--out` paths against the workspace.

## Remote leases, guardrails and cost reporting

`adapters/lifecycle.py` defines `LeasePolicy(ttl_seconds=None, heartbeat_interval_seconds=None, auto_stop=True, max_spend_usd=None)`, `LeaseRecord` and `RemoteLeaseManager(ledger, stop_callbacks=None, *, policy=None, now=None, sleep=None, clock=None)`. A manager works over the ledger's `upsert_lease`, `get_lease`, `list_leases` and `release_lease` methods and maps provider names to `callable(instance_id)` stop callbacks.

- `open_lease(provider, instance_id, *, hourly_cost=None, ttl_seconds=None, metadata=None, lease_id=None, auto_stop=None)` writes an active lease with metadata `opened_at`, `heartbeat_at`, `expires_at`, `ttl_seconds`, `heartbeat_interval_seconds`, `auto_stop`, `max_spend_usd` and `hourly_cost`. The default ID is `<provider>:<instance>`. With `auto_stop` enabled the provider must have a stop callback, otherwise opening raises `RemoteLeaseError`.
- `heartbeat(lease_id, *, extend_seconds=None)` refreshes `heartbeat_at` and moves `expires_at` to `now + ttl` (or `max(old_expiry, now) + extend_seconds`), rejecting unknown or inactive leases. `heartbeat_interval_seconds` is stored metadata; there is no background heartbeat thread.
- `close_lease(lease_id, *, reason="finished", status="released")` is idempotent, returning `True` only when it closed an active lease. It invokes the stop callback once, persists close metadata (`reason`, `close_reason`, `closed_at`, `stopped`, `stop_attempted`, and `stop_error` or `stop_skipped`), and releases the row even when the callback fails; a callback failure then raises a redacted `RemoteLeaseError`. A missing callback releases the row and records `stop_skipped="missing_stop_callback"`.
- `managed_lease(...)` opens a lease, always closes it, and maps normal exit to `finished`, exceptions to `error` and cancellation exceptions to `cancelled`. If the stop callback fails while unwinding a body exception, the original exception wins and the stop failure is recorded.
- `enforce_expired(now=None)` and its alias `reap_orphans(now=None)` stop and release every active lease whose `expires_at` is at or before `now`, returning per-lease reports with `lease_id`, `provider`, `instance_id`, `expired`, `closed`, `released`, `stopped`, `stop_attempted`, `reason`, `status`, `error`, `expires_at`, `now`, `hourly_cost` and `estimated_spend_usd`. One failing callback doesn't abort the rest. This is the explicit "watchdog" path; TTLs don't stop anything unless a context manager or a caller invokes it.
- `estimate_spend(lease, now=None)` accepts a `LeaseRecord`, row mapping or lease ID and returns `hourly_cost * elapsed_hours` from `opened_at`/`started_at`/`created_at` to `closed_at`/`released_at`/`ended_at`/`released_at` or `now`. Unknown or non-positive cost returns `0.0`. When metadata includes an existing `run_id`, lifecycle events (`lease_opened`, `lease_heartbeat`, `lease_closed` or `lease_expired`) are recorded on that run (best effort; a missing run row doesn't break lease handling).

Vast.ai and Runpod guards layer on this. `VastCreditGuard.lease_manager(policy=None, manager=None)` and `RunpodBalanceGuard.lease_manager(...)` return a manager wired to the guard's `safe_stop` for provider `vast` or `runpod`, requiring a ledger unless a manager is passed. `managed_start(instance_id, *, hourly_cost=None, ttl_seconds=None, metadata=None, lease_id=None, policy=None, manager=None)` runs `require_preflight` before any provider mutation (denial raises `VastCreditError` or `RunpodGuardError` and starts nothing), checks the stop callback, starts the instance or pod, opens a managed lease and yields its `LeaseRecord`; exit stops and releases through the managed lease, and an error before the lease opens triggers a best-effort stop. Guard `safe_start` also updates ledger leases without the TTL/close metadata; use `managed_start` when you want TTL and auto-stop.

`cost_report(ledger, *, run_id=None, now=None)` is read-only. It aggregates usage rows into totals, cached/uncached buckets and breakdowns by provider, model, run ID and node name, then adds lease rows (filtered to leases whose metadata `run_id` matches when `run_id` is given). Each lease item reports `estimated_spend_usd`; `totals["spend_usd"]` is `usage_spend_usd + lease_spend_usd`. Active lease spend uses elapsed time to `now`; released leases use their recorded close/release time. These are estimates, not provider invoices. Lease metadata is redacted. `struaxis costs [--run-id]` prints this report; `struaxis doctor` reports active and expired lease counts without mutating them.

## Batch ledger idempotency

`BatchProvider` (and the OpenAI, Anthropic and Gemini providers) accepts optional `ledger`, `run_id`, `node_name`, `input_cost_per_million`, `output_cost_per_million` and `budget` arguments. With no ledger or run ID, providers stay network-only. With both, lifecycle events and usage are written idempotently:

- `submit` runs optional budget preflight, records `batch_submitted` once per `(run_id, provider, batch_id)` and stores the batch ID on the provider (`attached_batch_id`, alias `batch_id`). `attach(batch_id)` (alias `resume(batch_id)`) fetches state without resubmitting, sets the attached ID so `get()`, `wait()`, `results()` and `cancel()` can omit it, and records `batch_attached` once. `get`, `cancel` and `wait` record terminal events (`batch_completed`, `batch_failed`, `batch_canceled`, `batch_expired`) once when they see a terminal state.
- `results()` requires a `completed` batch (non-terminal raises `BatchError`, failed/expired/canceled raises `BatchAPIError` with `batch_status`), returns per-request `BatchResult` entries, and records aggregate usage once per batch. Idempotency uses both in-memory sets and existing ledger events, so a second `results()` call or a fresh provider that attaches to the same batch doesn't duplicate rows. `batch_usage_recorded` is written with the usage row; failed terminal batches record their status event but no usage and no budget spend.
- Aggregate usage sums each result's `prompt_tokens` and `completion_tokens`; cost is non-zero only when both `input_cost_per_million` and `output_cost_per_million` are set on the provider (otherwise `cost_usd` is `0.0` and metadata marks `pricing_configured: false`).
- Budget preflight runs on `submit` with `requests=len(requests)` and the submit's `estimated_cost_usd` (OpenAI/Anthropic/Gemini `submit` accept it). A hard `max_spend_usd` cap requires an estimate; without one, a `TeacherBudgetGuard` denies safely. On the first `results()` for a completed batch, the aggregate is recorded to the budget once: provider-priced cost when configured, else the budget's own per-million prices, else zero.

`BatchExecutor(provider, *, ledger=None, run_id=None, node_name=None)` applies those context values to the wrapped provider, remembers the latest batch ID, and exposes `submit`, `attach`, `resume`, `resume_from_event`, `retrieve`/`get`, `wait`, `results`, `cancel` and `close`. `resume(batch_id=None, *, event_type=None)` attaches to the given ID or looks backward through the run's events for the latest `batch_submitted`/`batch_attached` (or a chosen `event_type`) matching the provider, falling back to the in-memory batch ID. `resume_from_event()` is `resume(None)`.

## Plugin entry points

`struaxis.plugins` discovers three groups via `importlib.metadata.entry_points` without importing or executing plugin code during listing: `struaxis.pipelines` (pipeline factories for `--pipeline <name>`), `struaxis.executors` (custom executor handlers for `@node(executor="name")`) and `struaxis.adapters` (reported by `struaxis plugins`). `list_plugins()` returns records with `group`, `name`, `value`, `package` and `error`; malformed entries and discovery failures appear as error records, duplicates are preserved, and `struaxis plugins` prints the groups plus a flattened mapping and `count`.

`load_pipeline_factory(name)` requires exactly one valid matching entry point whose loaded value is callable; missing, duplicate, malformed or non-callable entries raise `PluginError`/`PluginNotFoundError`. A CLI `--pipeline` value with no colon is treated as a plugin name; values with a colon stay direct `module:callable` imports. `discover_executors()` loads valid callable handlers (or objects with a callable `execute`), skips malformed, unloadable or non-callable entries so one broken plugin doesn't block the CLI, and raises `PluginError` if two loadable entries share a name. The CLI merges discovered executors into `Engine(executors=...)`; constructing `Engine(...)` directly never auto-loads plugins.

## Adapters

- **Executors:** local inline, subprocess worker, bounded thread/async pools, generic SSH remote job runner with detached jobs, heartbeat/status polling, incremental logs, timeout, cancellation and cleanup. Map nodes run on the local executor only.
- **Teacher and budgets:** async OpenAI-compatible, Anthropic and Gemini clients with bounded concurrency, request-level response cache, retry/backoff honoring numeric `Retry-After`, usage and cost accounting, prompt-cache token counters normalized into `usage` as `cached_tokens`/`cache_creation_tokens` (informational; cost uses prompt/completion tokens only), secret-safe errors/logs, `TeacherBudgetGuard` and `PersistentTeacherBudgetGuard` (alias `LedgerTeacherBudgetGuard`). The persistent guard seeds counters from ledger usage on construction, skips cached rows, doesn't poll afterward and offers `refresh_from_ledger()` to replace counters from the ledger. Cache hits skip credentials, HTTP and budget accounting.
- **Vast.ai / Runpod:** instance or pod lifecycle, credit/balance queries, wait-ready, preflight/runtime guardrails, optional ledger leases, `lease_manager()` and `managed_start(...)`. Lifecycle hooks never auto-start when credit/balance or budget checks fail.
- **Object store:** S3-compatible storage over REST with stdlib SigV4 signing, path-style addressing by default, prefix keys, paginated listing, multipart uploads at or above `multipart_threshold` (default 8 MiB, minimum `part_size` 5 MiB), streaming `get_file` with atomic replacement, inclusive `get_range`, and retries honoring `Retry-After`.
- **Secrets:** dependency-free Env/File/Command/Chained backends with redacted errors and reprs.
- **Kubernetes:** Batch v1 Job backend over plain dict manifests with lazily imported client, terminal Complete/Failed condition detection, logs, cancellation, secret/configMap env refs, volumes and mounts, node selector, tolerations, affinity, priority class and secret-safe errors.
- **Hugging Face Hub:** repo info, snapshot/file downloads with hash verification and explicit single-file uploads with request-time token lookup.
- **Webhooks:** generic/Slack/Discord notifier with URL/header/body redaction, retries/backoff and best-effort or raising delivery modes.
- **Gates:** dependency-free JSON-schema subset, frozen-file hash locks, source license/provenance registry checks, normalized/text overlap checks, PII detection/masking and exact/near-duplicate deduplication.
- **Observability:** redacted events/metrics/spans with fail-open JSONL/memory sinks and an optional OpenTelemetry bridge.
- **AI presets:** generic gate nodes (schema, overlap, hash lock, PII, dedup), teacher-authoring batch node and external command nodes for corpus build, remote training, frozen-test evaluation and archive steps. Model configurations supply paths and commands; no model identities live in the core.
