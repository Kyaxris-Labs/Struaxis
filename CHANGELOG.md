# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes that land on `main` after v1.0.0 will be listed here.

## [1.0.0] - 2026-12-27

First stable release. The stdlib-only core and optional first-party adapters are
documented in `README.md`, `docs/index.md`, `docs/design.md`, `docs/quickstart.md`,
`docs/recipes.md` and `docs/adapters.md`.

### Added

- **Core runtime:** `@struaxis.node`, `Pipeline`, explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`/relaxed failure handling, cancellation tokens, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`) and typed errors.
- **Map nodes:** `@struaxis.map_node` / `MapNodeSpec` for one-input, JSON/`Value`-output fan-out with bounded `max_concurrency`, order-preserving results, per-item `RetryableError` retries and failures that name the item index and `id`; `runtime/map_runner.py` persists per-item results under `<home>/map_cache` keyed by item content and node signature, with `node_map_stats` events.
- **Dependency-aware cache keys (v2):** nodes accept `source_files`, `config_files` (paths or globs, SHA-256 hashed, missing files recorded), `env_keys` (presence plus SHA-256 of value, never raw values) and `timeout_seconds`; cache schema is `struaxis-node-v2` and cache explains include redacted config, input status and map metadata.
- **Explain:** `Engine.explain()` and `struaxis explain --node NAME` report cache-key components, file/env hashes and pending upstream inputs without executing nodes or creating runs; supports map nodes and redacts secrets.
- **Per-node timeouts:** `timeout_seconds` bounds each attempt, raises `NodeTimeoutError` (a `RetryableError` retried by node policy) and is included in the cache key. Local/custom/map attempts stop waiting promptly with a daemon-thread caveat; subprocess workers are terminated and then killed.
- **Partial execution and resume:** `Engine.run`/`resume` and CLI accept mutually exclusive `only_nodes`/`--only`, `from_nodes`/`--from` and `to_nodes`/`--to`, plus `retry_failed`/`--failed`/`--retry-failed` on resume; unselected nodes report `skipped`, fresh runs validate selected dependency closure before creating a run, and resume reuses valid unselected succeeded outputs.
- **Artifacts and ledger:** atomic local CAS (`<home>/artifacts/sha256/<first2>/<sha256>`), `ArtifactRef`, workspace reference artifacts, integrity verification, WAL-mode SQLite ledger with migrations, `reopen_run`, `reset_node_run`, `delete_run`, `live_cas_hashes`, artifact listing/pruning and `verify_cas`/`garbage_collect` store helpers.
- **Provenance and GC:** `runtime/provenance.py` adds `verify_run` (CAS and reference checks with detailed reports), `export_run_bundle` (atomic directory or `.zip` with deterministic `manifest.json`, `README.md`, CAS blobs and redacted logs; reference artifacts metadata-only) and `garbage_collect` (prunes unreferenced artifact rows and CAS blobs, leaves workspace references and malformed CAS entries alone, supports dry run).
- **Engine:** content-derived cache hits only with valid outputs, forced/no-cache reruns, resume in the same run with `node_drift`/`node_cache_invalid` events, retry/backoff for `RetryableError`, redacted logs/events/errors, parallel execution and subprocess worker protocol (`python -m struaxis._worker`).
- **Executors:** inline local, subprocess worker, `ThreadPool`/`AsyncPool` helpers and generic SSH remote job runner (`SSHRemoteBackend`, `RemoteJobRunner`) with detached jobs, heartbeat/status polling, incremental logs, timeouts, cancellation and cleanup.
- **Teacher adapter (optional `[http]`):** async OpenAI-compatible `chat/completions` client, bounded `complete_many`, request-level cache in the ledger, retries honoring numeric `Retry-After`, usage/cost accounting and secret-safe errors.
- **Native teacher providers (optional `[http]`):** `AnthropicTeacher` (Messages API, `x-api-key`, system-message lifting, `anthropic-version: 2026-10-21`) and `GeminiTeacher` (`generateContent`, `x-goog-api-key`, system instructions and generation-config normalization), sharing cache, retry, ledger and budget machinery.
- **Prompt-cache token counters:** teacher usage normalizes provider cache fields (`prompt_tokens_details.cached_tokens`, `cache_read_input_tokens`, `cachedContentTokenCount`, `cache_creation_input_tokens`) into `cached_tokens`/`cache_creation_tokens` on `usage` and `TeacherResponse`, stored in ledger usage metadata; cost still uses prompt/completion token pricing only.
- **Teacher budgets:** `TeacherBudgetPolicy`, `TeacherBudgetDecision`, `TeacherBudgetError` and local `TeacherBudgetGuard` with thread-safe preflight/record/snapshot/reset, optional spend/request/token caps, cache hits excluded and safe denial when a hard spend cap has an unknown cost; `PersistentTeacherBudgetGuard` (alias `LedgerTeacherBudgetGuard`) seeds counters from filtered ledger usage (skipping cached rows), avoids double-counting with ledger-writing teachers and offers `refresh_from_ledger()` replace semantics.
- **Vast.ai adapter (optional `[http]`):** instance list/get/start/stop, credit/balance query, wait-ready, `BudgetPolicy`, `VastCreditGuard` preflight/runtime/enforce/safe start/stop guardrails and optional ledger leases.
- **Runpod adapter (optional `[http]`):** Runpod v2 REST lifecycle client (`account`/`get_balance`, paginated `list_pods`, `get_pod`, `pod_action`/`start_pod`/`stop_pod`/`restart_pod`, `terminate_pod`, `wait_ready`), request-time `RUNPOD_API_KEY` lookup, redacted errors, optional ledger leases, `RunpodGuardPolicy`, `RunpodBalanceGuard` and `struaxis runpod` commands.
- **Remote lease lifecycle and costs:** `adapters/lifecycle.py` adds `LeasePolicy`, `LeaseRecord` and `RemoteLeaseManager` with TTL/expiry metadata, heartbeats, idempotent close/release, `managed_lease`, explicit expiry reaping (`enforce_expired`/`reap_orphans`), spend estimates and run events; Vast/Runpod guards add `lease_manager()` and `managed_start(...)` with preflight-before-start and stop-on-exit. `cost_report` and `struaxis costs` aggregate usage and lease estimates; `struaxis doctor` reports lease diagnostics.
- **S3-compatible object store (optional `[http]`):** `ObjectStore` protocol, `S3Config`/`S3ObjectStore` with stdlib AWS SigV4 signing, path-style default, prefix keys, put/get/head/exists/delete and ListObjectsV2 pagination guards; adds multipart uploads (`multipart_threshold` default 8 MiB, `part_size` default 8 MiB, minimum 5 MiB, abort on failure), streaming atomic `get_file`, inclusive `get_range` with 206/`Content-Range` validation, and numeric `Retry-After` handling.
- **Provider batch APIs (optional `[http]`):** shared `BatchRequest`, `BatchJob`, `BatchResult`, `BatchProvider`, status normalization and errors plus `OpenAIBatchProvider`, `AnthropicBatchProvider` and `GeminiBatchProvider`. Adds `attach`/`resume`, `attached_batch_id`/`batch_id`, optional `ledger`/`run_id`/`node_name`, idempotent lifecycle events (`batch_submitted`, `batch_attached`, `batch_completed`/`failed`/`canceled`/`expired`, `batch_usage_recorded`), one aggregate usage row per completed batch on `results()`, per-million pricing, budget preflight/recording, and `BatchExecutor` with `resume`/`resume_from_event`.
- **Kubernetes Job backend (optional `[k8s]`):** `KubernetesJobConfig`, `KubernetesJob` and `KubernetesJobBackend` with lazy client import, dict manifests, submit/get/list/wait/logs/cancel/delete, terminal Complete/Failed detection and secret-safe errors. Adds `env_from_secrets`, `env_from_config_maps`, `volumes`, `volume_mounts`, `node_selector`, `tolerations`, `affinity`, `priority_class_name` and per-call overrides with validation.
- **Secrets:** dependency-free `EnvSecrets`, `FileSecrets` (JSON and dotenv), `CommandSecrets` and `ChainedSecrets` behind a common `get`/`maybe_get`/`has` interface with redacted errors/reprs and missing-only chain fallthrough.
- **Hugging Face Hub (optional `[hf]`):** `HuggingFaceConfig`/`HuggingFaceHubClient` for repo info, snapshot and single-file downloads, SHA-256 verification, explicit single-file uploads, request-time token lookup and `.cache`-free snapshot manifests.
- **Webhook notifier (optional `[http]`):** `WebhookConfig`/`WebhookNotifier` for generic, Slack and Discord formats with call-time URL env lookup, redaction, retries/backoff/`Retry-After`, best-effort `notify` and raising `notify_or_raise`.
- **Data-quality and admission gates:** dependency-free schema subset, frozen-file `HashLockGate`, `LicenseRegistryGate`, normalized/n-gram `OverlapGate`, `PiiGate`/`scan_pii` with masked previews and `DedupGate`/`NearDuplicateGate` with exact and verified Jaccard matching; all return `GateResult` and raise `GateRejected`.
- **Observability:** `ObservabilityAdapter` with redaction and `fail_open`, `MemorySink`/`JsonlSink`, record/handle models and optional `OpenTelemetryObserver` (`[otel]`).
- **AI presets:** `make_schema_gate_node`, `make_overlap_gate_node`, `make_hash_lock_gate_node`, `make_pii_gate_node`, `make_dedup_gate_node`, `make_teacher_batch_node` and `make_command_node`.
- **CLI and plugins:** `struaxis` and `python -m struaxis` expose `init`, `plan`, `validate`, `run`, `explain`, `status`, `resume`, `logs`, `graph`, `export`, `gc`, `costs`, `clean`, `doctor`, `plugins`, `completion`, `instances` and `runpod`; TOML/JSON configs, `module:callable` or `struaxis.pipelines` plugin factories, `--input name=value`/`@file`/`:=json`, selectors, export/GC/costs flags and shell completion scripts for bash/zsh/fish/PowerShell. `struaxis.executors` entry points feed CLI runs; `struaxis plugins` lists pipelines, executors and adapters without importing plugin code.
- **Examples and docs:** new `examples/map_pipeline.py` and updated examples index; rewritten `README.md`, `docs/quickstart.md`, `docs/design.md`, `docs/adapters.md`; new `docs/recipes.md`, `docs/index.md`, `docs/examples.md`, `AGENTS.md` and `mkdocs.yml` (built-in readthedocs theme, no third-party plugins).
- **Tests:** reorganized under `tests/{core,runtime,adapters,ai,cli}` with `tests/README.md`, offline adapter tests and optional-dependency skip/missing-package coverage.
- **Project surface:** packaging metadata with `http`/`hf`/`k8s`/`otel`/`all`/`dev` extras, contributing/security/code-of-conduct policies, issue/PR templates, Dependabot, CI matrix, CodeQL and PyPI Trusted Publishing workflow.

### Changed

- **Cache keys:** schema bumped from v1 to `struaxis-node-v2`; keys now include `source_files`, `config_files`, `env_keys`, `timeout_seconds` and map input/output names. Existing caches from earlier checkouts miss once and recompute.
- **Batch APIs:** added opt-in ledger, pricing and budget integration to the existing network-only behavior; callers that omit `ledger`/`run_id` keep the original network-only path. `results()` now records aggregate usage once when ledger-backed.
- **S3 retries:** when `max_retries` is enabled, numeric `Retry-After` headers now override backoff; `put_file` switches to multipart at `multipart_threshold` and `get_file` streams when the HTTP client supports it.
- **Teacher budgets and usage:** local-only accounting now has a ledger-backed persistent guard; provider cache token counters are parsed and retained as usage metadata without changing prompt/completion pricing.
- **Docs and examples:** quickstart, design, adapter reference and README were rewritten for the 1.0 surface; the docs site and contributor notes were added, and the examples index now includes the key-free map example.

## [0.1.0] - 2026-12-27

### Added

- **Core runtime:** `@struaxis.node`, `Pipeline`, explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`/relaxed failure handling, cancellation tokens, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`) and typed errors.
- **Artifacts and ledger:** local CAS + reference artifacts and a SQLite run/usage/lease/LLM-cache ledger.
- **Teacher, Vast.ai and Runpod adapters** plus schema/hash-lock/license/overlap gates, AI presets, CLI and initial project surface.

[Unreleased]: https://github.com/Kyaxris-Labs/Struaxis/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Kyaxris-Labs/Struaxis/releases/tag/v1.0.0
[0.1.0]: https://github.com/Kyaxris-Labs/Struaxis/releases/tag/v0.1.0
