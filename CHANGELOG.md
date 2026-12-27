# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes that land on `main` after v1.0.0 will be listed here.

## [1.0.0] - 2026-12-27

First stable release. The stdlib-only core and optional first-party adapters are
documented in `README.md`, `docs/design.md`, `docs/quickstart.md` and
`docs/adapters.md`.

### Added

- **Core runtime:** `@struaxis.node`, `Pipeline`, explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`/relaxed failure handling, cancellation tokens, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`) and typed errors.
- **Artifacts:** atomic local content-addressed store (`<home>/artifacts/sha256/<first2>/<sha256>`), `ArtifactRef`, reference artifacts for large workspace files, integrity verification and materialization.
- **SQLite ledger:** WAL mode, versioned migrations, thread-safe store and tables for runs, node runs, attempts, artifacts, outputs, events, usage, leases, cached LLM responses; `reopen_run`, `reset_node_run`, `delete_run` and integrity checks.
- **Engine:** content-derived cache keys, cache hits only with valid outputs, forced/no-cache reruns, resume in the same run with drift detection, retry/backoff for `RetryableError`, redacted logs/events/errors, parallel node execution and subprocess worker protocol (`python -m struaxis._worker`).
- **Executors:** inline local, subprocess worker, `ThreadPool`/`AsyncPool` helpers and generic SSH remote job runner (`SSHRemoteBackend`, `RemoteJobRunner`) with detached jobs, heartbeat/status polling, incremental logs, timeouts, cancellation and cleanup.
- **Teacher adapter (optional `[http]`):** async OpenAI-compatible `chat/completions` client, bounded `complete_many`, request-level cache in the ledger, retries honoring `Retry-After`, usage/cost accounting and secret-safe errors.
- **Native teacher providers (optional `[http]`):** `AnthropicTeacher` (Messages API, `x-api-key`, configurable defaults, system-message lifting, `anthropic-version: 2026-10-21`) and `GeminiTeacher` (`generateContent`, `x-goog-api-key`, system instructions and generation-config normalization), sharing cache, retry, ledger and budget machinery.
- **Teacher budget guard:** `TeacherBudgetPolicy`, `TeacherBudgetDecision`, `TeacherBudgetError` and `TeacherBudgetGuard` with thread-safe local preflight/record/snapshot/reset, optional spend/request/token caps, cache hits excluded from budget and safe denial when a hard spend cap has unknown cost.
- **Vast.ai adapter (optional `[http]`):** instance list/get/start/stop, credit/balance query, wait-ready, `BudgetPolicy`, `VastCreditGuard` preflight/runtime/enforce/safe start/stop guardrails and optional ledger leases.
- **Runpod adapter (optional `[http]`):** Runpod v2 REST lifecycle client (`account`/`get_balance`, paginated `list_pods`, `get_pod`, `pod_action`/`start_pod`/`stop_pod`/`restart_pod`, `terminate_pod`, `wait_ready`) with lazy `httpx`, request-time `RUNPOD_API_KEY` lookup, redacted errors, optional ledger leases, `RunpodGuardPolicy`, `RunpodBalanceGuard` and `struaxis runpod` CLI commands.
- **S3-compatible object store (optional `[http]`):** `ObjectStore` protocol, `S3Config`/`S3ObjectStore` with stdlib AWS SigV4 signing, path-style default, prefix keys, whole-object put/get/head/exists/delete, ListObjectsV2 pagination guards, redacted errors and retries disabled by default.
- **Secret backends (stdlib):** `EnvSecrets`, `FileSecrets` (JSON and dotenv), `CommandSecrets` and `ChainedSecrets` behind a common `get`/`maybe_get`/`has` protocol with redacted errors/reprs and missing-only chain fallthrough.
- **Provider batch APIs (optional `[http]`):** shared `BatchRequest`, `BatchJob`, `BatchResult`, `BatchProvider`, status normalization and errors plus `OpenAIBatchProvider` (JSONL file batches), `AnthropicBatchProvider` (Message Batches with configurable `anthropic_version`) and `GeminiBatchProvider` (inline `batchGenerateContent` only; file-based/embeddings unsupported); completed-batch results and terminal `wait()` semantics, no ledger integration.
- **Kubernetes Job backend (optional `[k8s]`):** `KubernetesJobConfig`, `KubernetesJob` and `KubernetesJobBackend` with lazy client import, plain dict manifests, submit/get/list/wait/logs/cancel/delete, terminal Complete/Failed condition detection, configurable `job_label` and redacted env/kubeconfig errors.
- **Hugging Face Hub adapter (optional `[hf]`):** `HuggingFaceConfig`/`HuggingFaceHubClient` for repo info, snapshot and single-file downloads, SHA-256 verification, explicit single-file uploads, request-time token lookup, anonymous reads passing `token=False`, and `.cache`-free snapshot manifests.
- **Webhook notifier (optional `[http]`):** `WebhookConfig`/`WebhookNotifier` for generic, Slack and Discord formats with call-time URL env lookup, URL/header/body redaction, retries/backoff/`Retry-After`, best-effort `notify` and raising `notify_or_raise`.
- **Data-quality gates (stdlib):** `PiiGate`/`scan_pii`/`PiiFinding` with masked previews and custom patterns; `DedupGate`/`NearDuplicateGate` with exact and verified word n-gram Jaccard near-duplicate detection; neither includes raw text/PII in errors.
- **Observability:** `ObservabilityAdapter` with redaction and `fail_open` semantics, `MemorySink`/`JsonlSink`, record/handle models, and optional `OpenTelemetryObserver` behind `[otel]`.
- **Admission gates:** dependency-free schema subset, frozen-file `HashLockGate`, `LicenseRegistryGate`, normalized/ngram `OverlapGate`, plus the PII and dedup gates; all return `GateResult` and raise `GateRejected`.
- **AI presets:** `make_schema_gate_node`, `make_overlap_gate_node`, `make_hash_lock_gate_node`, `make_pii_gate_node`, `make_dedup_gate_node`, `make_teacher_batch_node` and `make_command_node`.
- **CLI `struaxis`:** `plan`, `run`, `status`, `resume`, `logs`, `clean`, `graph`, `doctor`, `instances` and `runpod`; TOML/JSON config with `module:callable` factories and `name=value`/`@file`/`:=json` inputs.
- **Examples and docs:** runnable `hello_pipeline.py`, `teacher_batch.py`, `remote_gpu.py`, `vast_lifecycle.py` and `runpod_lifecycle.py`; README, quickstart, design, adapter guide and examples index covering all first-party adapters.
- **Tests:** reorganized under `tests/{core,runtime,adapters,ai,cli}` with `tests/README.md`, offline adapter tests and optional-dependency skip/missing-package coverage.
- **Project surface:** packaging metadata with `http`/`hf`/`k8s`/`otel`/`all`/`dev` extras, contributing/security/code-of-conduct policies, issue/PR templates, Dependabot, CI matrix (Ubuntu/Windows × Python 3.11–3.13, ruff, mypy, build/twine, core-minimal without optional extras), CodeQL and PyPI Trusted Publishing workflow.

## [0.1.0] - 2026-12-27

### Added

- **Core runtime:** `@struaxis.node`, `Pipeline`, explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`/relaxed failure handling, cancellation tokens, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`) and typed errors.
- **Artifacts and ledger:** local CAS + reference artifacts and a SQLite run/usage/lease/LLM-cache ledger.
- **Teacher, Vast.ai and Runpod adapters** plus schema/hash-lock/license/overlap gates, AI presets, CLI and initial project surface.

[Unreleased]: https://github.com/Kyaxris-Labs/Struaxis/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Kyaxris-Labs/Struaxis/releases/tag/v1.0.0
[0.1.0]: https://github.com/Kyaxris-Labs/Struaxis/releases/tag/v0.1.0
