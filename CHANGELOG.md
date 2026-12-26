# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Changes that land on `main` after v0.1.0 will be listed here.

## [0.1.0] - 2026-12-27

### Added

- **Core runtime:** `@struaxis.node`, `Pipeline`, explicit input bindings, plan-time DAG validation, deterministic topological scheduling up to `max_parallel`, exclusive resource locks, `fail_fast`/relaxed failure handling, cancellation tokens, typed markers (`File`, `JSON`, `Value`, `Artifact`, `Text`) and typed errors.
- **Artifacts:** atomic local content-addressed store (`<home>/artifacts/sha256/<first2>/<sha256>`), `ArtifactRef`, reference artifacts for large workspace files, integrity verification and materialization.
- **SQLite ledger:** WAL mode, versioned migrations, thread-safe store and tables for runs, node runs, attempts, artifacts, outputs, events, usage, leases, cached LLM responses; `reopen_run`, `reset_node_run`, `delete_run` and integrity checks.
- **Engine:** content-derived cache keys, cache hits only with valid outputs, forced/no-cache reruns, resume in the same run with drift detection, retry/backoff for `RetryableError`, redacted logs/events/errors, parallel node execution and subprocess worker protocol (`python -m struaxis._worker`).
- **Executors:** inline local, subprocess worker, `ThreadPool`/`AsyncPool` helpers and generic SSH remote job runner (`SSHRemoteBackend`, `RemoteJobRunner`) with detached jobs, heartbeat/status polling, incremental logs, timeouts, cancellation and cleanup.
- **Teacher adapter (optional `[http]`):** async OpenAI-compatible `chat/completions` client, bounded `complete_many`, request-level cache in the ledger, retries honoring `Retry-After`, usage/cost accounting and secret-safe errors.
- **Vast.ai adapter (optional `[http]`):** instance list/get/start/stop, credit/balance, wait-ready, `BudgetPolicy`, `VastCreditGuard` preflight/runtime/enforce/safe start/stop guardrails and optional ledger leases.
- **Gates:** dependency-free schema subset, frozen-file `HashLockGate`, `LicenseRegistryGate`, normalized/ngram `OverlapGate`; all return `GateResult` and raise `GateRejected`.
- **AI presets:** `make_schema_gate_node`, `make_overlap_gate_node`, `make_hash_lock_gate_node`, `make_teacher_batch_node`, `make_command_node`.
- **CLI `struaxis`:** `plan`, `run`, `status`, `resume`, `logs`, `clean`, `graph`, `doctor`, `instances`; TOML/JSON config with `module:callable` factories and `name=value`/`@file`/`:=json` inputs.
- **Examples:** runnable `hello_pipeline.py`, `teacher_batch.py`, `remote_gpu.py`, `vast_lifecycle.py`.
- **Project surface:** README, quickstart, adapter guide, contributing/security/code-of-conduct policies, issue/PR templates, Dependabot, CI matrix (Ubuntu/Windows × Python 3.11–3.13, ruff, mypy, build/twine, core-minimal without `httpx`), CodeQL and PyPI Trusted Publishing workflow.

[Unreleased]: https://github.com/Kyaxris-Labs/Struaxis/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Kyaxris-Labs/Struaxis/releases/tag/v0.1.0
