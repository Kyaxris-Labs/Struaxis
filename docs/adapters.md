# Adapters

Struaxis keeps a strict boundary between the stdlib-only core, optional first-party adapters, and model-specific consuming projects. [`design.md`](design.md) describes the architecture; this guide maps it to the shipped v0.1 APIs.

## Boundaries and optional imports

```text
src/struaxis/
  core/        nodes, pipelines, graph validation, contexts, errors, type markers
  artifacts/   ArtifactRef, content-addressed store, reference artifacts, normalization
  ledger/      SQLite schema and run/attempt/artifact/usage/lease ledger
  runtime/     scheduler/cache/resume engine, subprocess worker protocol
  adapters/
    executors/ local primitives, async/thread pools, SSH remote job runner
    teacher/   async OpenAI-compatible client with cache/usage/cost ledger
    vast/      Vast.ai lifecycle client and budget/credit guardrails
    gates/     schema, frozen-hash, license registry, overlap gates
  ai/          generic gate, command and teacher-batch node factories
  cli/         plan/run/status/resume/logs/clean/graph/doctor/instances
```

- `pip install struaxis` has **zero third-party dependencies**. Everything except the teacher/Vast clients works without extras.
- The teacher and Vast.ai clients import `httpx` lazily and raise `AdapterUnavailableError` with `pip install "struaxis[http]"` when it is missing.
- Core and `ai/` contain no model or vendor identities; consuming projects supply model names, commands, paths and prompts via config.
- Secrets stay in environment variables. Config holds only the variable name (`api_key_env`, `VAST_API_KEY`).

| Extra | Installs | Enables |
| --- | --- | --- |
| none | stdlib only | core, artifacts, ledger, runtime, stdlib executors, gates, AI presets, CLI |
| `http` | `httpx>=0.27` | teacher + Vast.ai adapters |
| `all` | `httpx>=0.27` | runtime extras |
| `dev` | pytest, pytest-cov, ruff, mypy | development (no `httpx`) |

## Executors

Node `executor` is `"local"` (default), `"subprocess"`, or a custom key passed through `Engine(executors={...})`.

- **Local** runs `fn(ctx, inputs, config)` in a scheduler thread. Parallel nodes are bounded by `max_parallel`; nodes sharing any `resources` string never overlap.
- **Subprocess** launches `python -m struaxis._worker` with stdin JSON and a result file. The node function must be importable from its module/qualname (module-level, not a local closure); `sys.path` is propagated via `PYTHONPATH`. Stdout/stderr are appended to the redacted attempt log. Subprocess exits without a result file fail the node; `RetryableError` in the worker is reported as retryable.
- **Pools** (`struaxis.adapters.executors`): `ThreadPool`, `AsyncPool`, `run_thread_pool`, `run_async_batch` provide bounded, order-preserving concurrency for custom executor adapters or node code.
- **SSH remote job runner** (`SSHRemoteBackend` + `RemoteJobRunner`): starts a detached job with heartbeat/exit-code files under `~/.struaxis/jobs/<job_id>`, polls status, streams incremental logs, enforces timeout and heartbeat-loss detection, supports `should_cancel`, cancels and cleans up in `finally`. `LocalSubprocessTransport` and injected transports make it testable offline.

```python
@struaxis.node(
    name="build_corpus",
    version="1",
    inputs={"records": File},
    outputs={"corpus": File, "manifest": JSON},
    config_keys=["data.paths", "family_cap"],
    executor="local",
    retries=0,
    cache=True,
    resources=["cpu:data"],
)
def build_corpus(ctx, inputs, config):
    return {"corpus": ctx.output_path("corpus"), "manifest": {"ok": True}}
```

Retries apply only to `RetryableError` up to `retries` (exponential backoff with jitter from the node's `RetryPolicy`). Cancellation is cooperative for local nodes and terminates subprocess workers; `<home>/logs/<run_id>/<node>.log` stores redacted logs and `Engine.cancel(run_id)` requests cancellation for an active run.

## Teacher adapter

`struaxis.adapters.teacher` provides:

- `TeacherConfig(model, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY", concurrency=8, timeout=60.0, max_retries=3, backoff_base=0.5, backoff_max=8.0, default_params={...}, provider="openai-compatible", input_cost_per_million=None, output_cost_per_million=None)`.
- `TeacherRequest(messages, params={}, request_id=None)` and `TeacherResponse(request_id, content, model, usage, cost_usd, request_hash, cached, finish_reason)`.
- `OpenAICompatibleTeacher(config, ledger=None, run_id=None, node_name=None, client=None, ...)`:
  - `await complete(messages_or_request)` / `await complete_many(requests, concurrency=None, return_exceptions=False)` — bounded concurrency, order preserving, fail-fast cancellation.
  - Response cache in `ledger.llm_responses` keyed by canonical request hash (`base_url + model + messages + merged params`); cache hits skip HTTP and credentials, return `cached=True`, `cost_usd=0.0`.
  - Retries on timeouts, transport errors and HTTP 408/425/429/5xx with exponential backoff and numeric `Retry-After`.
  - Records `ledger.record_usage(...)` with prompt/completion tokens and cost when prices are configured (cost is `0.0` otherwise).
  - API keys are looked up from `os.environ[api_key_env]` at request time and never logged or embedded in errors/reprs.
  - `aclose()` / `async with` closes owned HTTP clients only.

```python
from struaxis.adapters.teacher import OpenAICompatibleTeacher, TeacherConfig, TeacherRequest

teacher = OpenAICompatibleTeacher(
    TeacherConfig(model="your-model", base_url="https://api.example.com/v1", api_key_env="TEACHER_API_KEY"),
    ledger=ledger,
    run_id=run_id,
    node_name="author",
)
responses = await teacher.complete_many([TeacherRequest(messages=[{"role": "user", "content": "..."}])])
await teacher.aclose()
```

## Vast.ai adapter

`struaxis.adapters.vast`:

- `VastClient(api_key_env="VAST_API_KEY", base_url="https://console.vast.ai/api/v0", client=None, ledger=None)`:
  `account()`, `get_credit()`, `list_instances()`, `get_instance(id)`, `start_instance(id)`, `stop_instance(id)`, `wait_ready(id, timeout=..., poll_interval=...)`, `close()` / context manager.
  Key is read from the env var at request time; API errors are redacted and never include the key.
- `BudgetPolicy(min_credit_usd=5.0, max_hourly_usd=2.0, max_runtime_hours=6.0, max_total_usd=None)`.
- `VastCreditGuard(client, policy, ledger=None)` with `GuardDecision(allowed, reasons, credit_usd, hourly_cost_usd, estimated_max_cost_usd)`:
  - `preflight(instance_id=None, hourly_cost=None)` / `require_preflight(...)`: checks minimum credit, hourly cap and estimated max cost. Never starts an instance.
  - `safe_start(instance_id, hourly_cost=None)`: starts only if preflight allows; denied calls never invoke `start_instance`; successful starts update lease metadata when a ledger is supplied.
  - `runtime_check(elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: local budget/runtime evaluation.
  - `enforce_runtime(instance_id, elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: stops the instance (and releases its lease) when a limit is violated.
  - `safe_stop(instance_id)`: stops and releases the lease.
- CLI: `struaxis instances credit|list|start <id>|stop <id>`; `start` accepts `--min-credit`, `--max-hourly`, `--max-runtime-hours`, `--max-total`.
- Guardrails are client-side safety rails, not a billing guarantee.

## Gates

Dependency-free gates in `struaxis.adapters.gates`. Each `.check(...)` returns `GateResult(gate, accepted, errors, stats)`; `.require(...)` raises `GateRejected` on failure.

| Gate | API | What it enforces |
| --- | --- | --- |
| Schema subset | `SchemaGate(schema)`, `validate_schema(value, schema)` | `type` (incl. lists), `required`, `properties`, `additionalProperties`, `items`, `enum`, `const`, string/number/array/object limits, `pattern`, `uniqueItems` |
| Frozen hash lock | `HashLockGate(expected, base_dir=...)`, `load_hash_manifest(path)` | Files exist and match expected SHA-256 digests; read-only |
| License registry | `LicenseRegistryGate(sources, allowed=("MIT","Apache-2.0"), required_fields=..., statuses=("active",))` | Active sources carry allowed licenses and required provenance fields; no active sources is rejected |
| Overlap | `OverlapGate(forbidden, candidate_text_fields=("text",), forbidden_text_fields=None, id_field="id", ngram_size=5, jaccard_threshold=None)` | Exact normalized text overlap; optional n-gram Jaccard near-duplicate threshold |

Gate nodes built with `make_*_gate_node` set `cache=False` so frozen-hash/overlap admission checks always execute.

## AI presets

`struaxis.ai.nodes` exposes generic node factories (no model identities):

- `make_schema_gate_node(schema, name="schema_gate")` — validates JSON `{ "value": ... }` input, returns `{value, report}` or fails with `GateRejected`.
- `make_overlap_gate_node(forbidden_records, ..., name="overlap")` — validates candidates list, returns `{candidates, report}` or fails.
- `make_hash_lock_gate_node(expected, base_dir=None, name="hash_lock")` — verifies frozen files every run, returns `{report}`.
- `make_teacher_batch_node(name="teacher_batch")` — reads config `teacher` (TeacherConfig fields + `api_key_env`), takes JSON `{requests: [{messages, params?, request_id?}]}`, returns `{responses, usage}`. Uses ledger usage/caching when `ledger` is in context adapters (the Engine provides it).
- `make_command_node(name=..., argv=[...], outputs={...}, output_paths={...}, inputs={}, config_keys=[...])` — runs an external program (training/eval/corpus/archive step) with `{workspace}`, `{home}`, `{run_id}`, `{config[key]}` templates, logs redacted stdout/stderr, and returns declared output files. Default node version hashes the command/output templates; pass explicit `version=` or bump config when external dependencies change.

## Custom adapters

1. Keep code outside `struaxis.core`/`struaxis.ai` (e.g. `myproject/adapters/embed.py`).
2. Lazy-import optional dependencies and translate missing packages/config into `AdapterUnavailableError`.
3. Raise `RetryableError` only for transient failures; use `NodeExecutionError` for permanent failures and `GateRejected` for admission refusals.
4. Store env var names, never resolved secrets. Use `struaxis.redaction` helpers and `ctx.logger`.
5. Use `ctx.artifacts`, `ctx.output_path(name)`, `ctx.reference_output(name)`, `ctx.home`, `ctx.workspace`, `ctx.workdir`.
6. Declare exclusive `resources` for devices/hosts/accounts; make side effects idempotent or reconcilable; clean up in `finally`.
7. Record paid usage through `ledger.record_usage(...)`.
8. Test offline with mock transports, synthetic data and no network.

Attach project adapters through `Engine(adapters={"embed": adapter})` and read them with `ctx.get_adapter("embed")`; use `Engine(executors={"myexec": callable})` for custom executors.

## Model-specific pipelines

Keep model families, tokenizer rules, prompts, training commands and evaluation sets in the consuming project (for example `s1sec`):

- Define `@struaxis.node` functions in your package with explicit `version` and `config_keys`.
- Keep model names/endpoints in TOML/config; credentials behind env var names.
- Resolve paths from config; mark large in-place files with `reference_output(name)`.
- Bump `version` (or derive it from external script hashes) when non-Python dependencies change.
- Register pipeline factories as `module:callable` consumed by `struaxis run --config project.toml`.
