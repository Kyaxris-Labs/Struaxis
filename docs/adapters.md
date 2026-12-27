# Adapters

Struaxis keeps a strict boundary between the stdlib-only core, optional first-party adapters and model-specific consuming projects. [`design.md`](design.md) covers the runtime contracts; this guide maps the v1.0 adapter APIs and their caveats. Complete runnable snippets are in [`recipes.md`](recipes.md), including provenance export and CAS garbage collection.

## Boundaries and optional imports

```text
src/struaxis/
  core/          nodes, pipelines, graph validation, contexts, errors, type markers
  artifacts/     ArtifactRef, content-addressed store, reference artifacts, normalization
  ledger/        SQLite schema, migrations, run/attempt/output/event/usage/lease ledger
  runtime/       engine.py (cache/resume, explain, selection, timeouts), map_runner.py,
                 provenance.py (verify/export/GC), worker.py (subprocess protocol)
  config.py      TOML/JSON config and CLI input parsing
  redaction.py   redaction helpers
  costs.py       read-only cost_report over usage and leases
  plugins.py     entry point discovery
  adapters/
    lifecycle.py     provider-agnostic ledger leases, TTL, expiry, spend estimates
    executors/       local primitives, async/thread pools, SSH remote job runner
    teacher/         OpenAI-compatible, Anthropic and Gemini clients, budget guards, cache/usage ledger
    vast/            Vast.ai lifecycle client and budget/credit guardrails
    runpod/          Runpod v2 lifecycle client and balance/budget guardrails
    object_store/    object-store protocol and S3-compatible client (stdlib SigV4 + httpx)
    secrets/         Env, File, Command and Chained secret backends
    batch/           provider batch clients, base framework and BatchExecutor
    k8s/             Kubernetes Batch v1 Job backend
    huggingface/     Hugging Face Hub repo info, downloads and uploads
    notify/          generic, Slack and Discord webhook notifier
    gates/           schema, hash-lock, license registry, overlap, PII and dedup gates
    observability/   events/metrics/spans facade, JSONL/memory sinks, OpenTelemetry bridge
  ai/            generic gate, command and teacher-batch node factories
  cli/           main.py (CLI commands), completion.py (shell completion scripts)
```

`pip install struaxis` has no third-party dependencies. Core, artifacts, ledger, runtime, stdlib executors, gates (including PII/dedup), secret backends, AI presets, JSONL/memory observability and the CLI work without extras. Optional dependencies load lazily and raise `AdapterUnavailableError` with the matching install hint:

| Extra | Installs | Enables |
| --- | --- | --- |
| none | stdlib only | core, map nodes, cache/explain/provenance/GC, artifacts, ledger, runtime, stdlib executors, gates, secret backends, AI presets, JSONL/memory observability, CLI |
| `http` | `httpx>=0.27` | teacher (OpenAI-compatible, Anthropic, Gemini), Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier |
| `hf` | `huggingface_hub>=0.27` | Hugging Face Hub adapter |
| `k8s` | `kubernetes>=30` | Kubernetes Job backend |
| `otel` | `opentelemetry-api>=1.25` | OpenTelemetry observer |
| `all` | all runtime extras above | every runtime extra |
| `dev` | pytest, pytest-cov, ruff, mypy | development tooling (no runtime extras) |

`core/` and `ai/` contain no model or vendor identities; projects supply model names, commands, paths and prompts through config. Secrets stay behind environment variable names or explicit secret backends: `api_key_env`, `[run].secrets_env`, `VAST_API_KEY`, `RUNPOD_API_KEY`, `HF_TOKEN`, `STRUAXIS_WEBHOOK_URL`, AWS credential variables.

## Executors and node timeouts

Node `executor` is `"local"` (default), `"subprocess"`, or a custom key passed through `Engine(executors={...})` or discovered from a `struaxis.executors` plugin by the CLI.

- **Local** runs `fn(ctx, inputs, config)` in a scheduler thread. Parallel nodes are bounded by `max_parallel`; nodes sharing any `resources` string never overlap.
- **Subprocess** launches `python -m struaxis._worker` with stdin JSON and a result file. The node function must be importable from its module and qualname (module-level, not a local closure); `sys.path` propagates through `PYTHONPATH`. Stdout/stderr append to the redacted attempt log. A worker that exits without a result file fails the node; `RetryableError` in the worker is reported as retryable.
- **Map nodes** (`@map_node`) run only on the local executor. They bound per-item concurrency with `max_concurrency` (default 4) and keep results in input order. Per-item results are cached under `<home>/map_cache`; see [`quickstart.md`](quickstart.md) and [`design.md`](design.md).
- **Pools** (`struaxis.adapters.executors`): `ThreadPool`, `AsyncPool`, `run_thread_pool` and `run_async_batch` provide bounded, order-preserving concurrency for custom executor adapters or node code.
- **SSH remote job runner** (`SSHRemoteBackend` + `RemoteJobRunner`): starts a detached job with heartbeat/exit-code files under `~/.struaxis/jobs/<job_id>`, polls status, streams incremental logs, detects timeout and heartbeat loss, supports `should_cancel`, cancels and cleans up in `finally`. `LocalSubprocessTransport` and injected transports make it testable offline.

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
    source_files=["src/etl/*.py"],
    config_files=["config/corpus.toml"],
    env_keys=["CORPUS_MODE"],
    timeout_seconds=600,
)
def build_corpus(ctx, inputs, config):
    return {"corpus": ctx.output_path("corpus"), "manifest": {"ok": True}}
```

Retries apply only to `RetryableError` up to `retries` (or `retry_policy=RetryPolicy(...)`), with exponential backoff and jitter. `timeout_seconds` must be positive and finite, or `None`, and bounds each attempt. For local, custom and map nodes the engine waits on a daemon thread, stops waiting at the deadline and raises `NodeTimeoutError` (a `RetryableError`), but Python can't kill the thread, so the callable may keep running in the background. For subprocess nodes the worker is terminated, then killed after 2 seconds if needed, and the error says the subprocess was terminated. Cancellation is cooperative for local nodes and terminates subprocess workers. `<home>/logs/<run_id>/<node>.log` stores redacted logs; `Engine.cancel(run_id)` requests cancellation for an active run.

## Teacher adapter and budget guard

`struaxis.adapters.teacher` provides:

- `TeacherConfig(model, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY", concurrency=8, timeout=60.0, max_retries=3, backoff_base=0.5, backoff_max=8.0, default_params={...}, provider="openai-compatible", input_cost_per_million=None, output_cost_per_million=None)`.
- `TeacherRequest(messages, params={}, request_id=None)` and `TeacherResponse(request_id, content, model, usage, cost_usd, request_hash, cached=False, finish_reason=None, cached_tokens=None, cache_creation_tokens=None)`.
- `OpenAICompatibleTeacher(config, *, ledger=None, run_id=None, node_name=None, client=None, sleep=None, jitter=None, environ=None, budget=None, cache=None)`:
  - `await complete(messages_or_request, *, params=None, request_id=None)` and `await complete_many(requests, *, concurrency=None, return_exceptions=False)`: bounded concurrency, order preserved, fail-fast cancellation unless `return_exceptions=True`.
  - Response cache in `ledger.llm_responses`, keyed by canonical request hash (`base_url`, `model`, messages and merged params). Local cache hits skip HTTP, credential lookup and budget accounting, return `cached=True` and `cost_usd=0.0`, and keep the original usage counters (including prompt-cache counters) from the cached response. If `cache=` is used instead of `ledger=`, both must be the same object if both are passed.
  - Retries cover timeouts, transport errors and HTTP 408/425/429/5xx. A finite, non-negative numeric `Retry-After` is honored verbatim (not capped or jittered); non-numeric values, including HTTP dates, are ignored. Otherwise the delay is `min(backoff_max, backoff_base * 2**attempt) * (1 + jitter())`, capped at `backoff_max`.
  - Records `ledger.record_usage(...)` with prompt/completion tokens and cost when both prices are configured (cost is `0.0` otherwise). Cache hits record a usage row with `cached=True`, zero tokens and zero cost, keeping cache counters in metadata.
  - API keys come from `os.environ[api_key_env]` at request time (or injected `environ`) and never appear in logs, errors or reprs.
  - `aclose()` / `close()` / `async with` close owned HTTP clients only.
- All three teacher clients accept an optional `budget=TeacherBudgetGuard(...)` (or persistent guard). Cache hits return before credentials, HTTP and budget, so they don't consume budget. Uncached requests run one budget preflight before credentials/HTTP and record the successful response once afterward.

### Prompt-cache token counters

`TeacherResponse.usage` always has `prompt_tokens`, `completion_tokens` and `total_tokens`. Providers that report prompt-cache usage also get normalized keys, mirrored on `TeacherResponse.cached_tokens` and `TeacherResponse.cache_creation_tokens`:

- Cached prompt tokens come from `cached_tokens`, `cache_read_input_tokens` or `cachedContentTokenCount`, or from OpenAI's `prompt_tokens_details.cached_tokens`. The first valid non-negative integer wins.
- Cache creation tokens come from `cache_creation_tokens` or `cache_creation_input_tokens`.
- Keys are added only when the provider reports a valid non-negative integer (booleans, negatives and non-integers are ignored). Ledger usage metadata stores `request_hash` plus whichever cache counters are present.

Pricing caveat: `cost_usd` uses only `prompt_tokens` and `completion_tokens` multiplied by `input_cost_per_million` / `output_cost_per_million`. Cache tokens are informational passthrough values, so Struaxis doesn't apply cache-read discounts or cache-creation charges. Compute a cache-adjusted cost yourself from `response.usage` if your provider bills those tokens differently. Likewise, a local response-cache hit reports `cost_usd=0.0` even though `response.usage` still shows the original token counts.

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

### Native Anthropic and Gemini providers

`AnthropicTeacher` and `GeminiTeacher` share the same async base machinery (cache, ledger usage, retries, redaction, budget, concurrency bounds, `complete`/`complete_many`, `aclose`):

- **`AnthropicTeacher(config, ...)`** targets the Anthropic Messages API.
  - Defaults applied when the generic config sentinels are untouched: `base_url="https://api.anthropic.com/v1"`, `api_key_env="ANTHROPIC_API_KEY"`, `provider="anthropic"`. Explicit values still override them.
  - Sends the key only in `x-api-key` and sends `anthropic-version: 2026-10-21`.
  - Lifts `system` messages into the top-level `system` field (text strings or text blocks joined with blank lines); `user`/`assistant` messages stay in `messages`; other roles are rejected. `max_tokens` defaults to `1024` unless supplied through `default_params` or per-request `params`.
  - `default_params` and per-request `params` pass through into the payload (`model` and `messages` stay authoritative). Text content blocks are concatenated, `stop_reason` becomes `finish_reason`, `input_tokens`/`output_tokens` map to `prompt_tokens`/`completion_tokens`, and `cache_read_input_tokens`/`cache_creation_input_tokens` normalize to `cached_tokens`/`cache_creation_tokens`.
- **`GeminiTeacher(config, ...)`** targets Gemini `generateContent`.
  - Defaults: `base_url="https://generativelanguage.googleapis.com/v1beta"`, `api_key_env="GEMINI_API_KEY"`, `provider="gemini"`.
  - Sends the key only in `x-goog-api-key`, never as a query parameter. The URL is `<base_url>/models/{model}:generateContent`; a leading `models/` is stripped.
  - System messages map to `systemInstruction`, assistant messages map to the `model` role, and user/assistant content must be text or text parts. Sampling parameters normalize into `generationConfig` (`temperature`, `top_p`/`topP`, `top_k`/`topK`, `max_tokens`/`max_output_tokens`/`max_completion_tokens` → `maxOutputTokens`, `stop`/`stop_sequences` → `stopSequences`, `n` → `candidateCount`, plus penalties, response schema and thinking config). `safety_settings`, `tools`, `tool_config`, `cached_content` and `labels` map to top-level camelCase fields; unknown params pass through.
  - Blocked or empty candidates raise `TeacherResponseError` with redacted details. Usage maps from `promptTokenCount`/`candidatesTokenCount`/`totalTokenCount`, with `cachedContentTokenCount` normalized to `cached_tokens`.

Anthropic's `anthropic-version` is fixed in the teacher client at `2026-10-21`; the provider batch API exposes it as a configurable `anthropic_version=` parameter (see below).

### Budget guard

`struaxis.adapters.teacher.budget` provides local, thread-safe, no-I/O accounting plus a ledger-backed variant:

- `TeacherBudgetPolicy(max_spend_usd=None, max_requests=None, max_input_tokens=None, max_output_tokens=None, max_total_tokens=None)`: every cap is optional; `max_spend_usd` must be a finite non-negative number, the rest positive integers. Booleans are rejected.
- `TeacherBudgetDecision(allowed, reasons, spend_usd, requests, input_tokens, output_tokens, total_tokens, estimated_cost_usd)`: current counters before the proposed request plus every denial reason.
- `TeacherBudgetError(message, decision=...)`: raised by `require_preflight` with the decision attached.
- `TeacherBudgetGuard(policy, *, input_cost_per_million=None, output_cost_per_million=None, spend_usd=0.0, requests=0, input_tokens=0, output_tokens=0, total_tokens=None, initial_*...)`:
  - `preflight(estimated_cost_usd=None, requests=1, prompt_tokens=0, completion_tokens=0)` checks every cap without mutating state; `require_preflight(...)` raises on denial.
  - A hard `max_spend_usd` cap with an unknown estimated cost denies safely rather than allowing an unbounded request.
  - `record(requests=1, prompt_tokens=0, completion_tokens=0, cost_usd=0.0)` and `record_response(usage_or_response, *, usage=..., response=..., cost_usd=None)` update counters atomically. `record_response` accepts usage mappings (`prompt_tokens` or `input_tokens`; `completion_tokens` or `output_tokens`), `TeacherResponse` objects, or mappings containing `usage`/`cost_usd`; explicit or response cost wins over guard pricing.
  - `snapshot()` returns a consistent dict; `reset()` clears counters; `spend_usd`, `requests`, `input_tokens`, `output_tokens` and `total_tokens` properties expose them.

#### PersistentTeacherBudgetGuard

`PersistentTeacherBudgetGuard(policy, *, ledger=None, run_id=None, provider=None, model=None, input_cost_per_million=None, output_cost_per_million=None, spend_usd=0.0, requests=0, input_tokens=0, output_tokens=0, total_tokens=None, initial_*...)` (alias `LedgerTeacherBudgetGuard`) keeps budgets across runs and processes:

- Constructor validation requires a ledger with `list_usage()` or `sum_usage()`; `run_id`, `provider` and `model` filters must be non-empty strings when supplied.
- On construction it reads matching ledger usage and **adds** it to any explicit initial counters (`spend_usd` or `initial_spend_usd`, etc.). Pass one or the other unless you mean to sum them.
- With `list_usage()`, rows are filtered by `run_id` (passed to `list_usage(run_id)` and rechecked), `provider` and `model`; rows with `cached=True` are skipped so local cache hits don't consume budget. With only `sum_usage()`, only the `run_id` filter works (provider/model filters raise `TeacherConfigError`), and requests are `calls - cache_hits`.
- After construction the guard is local and in-memory like the base class; it doesn't poll the ledger. When the same guard is attached to a teacher that writes usage rows to the same ledger, those rows aren't imported again, so usage isn't double-counted.
- `refresh_from_ledger()` **replaces** counters with the current matching ledger totals and returns the refreshed snapshot. It is idempotent after ledger-backed requests, but it discards local-only increments that were never persisted. Call it in a long-lived worker when other processes may add usage. Malformed ledger responses raise `TeacherConfigError` and leave counters unchanged. Calling it without a ledger raises `TeacherConfigError`.

```python
from struaxis.adapters.teacher import (
    PersistentTeacherBudgetGuard,
    TeacherBudgetPolicy,
    TeacherConfig,
    OpenAICompatibleTeacher,
)

budget = PersistentTeacherBudgetGuard(
    TeacherBudgetPolicy(max_requests=200, max_spend_usd=5.0),
    ledger=ledger,
    run_id=run_id,
    provider="openai-compatible",
    input_cost_per_million=0.15,
    output_cost_per_million=0.60,
)
teacher = OpenAICompatibleTeacher(
    TeacherConfig(
        model="your-model",
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    ledger=ledger,
    run_id=run_id,
    budget=budget,
)
# Later, after another worker may have recorded usage:
# budget.refresh_from_ledger()
```

## Vast.ai adapter

`struaxis.adapters.vast`:

- `VastClient(api_key_env="VAST_API_KEY", base_url="https://console.vast.ai/api/v0", client=None, ledger=None)`: `account()`, `get_credit()`, `list_instances()`, `get_instance(id)`, `start_instance(id)`, `stop_instance(id)`, `wait_ready(id, timeout=..., poll_interval=..., sleep=...)`, `close()` / context manager. The key is read from the env var at request time; API errors are redacted. With a ledger, start/stop record a `vast:<id>` lease (`starting`, then released as `stopped`).
- `BudgetPolicy(min_credit_usd=5.0, max_hourly_usd=2.0, max_runtime_hours=6.0, max_total_usd=None)`.
- `VastCreditGuard(client, policy, ledger=None)` with `GuardDecision(allowed, reasons, credit_usd, hourly_cost_usd, estimated_max_cost_usd)`:
  - `preflight(instance_id=None, hourly_cost=None)` / `require_preflight(...)`: checks minimum credit, hourly cap and estimated maximum cost (`hourly_cost * max_runtime_hours <= max_total_usd`). Never starts an instance.
  - `safe_start(instance_id, hourly_cost=None)`: starts only when preflight allows; denied calls never call `start_instance`; successful starts update lease metadata when a ledger is supplied.
  - `runtime_check(elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: local budget/runtime evaluation.
  - `enforce_runtime(instance_id, elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: stops the instance and releases its lease when a limit is violated.
  - `safe_stop(instance_id)`: stops and releases the lease.
  - `lease_manager(*, policy=None, manager=None) -> RemoteLeaseManager`: returns a manager whose `vast` stop callback calls `safe_stop(int(instance_id))`. Requires a guard `ledger` unless you pass an explicit `manager`; otherwise raises `RemoteLeaseError`.
  - `managed_start(instance_id, *, hourly_cost=None, ttl_seconds=None, metadata=None, lease_id=None, policy=None, manager=None)`: context manager yielding a `LeaseRecord`. It runs `require_preflight` first (a denial raises `VastCreditError` and starts nothing), verifies the stop callback, calls `start_instance`, then opens a managed lease with default ID `vast:<instance_id>`. Normal exit stops the instance and releases the lease with reason `finished`; an exception or cancellation stops it with reason `error` or `cancelled` before propagating. If opening the lease fails before it's entered, it makes a best-effort stop attempt. Effective `hourly_cost` comes from the preflight decision when not passed explicitly.
- CLI: `struaxis instances credit|list|start <id>|stop <id>`; `start` accepts `--min-credit`, `--max-hourly`, `--max-runtime-hours`, `--max-total`.
- Guardrails are client-side safety rails, not a billing guarantee.

## Runpod adapter

`struaxis.adapters.runpod` wraps the Runpod v2 REST API at `https://api.runpod.io` with the same lazy `httpx` pattern:

- `RunpodClient(api_key_env="RUNPOD_API_KEY", base_url="https://api.runpod.io", timeout=30.0, client=None, ledger=None, poll_interval=5.0)`:
  - `account()` / `get_balance()`: `GET /v2/billing/balance` returning `RunpodAccount(balance, billing_mode)`.
  - `list_pods(limit=None)`: `GET /v2/pods` with cursor pagination (`pagination.hasNextPage` / `nextCursor`, repeated-cursor and `max_pages` guards).
  - `get_pod(pod_id)`: `GET /v2/pods/{pod_id}`; 404 raises `RunpodNotFoundError`.
  - `pod_action(pod_id, action, stop_at=None)` plus `start_pod`, `stop_pod`, `restart_pod`: `POST /v2/pods/{pod_id}/action` with `{"action": ...}`. Allowed actions are `start`, `stop`, `restart`, `terminate`; `stop_at` (RFC3339) is accepted only for `start`.
  - `terminate_pod(pod_id)`: `DELETE /v2/pods/{pod_id}`.
  - `wait_ready(pod_id, timeout=300.0, poll_interval=..., sleep=...)`: polls `get_pod` until `RUNNING`; `EXITED`/`ERROR`/`TERMINATED` raise `RunpodAPIError`, timeout raises `RunpodTimeoutError`. Never starts a pod.
  - `close()` / context manager closes owned HTTP clients only. The key is read at request time; `RunpodAPIError`, `RunpodNotFoundError`, `RunpodTimeoutError` and `RunpodConfigError` never include it, and errors are redacted. With a ledger, start/stop/terminate record or release a `runpod:<pod_id>` lease (`starting`, released `stopped` or `terminated`).
- `RunpodGuardPolicy(min_balance_usd=5.0, max_hourly_usd=2.0, max_runtime_hours=6.0, max_total_usd=None, require_balance_when_postpaid=False)`.
- `RunpodBalanceGuard(client, policy, ledger=None)` with `RunpodGuardDecision(allowed, reasons, balance_usd, hourly_cost_usd, estimated_max_cost_usd, billing_mode)`:
  - `preflight(pod_id=None, hourly_cost=None)` / `require_preflight(...)`: reads balance/billing mode; checks minimum balance for `PREPAID` or unknown modes, allows `POSTPAID` below minimum unless `require_balance_when_postpaid=True`. Fetches pod hourly cost when `pod_id` is given, enforces `max_hourly_usd` and compares `hourly_cost * max_runtime_hours` with `max_total_usd`. Never starts or mutates a pod.
  - `safe_start(pod_id, hourly_cost=None)`: preflights, starts only when allowed (denied calls never call `start_pod`), and updates an active lease when a ledger is supplied.
  - `runtime_check(elapsed_hours=..., hourly_cost=..., max_spend_usd=None)` and `enforce_runtime(pod_id, ...)`: local evaluation, then stop and release on violation.
  - `safe_stop(pod_id)`: stops the pod and releases its lease.
  - `lease_manager(*, policy=None, manager=None) -> RemoteLeaseManager`: manager with a `runpod` stop callback calling `safe_stop(pod_id)`; needs guard ledger or explicit manager.
  - `managed_start(pod_id, *, hourly_cost=None, ttl_seconds=None, metadata=None, lease_id=None, policy=None, manager=None)`: same flow as Vast; denial raises `RunpodGuardError`, default lease ID is `runpod:<pod_id>`, and exit stops/releases with `finished`, `error` or `cancelled`.
- CLI: `struaxis runpod balance|list|start <pod_id>|stop <pod_id>|terminate <pod_id> --yes`; `start` accepts `--min-balance`, `--max-hourly`, `--max-runtime-hours`, `--max-total`, `--require-postpaid-balance` and `--allow-postpaid-low-balance`.
- Guardrails are client-side safety rails, not a billing guarantee.

## Remote lease lifecycle and cost report

`struaxis.adapters.lifecycle` works with any provider. A lease row in the ledger carries TTL and timing metadata, and a `RemoteLeaseManager` maps provider names to stop callbacks.

- `LeasePolicy(ttl_seconds=None, heartbeat_interval_seconds=None, auto_stop=True, max_spend_usd=None)`: frozen; TTL and heartbeat interval must be positive finite numbers, `max_spend_usd` non-negative finite, `auto_stop` a bool.
- `LeaseRecord(lease_id, provider, instance_id, status, hourly_cost=None, created_at=None, updated_at=None, released_at=None, heartbeat_at=None, expires_at=None, metadata={})`: `LeaseRecord.from_ledger(row)`, `.active`, `.to_dict()`.
- `RemoteLeaseManager(ledger, stop_callbacks=None, *, policy=None, now=None, sleep=None, clock=None)`: ledger must expose `upsert_lease`, `get_lease`, `list_leases`, `release_lease`; `stop_callbacks` maps provider -> `callable(instance_id)`. `now`/`clock` and `sleep` are injectable for tests. `RemoteLeaseError` is raised for invalid operations and redacts messages.
  - `has_stop_callback(provider)` reports whether a usable callback exists.
  - `open_lease(provider, instance_id, *, hourly_cost=None, ttl_seconds=None, metadata=None, lease_id=None, auto_stop=None)`: writes status `active` with metadata `opened_at`, `heartbeat_at`, `expires_at`, `ttl_seconds`, `heartbeat_interval_seconds`, `auto_stop`, `max_spend_usd`, `hourly_cost`. Default ID: `<provider>:<instance>`. With `auto_stop=True` (the policy default) a stop callback must be registered for that provider or opening raises. `ttl_seconds` comes from the call or policy; no TTL means `expires_at=None`.
  - `heartbeat(lease_id, *, extend_seconds=None)`: updates `heartbeat_at`; with `extend_seconds`, sets `expires_at = max(old_expiry, now) + extend_seconds`; otherwise renews by the stored `ttl_seconds` (or policy TTL when no stored TTL or expiry exists). Rejects unknown or inactive leases. `heartbeat_interval_seconds` is recorded metadata only; no background heartbeat runs.
  - `close_lease(lease_id, *, reason="finished", status="released") -> bool`: idempotent; `True` only when it closed an active lease, `False` for unknown or already-released leases. It invokes the stop callback once, persists close metadata (`reason`, `close_reason`, `closed_at`, `stopped`, `stop_attempted`, plus `stop_error` or `stop_skipped`), and releases the lease even if the callback raises. A callback failure then raises `RemoteLeaseError`; a missing callback releases the lease and records `stop_skipped="missing_stop_callback"`.
  - `managed_lease(provider, instance_id, ...)`: context manager that opens and always closes. Normal exit uses reason `finished`; exceptions use `error`; `KeyboardInterrupt`, `SystemExit`, `GeneratorExit`, `struaxis.core.errors.CancelledError` and `asyncio.CancelledError` use `cancelled`. If stopping fails while unwinding a body exception, the lease still releases and the original exception wins; on normal exit the stop failure propagates as `RemoteLeaseError`.
  - `enforce_expired(now=None)` / alias `reap_orphans(now=None)`: stops and releases every active lease with `expires_at <= now`, including active leases inserted directly into the ledger. Returns one report per expired lease with `lease_id`, `provider`, `instance_id`, `expired`, `closed`, `released`, `stopped`, `stop_attempted`, `reason="expired"`, `status`, `error`, `expires_at`, `now`, `hourly_cost` and `estimated_spend_usd`. A missing callback is recorded in `error`; a callback failure releases that lease and doesn't stop later leases. Expiry is explicit: nothing stops a lease unless a context manager exits or you call this method.
  - `estimate_spend(lease, now=None)`: accepts a `LeaseRecord`, ledger row mapping or lease ID. Returns `hourly_cost * elapsed_hours` from `opened_at`/`started_at`/`created_at` to `closed_at`/`released_at`/`ended_at` metadata (or the ledger `released_at`) or `now`; missing or non-positive cost returns `0.0`.
  - When lease metadata contains a `run_id` for an existing run, the manager records `lease_opened`, `lease_heartbeat`, `lease_closed` and `lease_expired` events on that run (with `node_name` from metadata when present). Event writes are best effort and never roll back lease state.

`struaxis.costs.cost_report(ledger, *, run_id=None, now=None)` (CLI: `struaxis costs [--run-id RUN_ID]`) produces a read-only JSON-safe report:

- `totals`: `spend_usd` (`usage_spend_usd + lease_spend_usd`), `requests`, token totals, `cached_requests`/`uncached_requests`, cached/uncached spend.
- `cached` and `uncached` buckets; `by_provider`, `by_model`, `by_run_id`, `by_node_name`.
- `usage` summary, and `leases` with `count`, `active`, `released`, `estimated_accrued_usd`/`estimated_spend_usd`, `by_provider`, `items`, `active_leases`, `released_leases`. Each lease item includes `estimated_spend_usd`, timestamps, `run_id`/`node_name`/`reason` when present, and redacted metadata.
- With `run_id`, usage rows filter to that run and leases filter to rows whose metadata `run_id` matches. Active lease estimates run to `now`; released leases stop at `closed_at`/`released_at`. `now` accepts epoch seconds, a `datetime`, an ISO string, or a callable; `generated_at` is UTC. Estimates aren't provider invoices.

`struaxis doctor` reports active and expired lease counts and IDs without reaping them. See [`recipes.md`](recipes.md) for managed lease, reap and cost-report examples.

## S3-compatible object store (`[http]`)

`struaxis.adapters.object_store` defines the `ObjectStore` protocol (`put_bytes`, `put_file`, `get_bytes`, `get_file`, `head`, `exists`, `delete`, `list`, `close`) and an S3-compatible REST client:

- `S3Config(bucket, endpoint_url=None, region="us-east-1", access_key_env="AWS_ACCESS_KEY_ID", secret_key_env="AWS_SECRET_ACCESS_KEY", session_token_env="AWS_SESSION_TOKEN", prefix="", path_style=True, timeout=60.0, now=None, multipart_threshold=8*1024*1024, part_size=8*1024*1024)`:
  - `endpoint_url` defaults to `https://s3.{region}.amazonaws.com`; custom endpoints can't embed credentials, query or fragment.
  - `path_style=True` (default) addresses `endpoint/bucket/key`; `path_style=False` uses virtual-host addressing. `prefix` prepends to object keys and list prefixes (`.` and `..` segments rejected).
  - `multipart_threshold` and `part_size` must be positive integers; `part_size` must be at least 5 MiB (`5242880` bytes). `part_size` is the chunk size for multipart uploads; `multipart_threshold` decides when `put_file` uses multipart.
  - Credentials are never stored: configured env vars are read on every request. `now` is injectable for deterministic SigV4 tests.
- `S3ObjectStore(config, client=None, sleep=None, *, max_retries=0, max_pages=1000, multipart_threshold=None, part_size=None, environ=None)`:
  - Signs requests with stdlib AWS SigV4 (SHA-256/HMAC) via `sigv4_headers`; `uri_encode`, `canonical_query_string` and `EMPTY_SHA256` are exported. `range` is included in signed headers for range requests.
  - `put_bytes(key, data, content_type=None)` sends one PUT with the full body in memory. `put_file(key, path, *, content_type=None)` sends one PUT for files smaller than `multipart_threshold`. Files at or above the threshold go through `CreateMultipartUpload`, `UploadPart` in `part_size` chunks read from disk, and `CompleteMultipartUpload` with a generated XML part list; any failure triggers a best-effort `AbortMultipartUpload` (`DELETE ?uploadId=...`). An embedded XML error in a 200 multipart completion response is treated as an error. Constructor `multipart_threshold`/`part_size` override the config values.
  - `get_bytes(key)` returns the whole object in memory. `get_file(key, path)` creates parent directories and streams the response to a temporary file in the destination directory, then atomically replaces `path`; streaming timeouts/transport errors map to `ObjectStoreTimeoutError`/`ObjectStoreError`, remove the temp file and leave an existing target untouched. If the client lacks `stream()`, it falls back to the whole-bytes request path. Mid-stream failures aren't retried; pre-stream request errors follow the retry policy.
  - `get_range(key, start, end)` returns the **inclusive** byte range `start..end` with a signed `Range: bytes=start-end` request. `start` and `end` must be non-negative integers (`bool` rejected) with `end >= start`. It requires HTTP 206, a `Content-Range: bytes start-end/total` header whose start matches the request and whose end doesn't exceed the requested end, a consistent total size (unless `*`), and a body whose length matches the range described by `Content-Range`; otherwise it raises `ObjectStoreError`.
  - `head(key) -> ObjectInfo(key, size, etag, last_modified)`, `exists(key)` (only HTTP 404 is absent), `delete(key)`, `list(prefix="") -> list[ObjectInfo]`, `close()` / context manager. Keys are relative to the bucket/prefix; a leading `/` is stripped.
  - `list` uses ListObjectsV2 pagination and guards truncated responses with missing/repeated continuation tokens and `max_pages`.
  - **Retries are disabled by default** (`max_retries=0`). When enabled, timeouts, transport errors and HTTP 408, 429, 500, 502, 503 or 504 retry with capped exponential backoff (`min(30, 0.5 * 2**attempt)` seconds). A finite non-negative numeric `Retry-After` header overrides backoff for HTTP responses and is honored verbatim (not capped or jittered); non-numeric values are ignored.
  - Errors (`ObjectStoreError`, `ObjectStoreConfigError`, `ObjectNotFoundError`, `ObjectAuthError`, `ObjectStoreTimeoutError`) expose `status_code` and `code`; messages and response bodies are redacted of credentials and signatures. Injected clients are never closed; lazily created `httpx` clients are owned and closed.

## Secret backends (stdlib)

`struaxis.adapters.secrets` exposes a common `get(name)`, `maybe_get(name)` and `has(name)` interface (`SecretBackend`/`SecretProvider` protocol, `BaseSecrets` base, `SecretError`/`SecretNotFoundError`/`SecretProviderError`). No backend stores resolved values in errors or reprs.

- **`EnvSecrets(prefix="", environ=None)`**: reads environment variables at call time (`os.environ` or an injected mapping), returns the raw value unchanged; missing, empty or whitespace-only values raise `SecretNotFoundError` naming only the variable.
- **`FileSecrets(path, format=None, environ=None, prefix="")`**: reads a JSON object (`{"name": "value"}`, string values only) or dotenv-style file on every call, so rotations show up without rebuilding the backend. `format` is inferred from `.json`/`.env` suffixes unless given. `$VAR`, `${VAR}` and `~` in `path` expand from `environ`/`os.environ`. Dotenv parsing supports comments, `export `, single/double quotes, escapes and unquoted whitespace handling. Parse errors report path and line only, never file contents.
- **`CommandSecrets(argv, timeout=10.0, env=None, runner=None, allow_empty=False)`**: runs `argv` with `shell=False`, `capture_output=True`, `text=True`, `check=False` and returns trimmed stdout. At least one argument must contain the literal `{name}` placeholder, replaced with the requested secret name. `env=None` inherits the parent environment; a mapping snapshots the complete subprocess environment. Non-zero exit, timeout, start failures and empty output (unless `allow_empty=True`) raise `SecretProviderError` with only a status code or timeout, never resolved argv, stdout or stderr. An injectable `runner` supports offline tests. `prefix` does not apply.
- **`ChainedSecrets(backends)`**: tries backends in order and returns the first non-`None` value. Only `SecretNotFoundError`/`None` falls through; `SecretProviderError` propagates so a malformed file or failing command isn't hidden by a later backend. A non-string value raises `SecretProviderError`.

## Provider batch APIs (`[http]`)

`struaxis.adapters.batch` provides synchronous batch clients with a normalized model, optional ledger accounting and budget guards:

- Models: `BatchRequest(custom_id, messages, params={})`, `BatchJob(batch_id, status, provider, request_counts, output_file_id, error_file_id, canceled_at, expires_at, raw_status, error, raw)`, `BatchResult(custom_id, content, error, finish_reason, usage, raw)`. `BatchResult.usage` normalizes token counts to `prompt_tokens`, `completion_tokens`, `total_tokens` when the provider reports them.
- Errors: `BatchError`, `BatchConfigError`, `BatchValidationError`, `BatchAPIError(status_code, code, batch_status)`, `BatchTimeoutError(batch_id, timeout)`.
- `BatchProvider` base constructor accepts `api_key_env`, `base_url`, `timeout=30.0`, `max_retries=2`, `backoff_base=0.5`, `backoff_max=8.0`, `max_requests`, `max_result_lines=100_000`, `client`, `environ`, `sleep`, `monotonic`, plus optional `ledger`, `run_id`, `node_name`, `input_cost_per_million`, `output_cost_per_million` and `budget`. It uses a lazy or injected `httpx` client, reads the API key from `api_key_env` at request time, redacts errors, retries transport errors and HTTP 408/425/429/5xx (a finite non-negative numeric `Retry-After` is honored verbatim; otherwise deterministic backoff `min(backoff_max, backoff_base * 2**attempt)` with no jitter), supports context manager/`close()`, and exports `normalize_status` / `is_terminal_status`. Terminal statuses are `completed`, `failed`, `expired` and `canceled`.
- `submit(requests, ...)`, `get(batch_id=None)`, `results(batch_id=None)`, `cancel(batch_id=None)` and `wait(batch_id=None, *, timeout=300.0, poll_interval=5.0, sleep=None, monotonic=None)`. Once a batch ID is submitted or attached, these methods can omit `batch_id`. Each request's `params` is deep-copied; duplicate `custom_id`s, empty batches, streaming and malformed payloads are rejected.
- `results()` requires a completed batch: non-terminal jobs raise `BatchError`; `failed`/`expired`/`canceled` jobs raise `BatchAPIError` with `batch_status`. Per-request failures inside a completed batch come back as `BatchResult` entries with `error` set and `content=None`. `wait()` returns the completed job, raises `BatchAPIError` on failed/expired/canceled terminal states, and `BatchTimeoutError` on timeout.

### Ledger, pricing and budget integration

Pass `ledger` and `run_id` (and optionally `node_name`) to a provider to enable ledger events and usage; without both, the provider stays network-only. Budget accounting works independently of the ledger when `budget=` is supplied.

- `attached_batch_id` (alias `batch_id`) holds the most recently submitted or attached batch ID. `attach(batch_id)` fetches current state without resubmitting and sets the attached ID; on the base provider `resume(batch_id)` is an alias for `attach(batch_id)`. `attach` records `batch_attached` once per `(run, provider, batch_id)`.
- `submit` records `batch_submitted` once, including `batch_id`, `provider`, `model`, `request_count`, `custom_ids`, `status`, `raw_status` and `request_counts`. Seeing a terminal state in `get`, `cancel`, `wait` or `results` records `batch_<status>` (`batch_completed`, `batch_failed`, `batch_canceled`, `batch_expired`) once per batch ID.
- The first `results()` call on a completed batch aggregates per-request token usage into one `ledger.record_usage(...)` row with `provider`, `model`, `node_name`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `cached=False` and metadata `batch_id`, `request_count`, `result_count`, `failed_results`, `pricing_configured`. It also records `batch_usage_recorded`. Both in-memory sets and existing ledger events guard idempotency, so calling `results()` twice or attaching from a new process doesn't duplicate usage. Failed, expired and canceled batches record their terminal event but no usage row.
- Provider pricing: `compute_cost(prompt_tokens, completion_tokens)` returns `(prompt_tokens * input_cost_per_million + completion_tokens * output_cost_per_million) / 1_000_000` only when **both** per-million prices are configured; otherwise cost is `0.0`. The aggregate usage row still records tokens with `pricing_configured: false`.
- Budget: `budget` must expose `require_preflight()` (or `preflight()`) and `record_response()` (or `record()`). `submit` runs preflight with `requests=len(requests)` and `estimated_cost_usd=...`; a hard `max_spend_usd` cap needs an estimate, otherwise `TeacherBudgetGuard.require_preflight` denies safely and nothing is submitted. When the first `results()` records a completed batch, the aggregate is recorded to the budget once using provider-priced cost when available, else the budget's own per-million prices, else zero. Budget calls count requests as the number of result rows.

### BatchExecutor

`BatchExecutor(provider, *, ledger=None, run_id=None, node_name=None)` applies the ledger/run/node context to the wrapped provider, remembers the latest batch ID and exposes `submit(requests, **options)` (accepts one `BatchRequest` or an iterable), `attach(batch_id)`, `resume(batch_id=None, *, event_type=None)`, `resume_from_event(*, event_type=None)`, `retrieve`/`get`, `wait`, `results`, `cancel`, `batch_id`, `ledger`, `run_id`, `node_name` and `close()`/context manager. `resume` without an ID scans the configured run's events backward for the latest `batch_submitted` or `batch_attached` event for this provider (or the given `event_type`), then attaches. Without a ledger/run, it can only reuse its in-memory batch ID or an explicit ID. See [`recipes.md`](recipes.md) for a two-process submit/resume example.

### Provider specifics

- **`OpenAIBatchProvider(*, api_key_env="OPENAI_API_KEY", base_url="https://api.openai.com/v1", endpoint="/v1/chat/completions", completion_window="24h", model=None, default_params=None, ..., ledger=None, run_id=None, node_name=None, input_cost_per_million=None, output_cost_per_million=None, budget=None)`**: uploads a JSONL request file (`POST /v1/files`, `purpose=batch`), creates the batch (`POST /v1/batches`), polls `GET /v1/batches/{id}`, downloads output/error files and cancels via `POST /v1/batches/{id}/cancel`. `submit(..., metadata={str: str}, estimated_cost_usd=None)`. `model` comes from provider config or each request's `params["model"]`; all requests in one input file must use the same model. `stream=true` is rejected. Default `max_requests=50_000`, max result lines 100,000.
- **`AnthropicBatchProvider(*, api_key_env="ANTHROPIC_API_KEY", base_url="https://api.anthropic.com/v1", anthropic_version="2026-10-21", model=None, max_tokens=1024, default_params=None, ..., ledger=None, run_id=None, node_name=None, input_cost_per_million=None, output_cost_per_million=None, budget=None)`**: uses the Message Batches API (`POST /messages/batches`, `GET /messages/batches/{id}`, results JSONL, cancel). Auth is `x-api-key` plus configurable `anthropic-version`. `submit(..., estimated_cost_usd=None)`. `custom_id` must match `^[a-zA-Z0-9_-]{1,64}$`. System-role messages move into top-level `system` (string or content blocks) and merge with an existing `system` param; `user`/`assistant` content stays in `messages`. `model` and integer `max_tokens >= 1` (default `1024`) can be set per request or from config; `stream=true` is rejected. Default `max_requests=100_000`. `processing_status="ended"` normalizes to `completed`, or to `canceled`/`expired` when request counts show every request ended that way.
- **`GeminiBatchProvider(*, api_key_env="GEMINI_API_KEY", base_url="https://generativelanguage.googleapis.com/v1beta", model=None, display_name="struaxis-batch", default_params=None, ..., ledger=None, run_id=None, node_name=None, input_cost_per_million=None, output_cost_per_million=None, budget=None)`**: **inline `batchGenerateContent` only**. Submits `POST /models/{model}:batchGenerateContent` with inline `input_config.requests.requests` entries (`{"request": ..., "metadata": {"key": custom_id}}`), polls `GET /batches/{id}`, cancels via `POST /batches/{id}:cancel` (falling back to `get` on empty responses), and supports `delete(batch_id)`. Sends the API key in `x-goog-api-key`. `submit(..., display_name=None, priority=None, estimated_cost_usd=None)`. Requests share one model because it's in the URL path; `assistant` messages become the Gemini `model` role, system messages become `system_instruction`, params pass through as GenerateContent fields; `priority` must be an integer. Default `max_requests=50_000`. Results come from `inlinedResponses`/`inlined_responses`; file-based batches and embeddings are unsupported, and a completed operation that returns a responses file raises `BatchError` explaining that limitation.

## Kubernetes Job backend (`[k8s]`)

`struaxis.adapters.k8s` manages Kubernetes Batch v1 Jobs. Importing the package never imports `kubernetes`; the optional client loads lazily on first API use, and injected API objects avoid the dependency entirely:

- `KubernetesJobConfig(namespace="default", name_prefix="struaxis", image=None, service_account=None, env=None, resources=None, labels=None, backoff_limit=0, active_deadline_seconds=None, ttl_seconds_after_finished=None, image_pull_policy=None, restart_policy="Never", job_label="job-name", env_from_secrets=None, env_from_config_maps=None, volumes=None, volume_mounts=None, node_selector=None, tolerations=None, affinity=None, priority_class_name=None)`.
  - Validates DNS-1123 namespace/prefix names, env/labels/resources mappings, image pull and restart policies, and the extended pod fields below. `env` values, secret/configMap names, volumes, mounts, tolerations and affinity are excluded from reprs and validation errors; `env` values are treated as secrets.
  - `env_from_secrets` and `env_from_config_maps` are sequences of DNS-1123 object names rendered as container `envFrom` entries (`secretRef`, then `configMapRef`). Only names live in config, never secret values.
  - `volumes` is a sequence of volume mappings. Each entry needs a DNS-1123 unique `name` and exactly one source from `persistentVolumeClaim` (`claimName` DNS-1123, optional bool `readOnly`), `configMap` (`name`, optional `items` with `key`/`path`/`mode`, `defaultMode`, `optional`), `secret` (`secretName`, same optional fields as configMap) or `emptyDir` (optional string `medium`, non-empty string `sizeLimit`). Other Kubernetes volume source types are rejected.
  - `volume_mounts` entries allow `name`, `mountPath`, `readOnly`, `mountPropagation`, `subPath` and `subPathExpr`; `name` must match a declared volume in the final manifest, `mountPath` must be non-empty without `:`, `mountPropagation` must be `None`, `HostToContainer` or `Bidirectional`.
  - `node_selector` is a string-to-string mapping. `tolerations` entries allow `key`, `operator` (`Equal` or `Exists`), `value`, `effect` (`NoSchedule`, `PreferNoSchedule`, `NoExecute`) and non-negative integer `tolerationSeconds`. `priority_class_name` is a non-empty string.
  - `affinity` is deep-copied and validated only as a mapping with non-empty string keys and finite JSON-like values (dict/list/str/int/float/bool/None). Struaxis doesn't validate the Kubernetes affinity schema, so typos surface at the API server. `resources` is deep-copied and checks only that `requests`/`limits`, when present, are mappings.
- `KubernetesJobBackend(config=None, *, batch_api=None, core_api=None, kube_config=None, context=None, in_cluster=None, client_configuration=None, poll_interval=5.0, sleep=None)`:
  - `submit_job(name, command, *, image=None, env=None, labels=None, resources=None, active_deadline_seconds=None, ttl_seconds_after_finished=None, service_account=None, backoff_limit=None, env_from_secrets=None, env_from_config_maps=None, volumes=None, volume_mounts=None, node_selector=None, tolerations=None, affinity=None, priority_class_name=None)` builds a plain dict manifest matching `batch/v1` and calls `create_namespaced_job(namespace=..., body=manifest)`. Per-call `env`, `labels` and `node_selector` merge over config values (call wins). Other optional arguments replace config values when provided; an empty list (for example `env_from_config_maps=[]`) clears the config list. Mount references are validated after merging. Manifest details: container name `job`, sorted `env` entries, `envFrom`, `resources`, `volumeMounts`, `imagePullPolicy`, pod `restartPolicy`, `serviceAccountName`, `priorityClassName`, `nodeSelector`, `tolerations`, `affinity`, `volumes`, `spec.backoffLimit` (default `0`), `activeDeadlineSeconds`, `ttlSecondsAfterFinished`, and template metadata labels when labels exist.
  - `get_job(name)`, `list_jobs(label_selector=None)` (string or mapping), `wait_for_job(name, *, timeout=300.0, poll_interval=None, sleep=None)`, `logs(name, *, container=None, tail_lines=None, timestamps=False)`, `cancel_job(name, propagation_policy="Background")`, alias `delete_job(...)`, `close()` / context manager. Propagation policies are `Background`, `Foreground`, `Orphan`.
  - Terminal state uses only `Complete`/`Failed` Job conditions. `KubernetesJob` exposes `status` (`Pending`, `Running`, `Complete`, `Failed`), active/succeeded/failed pod counts, normalized `conditions`, timestamps, `reason`, `message`, and properties `is_complete`, `is_failed`, `active_pods`, `succeeded_pods`, `failed_pods`. Failed pod counts are informational because a Job with `backoffLimit > 0` may still recover. `wait_for_job` returns on `Complete`, raises `KubernetesJobFailedError` on `Failed` and `KubernetesJobTimeoutError` on timeout.
  - `logs()` selects the latest active pod of the Job (or the latest pod if none is active) using label selector `<job_label>=<name>`. `job_label` defaults to `job-name`; newer clusters that only set `batch.kubernetes.io/job-name` should pass `job_label="batch.kubernetes.io/job-name"`.
  - Errors: `KubernetesError`, `KubernetesJobError`, `KubernetesJobNotFoundError`, `KubernetesJobTimeoutError`, `KubernetesJobFailedError`, `KubernetesJobConfigError` (with `status_code`/`reason` where available). Kubeconfig loading failures and API error bodies are redacted of config/env secrets; secret values never appear in reprs or error text. `close()` releases an owned `ApiClient` and owned API objects; injected APIs stay untouched.

## Hugging Face Hub adapter (`[hf]`)

`struaxis.adapters.huggingface` wraps `huggingface_hub` lazily (imported only when the client needs it; injected APIs/downloaders work without it):

- `HuggingFaceConfig(token_env="HF_TOKEN", endpoint=None, timeout=60.0, require_token=False)` with `resolve_token(environ=None, require=False)`. Token lookup happens at call time from `token_env` or injected `environ`; tokens are never stored on config/client, shown in reprs or included in errors (only the env var name is named). With no token and `require_token=False`, reads run anonymously and pass `token=False` so credentials cached on disk aren't used implicitly. Uploads always require a token; `require_token=True` makes reads fail too.
- `HuggingFaceHubClient(config=None, *, api=None, snapshot_download=None, hf_hub_download=None, environ=None)`:
  - `repo_info(repo_id, *, repo_type="model", revision=None) -> RepoInfo` (repo types: `model`, `dataset`, `space`, `kernel`).
  - `download_snapshot(repo_id, local_dir, *, repo_type="model", revision=None, allow_patterns=None, ignore_patterns=None) -> SnapshotResult`: downloads into `local_dir` and returns a deterministic path-sorted manifest of `FileDigest(path, size_bytes, sha256)`. Root `.cache` metadata and symlinks resolving outside `local_dir` are excluded.
  - `download_file(repo_id, filename, local_dir, *, repo_type="model", revision=None, expected_sha256=None) -> DownloadResult`: rejects absolute paths, `..` and backslashes, verifies the resolved file stays under `local_dir`, computes SHA-256, and deletes the downloaded file on a best-effort basis if `expected_sha256` mismatches (`HuggingFaceIntegrityError`).
  - `upload_file(repo_id, local_path, path_in_repo, *, repo_type="model", revision=None, commit_message=None, create_repo=False, private=False, expected_sha256=None) -> UploadResult`: explicit single-file upload only; hashes the local file and checks `expected_sha256` before any API call, then uploads exactly that file to the explicit repo path. Folders and wildcards are never auto-uploaded. Repository creation happens only with `create_repo=True` (`exist_ok=True`, explicit `private` flag).
  - `verify_sha256(path, expected_sha256)` verifies a local file; `close()` / context manager closes an owned API object only.
  - `HuggingFaceConfig.timeout` is validated and stored but not forwarded to `huggingface_hub` calls; `endpoint` is forwarded. Configure timeouts through the library or environment.
  - Errors: `HuggingFaceError`, `HuggingFaceConfigError`, `HuggingFaceDownloadError`, `HuggingFaceUploadError`, `HuggingFaceIntegrityError`; messages are redacted of tokens and raw metadata.

## Webhook notifier (`[http]`)

`struaxis.adapters.notify` sends pipeline/run notifications to HTTP webhooks:

- `WebhookConfig(url_env="STRUAXIS_WEBHOOK_URL", url=None, timeout=10.0, max_attempts=3, backoff_base=0.5, backoff_max=8.0, format="generic", headers=None)`. The URL comes from explicit `url` (takes precedence) or `url_env`, read at call time. Missing URL raises `WebhookConfigError` naming only the env var. Webhook URLs count as secrets: never shown in reprs or errors; header values are masked in reprs and redacted in errors/payloads; headers/metadata/fields are validated before sending.
- Formats: `generic` sends JSON with `event`, `run_id`, `status`, `message`, `metadata`, `timestamp` and optional `fields`; `slack` sends `{"text": summary}`; `discord` sends `{"content": summary}` (truncated to Discord's 2000-character limit).
- `WebhookNotifier(config=None, *, client=None, sleep=None, headers=None, environ=None)`:
  - `notify(event, *, run_id=None, status=None, message=None, metadata=None, fields=None) -> NotificationResult(delivered, status_code, attempts, error)` is best-effort: transport failures and non-2xx responses after retries return a failure result instead of raising. Validation/config errors and a missing `[http]` extra still raise.
  - `notify_or_raise(...)` raises `WebhookDeliveryError(status_code, attempts)` on failure; `notify_run(run_id, status, ...)` wraps event `"run.status"`.
  - Retries cover transport errors and HTTP 408/425/429/5xx up to `max_attempts`; a finite non-negative numeric `Retry-After` is honored verbatim, otherwise deterministic exponential backoff `min(backoff_max, backoff_base * 2**(attempt-1))`. Other non-2xx responses aren't retried. Error text is redacted and URLs are stripped.
  - Payload fields, message and nested metadata are redacted of URL/query values, header secrets and secret-like keys. Injected clients aren't closed; owned lazy `httpx` clients close through `close()`/context manager.

## Gates

Dependency-free gates in `struaxis.adapters.gates`. Each `.check(...)` returns `GateResult(gate, accepted, errors, stats)`; `.require(...)` raises `GateRejected` on failure. Gate callables support `gate(records)` as shorthand for `check`.

| Gate | API | What it enforces |
| --- | --- | --- |
| Schema subset | `SchemaGate(schema)`, `validate_schema(value, schema)` | `type` (including lists), `required`, `properties`, `additionalProperties`, `items`, `enum`, `const`, string/number/array/object limits, `pattern`, `uniqueItems` |
| Frozen hash lock | `HashLockGate(expected, base_dir=...)`, `load_hash_manifest(path)` | Files exist and match expected SHA-256 digests; read-only |
| License registry | `LicenseRegistryGate(sources, allowed=("MIT","Apache-2.0"), required_fields=..., statuses=("active",))` | Active sources carry allowed licenses and required provenance fields; no active sources is rejected |
| Overlap | `OverlapGate(forbidden, candidate_text_fields=("text",), forbidden_text_fields=None, id_field="id", ngram_size=5, jaccard_threshold=None)` | Exact normalized text overlap and optional n-gram Jaccard near-duplicate threshold |
| PII | `PiiGate(types=None, *, text_fields=("text",), id_field="id", custom_patterns=None, name="pii")`, `scan_pii(text, types=None, custom_patterns=None)` | Rejects records containing PII; returns masked `PiiFinding(kind, start, end, masked)` previews |
| Dedup | `DedupGate(reference_records=None, *, text_fields=("text",), id_field="id", ngram_size=5, jaccard_threshold=0.8, normalize=True, min_chars=1, name="dedup")`, alias `NearDuplicateGate` | Rejects exact and near-duplicate records in a batch and against optional reference records |

### PII gate and scanner

- Built-in types (`DEFAULT_PII_TYPES`): `email`, `phone` (conservative), `ssn` (formatted), `credit_card` (Luhn-validated, 13-19 digits, separated or plain), `ip_address` (IPv4/IPv6).
- `scan_pii(text, types=None, custom_patterns=None)` returns deterministic, non-overlapping findings sorted by position; `types` defaults to all built-ins plus custom pattern names. Custom regexes are named and can't override built-in names.
- `PiiGate` scans mappings' `text_fields` (default `"text"`), using `id_field` (`"id"`, falling back to record index) for reporting; plain string records are accepted with index ids and field `"text"`. Missing/`None`/empty fields are skipped.
- Findings and errors contain only record ids/indexes, field names, finding kinds and masked previews, never raw field text or raw PII. `stats` reports `records`, `findings` and `by_type`.
- These are heuristics, not compliance-grade detectors. Regex/validation detectors have false positives and false negatives; treat the gate as an admission aid, not a legal or compliance guarantee.

### Dedup gate

- Normalizes text with `normalize_text` when `normalize=True` (NFKC, lowercase, whitespace collapse); exact duplicates compare normalized/raw equality, and near duplicates use word n-gram Jaccard with deterministic prefix/shingle indexing and exact Jaccard verification. No approximate similarity is reported.
- Optional `reference_records` compare against candidates but not against each other; missing/empty/whitespace texts and texts shorter than `min_chars` after normalization are ignored; fields of the same record are never compared with each other.
- Errors report record ids/indexes, field names and similarity scores only; raw text is never included. `stats` reports `records`, `duplicate_pairs`, `exact_duplicates`, `near_duplicates`.

Gate nodes built with `make_*_gate_node` set `cache=False` so frozen-hash, overlap, PII and dedup admission checks always execute.

## Observability

`struaxis.adapters.observability` is a dependency-free structured facade with optional OpenTelemetry export:

- `ObservabilityAdapter(sinks, *, service_name="struaxis", sensitive_keys=None, fail_open=True, secrets=(), on_error=None)`: `emit_event(name, attributes=None)`, `record_metric(name, value, unit=None, attributes=None)`, `start_span(name, attributes=None)`, `finish_span(handle, status="ok", attributes=None, error=None)`, `span(name, attributes=None)` context manager, `flush()`, `close()`, context manager.
- Attributes are sanitized (JSON-safe, depth-limited) and redacted via `struaxis.redaction` using `secrets` and `sensitive_keys` before any sink sees them; caller mappings aren't mutated. Error text stored on span records is redacted; attributes are omitted from record reprs.
- `fail_open=True` (default) swallows sink failures and counts them in `error_count`/`errors`, with an optional `on_error(operation, exc)` callback. `fail_open=False` raises `ObservabilityError` without embedding the underlying sink exception message. Configuration/name/value validation errors raise `ObservabilityConfigError`; emitting on a closed adapter raises `ObservabilityError`, while `flush()`/`close()` after close are no-ops.
- Sinks: `Sink` protocol (`emit(record)`, `flush()`, `close()`); `MemorySink()` keeps a shallow-copy `records` list; `JsonlSink(path, *, sensitive_keys=None)` appends redacted JSON Lines with UTC timestamps, creates parent directories, is thread-safe and supports context management. Records are `EventRecord`, `MetricRecord`, `SpanRecord`; in-flight spans are `SpanHandle` (`ended`; repeated `finish_span` is a no-op).
- `OpenTelemetryObserver(service_name="struaxis", *, tracer=None, meter=None, fail_open=True, sensitive_keys=None, secrets=())` needs `[otel]` (`opentelemetry-api>=1.25`) and imports it lazily; `tracer`/`meter` may be injected. It mirrors the facade (`emit_event`, `record_metric`, `start_span`, `finish_span`, `span`, no-op `flush`, `close`) with the same redaction and fail-open semantics. Attributes and recorded exceptions are redacted before reaching OpenTelemetry; unitless non-negative integer metrics use cached counters, other finite metrics use cached histograms; status/exception recording failures are protected by `fail_open`.

## AI presets

`struaxis.ai.nodes` (also re-exported from `struaxis.ai`) exposes generic node factories with no model identities:

- `make_schema_gate_node(schema, name="schema_gate")`: validates JSON `{"value": ...}`, returns `{value, report}` or fails with `GateRejected`.
- `make_overlap_gate_node(forbidden_records, ..., name="overlap")`: validates a candidates list, returns `{candidates, report}` or fails.
- `make_pii_gate_node(types=None, *, text_fields=("text",), id_field="id", custom_patterns=None, name="pii_gate")`: uncached PII gate node; accepts a JSON candidates list or `{"records": [...]}`, returns `{candidates, report}` or fails with `GateRejected` (masked findings only in the error).
- `make_dedup_gate_node(reference_records=None, *, text_fields=("text",), id_field="id", ngram_size=5, jaccard_threshold=0.8, normalize=True, min_chars=1, name="dedup_gate")`: uncached exact/near-duplicate gate node with the same list/`records` input and `{candidates, report}` output.
- `make_hash_lock_gate_node(expected, base_dir=None, name="hash_lock")`: verifies frozen files every run, returns `{report}`.
- `make_teacher_batch_node(name="teacher_batch")`: reads config `teacher` (TeacherConfig fields plus `api_key_env`), takes JSON `{requests: [{messages, params?, request_id?}]}` and returns `{responses, usage}`. Uses ledger usage and caching when `ledger` is in context adapters (the Engine provides it).
- `make_command_node(name=..., argv=[...], outputs={...}, output_paths={...}, inputs={}, config_keys=[...])`: runs an external program (training, eval, corpus, archive step) with `{workspace}`, `{home}`, `{run_id}`, `{config[key]}` templates, logs redacted stdout/stderr, and returns declared output files. The default node version hashes the command/output templates; pass explicit `version=` or bump config when external dependencies change.

## Custom adapters

1. Keep code outside `struaxis.core` and `struaxis.ai` (for example `myproject/adapters/embed.py`).
2. Lazy-import optional dependencies and translate missing packages or config into `AdapterUnavailableError`.
3. Raise `RetryableError` only for transient failures, `NodeExecutionError` for permanent failures and `GateRejected` for admission refusals.
4. Store env var names, never resolved secrets. Use `struaxis.redaction` helpers and `ctx.logger`.
5. Use `ctx.artifacts`, `ctx.output_path(name)`, `ctx.reference_output(name)`, `ctx.home`, `ctx.workspace` and `ctx.workdir`.
6. Declare exclusive `resources` for devices, hosts and accounts; make side effects idempotent or reconcilable; clean up in `finally`.
7. Record paid usage through `ledger.record_usage(...)`.
8. Test offline with mock transports, synthetic data and no network.

Attach project adapters through `Engine(adapters={"embed": adapter})` and read them with `ctx.get_adapter("embed")`; use `Engine(executors={"myexec": callable})` for custom executors. Project pipeline factories and executor handlers can also ship as entry points in the `struaxis.pipelines` and `struaxis.executors` groups; see [`design.md`](design.md) for discovery rules and `struaxis plugins` for listing.

## Model-specific pipelines

Keep model families, tokenizer rules, prompts, training commands and evaluation sets in the consuming project:

- Define `@struaxis.node` functions in your package with explicit `version`, `config_keys`, `source_files`, `config_files` and `env_keys`.
- Keep model names and endpoints in TOML/config; credentials behind env var names.
- Resolve paths from config; mark large in-place files with `reference_output(name)`.
- Bump `version` (or list external scripts in `config_files`) when non-Python dependencies change.
- Register pipeline factories as `module:callable` or a `struaxis.pipelines` entry point consumed by `struaxis run --config project.toml`.
