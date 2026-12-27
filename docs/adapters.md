# Adapters

Struaxis keeps a strict boundary between the stdlib-only core, optional first-party adapters, and model-specific consuming projects. [`design.md`](design.md) describes the architecture; this guide maps it to the shipped v1.0 APIs.

## Boundaries and optional imports

```text
src/struaxis/
  core/        nodes, pipelines, graph validation, contexts, errors, type markers
  artifacts/   ArtifactRef, content-addressed store, reference artifacts, normalization
  ledger/      SQLite schema and run/attempt/artifact/usage/lease ledger
  runtime/     scheduler/cache/resume engine, subprocess worker protocol
  adapters/
    executors/       local primitives, async/thread pools, SSH remote job runner
    teacher/         OpenAI-compatible, Anthropic and Gemini clients, budget guard, cache/usage ledger
    vast/            Vast.ai lifecycle client and budget/credit guardrails
    runpod/          Runpod v2 lifecycle client and balance/budget guardrails
    object_store/    object-store protocol and S3-compatible client (stdlib SigV4 + httpx)
    secrets/         Env, File, Command and Chained secret backends
    batch/           OpenAI, Anthropic and Gemini provider batch APIs
    k8s/             Kubernetes Batch v1 Job backend
    huggingface/     Hugging Face Hub repo info, downloads and uploads
    notify/          generic, Slack and Discord webhook notifier
    gates/           schema, hash-lock, license registry, overlap, PII and dedup gates
    observability/   events/metrics/spans facade, JSONL/memory sinks, OpenTelemetry bridge
  ai/          generic gate, command and teacher-batch node factories
  cli/         plan/run/status/resume/logs/clean/graph/doctor/instances/runpod
```

- `pip install struaxis` has **zero third-party dependencies**. Core, artifacts, ledger, runtime, stdlib executors, gates (including PII/dedup), secret backends, AI presets, JSONL/memory observability and the CLI work without extras.
- Optional dependencies are imported lazily and raise `AdapterUnavailableError` with an install hint naming the right extra when missing:
  - `[http]` (`httpx>=0.27`): teacher clients, Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier.
  - `[hf]` (`huggingface_hub>=0.27`): Hugging Face Hub adapter.
  - `[k8s]` (`kubernetes>=30`): Kubernetes Job backend.
  - `[otel]` (`opentelemetry-api>=1.25`): `OpenTelemetryObserver`.
- Core and `ai/` contain no model or vendor identities; consuming projects supply model names, commands, paths and prompts via config.
- Secrets stay behind environment variables or explicit secret backends. Config holds only variable names (`api_key_env`, `VAST_API_KEY`, `RUNPOD_API_KEY`, `HF_TOKEN`, `STRUAXIS_WEBHOOK_URL`, AWS credential variables).

| Extra | Installs | Enables |
| --- | --- | --- |
| none | stdlib only | core, artifacts, ledger, runtime, stdlib executors, gates, secret backends, AI presets, JSONL/memory observability, CLI |
| `http` | `httpx>=0.27` | teacher (OpenAI-compatible, Anthropic, Gemini), Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier |
| `hf` | `huggingface_hub>=0.27` | Hugging Face Hub adapter |
| `k8s` | `kubernetes>=30` | Kubernetes Job backend |
| `otel` | `opentelemetry-api>=1.25` | OpenTelemetry observer |
| `all` | httpx, huggingface_hub, kubernetes, opentelemetry-api | all runtime extras |
| `dev` | pytest, pytest-cov, ruff, mypy | development (no runtime extras) |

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

## Teacher adapter and budget guard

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
- All three teacher clients accept an optional `budget=TeacherBudgetGuard(...)`. Cache hits return before credentials, HTTP and budget accounting, so they do **not** consume budget. Uncached requests run one budget preflight before credentials/HTTP and record the successful response once afterwards.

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

`AnthropicTeacher` and `GeminiTeacher` share the same async base machinery (cache, ledger usage, retries, redaction, budget, bounds, `complete`/`complete_many`):

- **`AnthropicTeacher(config, ...)`** targets the Anthropic Messages API.
  - Defaults applied when the generic config sentinels are left untouched: `base_url="https://api.anthropic.com/v1"`, `api_key_env="ANTHROPIC_API_KEY"`, `provider="anthropic"`. Explicit `TeacherConfig` values still override them.
  - Sends the key only in the `x-api-key` header and `anthropic-version: 2026-10-21`.
  - System-role messages are lifted into the top-level `system` field (text strings or text blocks joined with blank lines); `user`/`assistant` messages stay in `messages`; other roles are rejected. `max_tokens` defaults to `1024` unless supplied via `default_params` or per-request `params`.
  - `default_params` and per-request `params` are passed through into the payload (with `model`/`messages` always authoritative); text content blocks are concatenated, `stop_reason` becomes `finish_reason`, and `input_tokens`/`output_tokens` map to `prompt_tokens`/`completion_tokens`.
- **`GeminiTeacher(config, ...)`** targets Gemini `generateContent`.
  - Defaults: `base_url="https://generativelanguage.googleapis.com/v1beta"`, `api_key_env="GEMINI_API_KEY"`, `provider="gemini"`.
  - Sends the key only in the `x-goog-api-key` header (never as a query parameter). The URL is `<base_url>/models/{model}:generateContent` (a leading `models/` is stripped).
  - System messages map to `systemInstruction`, assistant messages map to the Gemini `model` role, and user/assistant content must be text or text parts. Common sampling parameters are normalized into `generationConfig` (e.g. `temperature`, `top_p`/`topP`, `top_k`/`topK`, `max_tokens`/`max_output_tokens` → `maxOutputTokens`, `stop`/`stop_sequences` → `stopSequences`, `n` → `candidateCount`); `safety_settings`, `tools`, `tool_config`, `cached_content` and `labels` map to top-level camelCase fields. Unknown params are passed through.
  - Blocked or empty candidates raise `TeacherResponseError` with redacted details; usage maps from `promptTokenCount`/`candidatesTokenCount`/`totalTokenCount`.

Anthropic `anthropic-version` is a fixed constant in the teacher client; the provider batch API exposes it as a configurable `anthropic_version=` parameter (see below).

### Budget guard

`struaxis.adapters.teacher.budget` is a local, thread-safe, no-I/O preflight/accounting guard:

- `TeacherBudgetPolicy(max_spend_usd=None, max_requests=None, max_input_tokens=None, max_output_tokens=None, max_total_tokens=None)` — all caps optional; spend must be finite non-negative, the rest positive integers; booleans rejected.
- `TeacherBudgetDecision(allowed, reasons, spend_usd, requests, input_tokens, output_tokens, total_tokens, estimated_cost_usd)` — current counters before the proposed request plus all denial reasons.
- `TeacherBudgetError(message, decision=...)` — raised by `require_preflight` with the decision attached.
- `TeacherBudgetGuard(policy, *, input_cost_per_million=None, output_cost_per_million=None, spend_usd=0.0, requests=0, input_tokens=0, output_tokens=0, total_tokens=None, initial_*...)`:
  - `preflight(estimated_cost_usd=None, requests=1, prompt_tokens=0, completion_tokens=0)` checks every cap without mutating state; `require_preflight(...)` raises on denial.
  - A **hard `max_spend_usd` cap with unknown estimated cost denies safely** instead of allowing an unbounded request.
  - `record(requests=1, prompt_tokens=0, completion_tokens=0, cost_usd=0.0)` and `record_response(usage_or_response, ...)` update counters atomically using pricing when no explicit/response cost exists; `snapshot()` returns a consistent dict; `reset()` clears counters.
  - `spend_usd`, `requests`, `input_tokens`, `output_tokens`, `total_tokens` properties expose current counters.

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

## Runpod adapter

`struaxis.adapters.runpod` wraps the Runpod v2 REST API at `https://api.runpod.io` with the same optional `httpx` pattern:

- `RunpodClient(api_key_env="RUNPOD_API_KEY", base_url="https://api.runpod.io", timeout=30.0, client=None, ledger=None, poll_interval=5.0)`:
  - `account()` / `get_balance()` — `GET /v2/billing/balance` returning `RunpodAccount(balance, billing_mode)`.
  - `list_pods(limit=None)` — `GET /v2/pods` with cursor pagination (`pagination.hasNextPage` / `nextCursor`, repeated-cursor and `max_pages` guards).
  - `get_pod(pod_id)` — `GET /v2/pods/{pod_id}`; 404 raises `RunpodNotFoundError`.
  - `pod_action(pod_id, action, stop_at=None)` plus `start_pod`, `stop_pod`, `restart_pod` — `POST /v2/pods/{pod_id}/action` with `{"action": ...}`. Allowed actions are `start`, `stop`, `restart`, `terminate`; `stop_at` (RFC3339) is accepted only for `start`.
  - `terminate_pod(pod_id)` — `DELETE /v2/pods/{pod_id}`.
  - `wait_ready(pod_id, timeout=300.0, poll_interval=..., sleep=...)` — polls `get_pod` until `RUNNING`; `EXITED`/`ERROR`/`TERMINATED` raise `RunpodAPIError`, timeout raises `RunpodTimeoutError`. It never starts a pod.
  - `close()` / context manager closes owned HTTP clients only.
  - The key is read from the env var at request time; `RunpodAPIError`, `RunpodNotFoundError`, `RunpodTimeoutError` and `RunpodConfigError` never include the key, and errors are redacted. Optional ledger hooks record `runpod:<pod_id>` leases (`starting`/`active`) on start and release them on stop/terminate.
- `RunpodGuardPolicy(min_balance_usd=5.0, max_hourly_usd=2.0, max_runtime_hours=6.0, max_total_usd=None, require_balance_when_postpaid=False)`.
- `RunpodBalanceGuard(client, policy, ledger=None)` with `RunpodGuardDecision(allowed, reasons, balance_usd, hourly_cost_usd, estimated_max_cost_usd, billing_mode)`:
  - `preflight(pod_id=None, hourly_cost=None)` / `require_preflight(...)`: reads balance/billing mode; checks minimum balance for `PREPAID` or unknown billing modes, while `POSTPAID` accounts are allowed below minimum unless `require_balance_when_postpaid=True`. Fetches pod hourly cost when `pod_id` is given, enforces `max_hourly_usd` and estimates `hourly_cost * max_runtime_hours` against `max_total_usd`. Never starts or mutates a pod.
  - `safe_start(pod_id, hourly_cost=None)`: runs preflight; starts only when allowed; denied calls never invoke `start_pod`; successful starts update an active lease when a ledger is supplied.
  - `runtime_check(elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: local runtime/spend evaluation.
  - `enforce_runtime(pod_id, elapsed_hours=..., hourly_cost=..., max_spend_usd=None)`: stops the pod and releases its lease when a limit is violated.
  - `safe_stop(pod_id)`: stops the pod and releases its lease.
- CLI: `struaxis runpod balance|list|start <pod_id>|stop <pod_id>|terminate <pod_id> --yes`; `start` accepts `--min-balance`, `--max-hourly`, `--max-runtime-hours`, `--max-total`, `--require-postpaid-balance` and `--allow-postpaid-low-balance`.
- Guardrails are client-side safety rails, not a billing guarantee.

## S3-compatible object store (`[http]`)

`struaxis.adapters.object_store` defines the `ObjectStore` protocol (`put_bytes`, `put_file`, `get_bytes`, `get_file`, `head`, `exists`, `delete`, `list`, `close`) and an S3-compatible REST client:

- `S3Config(bucket, endpoint_url=None, region="us-east-1", access_key_env="AWS_ACCESS_KEY_ID", secret_key_env="AWS_SECRET_ACCESS_KEY", session_token_env="AWS_SESSION_TOKEN", prefix="", path_style=True, timeout=60.0, now=None)`.
  - `endpoint_url` defaults to `https://s3.{region}.amazonaws.com`; custom S3-compatible endpoints cannot embed credentials/query/fragment.
  - `path_style=True` (default) addresses `endpoint/bucket/key`; `path_style=False` uses virtual-host addressing. `prefix` is prepended to object keys and list prefixes (path traversal segments rejected).
  - Credentials are never stored: the configured env vars are read on every request. `now` is injectable for deterministic SigV4 tests.
- `S3ObjectStore(config, client=None, sleep=None, *, max_retries=0, max_pages=1000, environ=None)`:
  - Signs requests with stdlib AWS SigV4 (SHA-256/HMAC) using `sigv4_headers`; `uri_encode` and `canonical_query_string` are exported helpers, `EMPTY_SHA256` is the empty-payload digest.
  - `put_bytes(key, data, content_type=None)`, `put_file(key, path)`, `get_bytes(key)`, `get_file(key, path)`, `head(key) -> ObjectInfo(key, size, etag, last_modified)`, `exists(key)` (only HTTP 404 is treated as absent), `delete(key)`, `list(prefix="") -> list[ObjectInfo]`, `close()` / context manager. Keys are relative to the bucket/prefix; a leading `/` is stripped.
  - `list` uses ListObjectsV2 pagination and guards truncated responses with missing/repeated continuation tokens and `max_pages`.
  - **Retries are disabled by default** (`max_retries=0`). When enabled, timeouts/transport errors and HTTP 408/425/429/5xx retry with capped exponential backoff; `Retry-After` is not parsed.
  - **Whole-object memory note:** `put_file`/`get_file` currently read the entire file/object into memory (and `put_bytes` requires a full body hash). There is no streaming upload, multipart upload or range download; use other tooling for very large objects.
  - Errors (`ObjectStoreError`, `ObjectStoreConfigError`, `ObjectNotFoundError`, `ObjectAuthError`, `ObjectStoreTimeoutError`) expose `status_code` and `code`; messages/response bodies are redacted of credentials and signatures. Injected clients are never closed; lazily created `httpx` clients are owned and closed.

## Secret backends (stdlib)

`struaxis.adapters.secrets` exposes a common `get(name)`, `maybe_get(name)` and `has(name)` interface (`SecretBackend`/`SecretProvider` protocol, `BaseSecrets` base, `SecretError`/`SecretNotFoundError`/`SecretProviderError`). No backend stores resolved values in errors or reprs.

- **`EnvSecrets(prefix="", environ=None)`** — reads environment variables at call time (`os.environ` or an injected mapping); returns the raw value unchanged; missing, empty or whitespace-only values raise `SecretNotFoundError` naming only the variable.
- **`FileSecrets(path, format=None, environ=None, prefix="")`** — reads a JSON object (`{"name": "value"}` with string values only) or dotenv-style file (`.env`) on every call, so rotations are observed without reconstructing the backend. `format` is inferred from `.json`/`.env` suffixes unless given. `$VAR`, `${VAR}` and `~` in `path` expand from `environ`/`os.environ`. Dotenv parsing supports comments, `export `, single/double quotes, escapes and unquoted whitespace handling. Parse errors report path/line only, never file contents.
- **`CommandSecrets(argv, timeout=10.0, env=None, runner=None, allow_empty=False)`** — runs `argv` with `shell=False`, `capture_output=True`, `text=True`, `check=False` and returns trimmed stdout. At least one argument must contain the literal `{name}` placeholder, replaced with the requested secret name. `env=None` inherits the parent environment; a mapping is snapshotted as the complete subprocess environment. Non-zero exit, timeout, start failures and empty output (unless `allow_empty=True`) raise `SecretProviderError` containing only a status code/timeout, never resolved argv, stdout or stderr. An injectable `runner` supports offline tests. `prefix` does not apply.
- **`ChainedSecrets(backends)`** — tries backends in order and returns the first non-`None` value. Only `SecretNotFoundError`/`None` falls through; **provider errors (`SecretProviderError`) propagate** so malformed files or failing commands are not masked by later backends. A non-string value raises `SecretProviderError`.

## Provider batch APIs (`[http]`)

`struaxis.adapters.batch` provides synchronous batch clients sharing a normalized model:

- Data models: `BatchRequest(custom_id, messages, params={})`, `BatchJob(batch_id, status, provider, request_counts, output_file_id, error_file_id, canceled_at, expires_at, raw_status, error, raw)`, `BatchResult(custom_id, content, error, finish_reason, usage, raw)`.
- Errors: `BatchError`, `BatchConfigError`, `BatchValidationError`, `BatchAPIError(status_code, code, batch_status)`, `BatchTimeoutError(batch_id, timeout)`.
- `BatchProvider` base: lazy/injected `httpx` client, request-time API key from `api_key_env`, redacted errors, retries on transport errors and HTTP 408/425/429/5xx (numeric `Retry-After` honored verbatim, otherwise deterministic backoff with no jitter), context manager/`close()`, and `normalize_status`/`is_terminal_status` helpers. Terminal statuses are `completed`, `failed`, `expired`, `canceled`.
- `submit(requests, ...)`, `get(batch_id)`, `results(batch_id)`, `cancel(batch_id)` and `wait(batch_id, timeout=300.0, poll_interval=5.0, sleep=None, monotonic=None)`. Each request's `params` is deep-copied; duplicate `custom_id`s, empty batches, streaming and malformed payloads are rejected.
- **`results()` requires a completed batch**: non-terminal jobs raise `BatchError`; `failed`/`expired`/`canceled` jobs raise `BatchAPIError` with `batch_status`. Per-request failures inside a completed batch are returned as `BatchResult` entries with `error` set and `content=None` rather than raised. `wait()` returns the completed job, raises `BatchAPIError` on a failed/expired/canceled terminal state, and `BatchTimeoutError` when the timeout expires.
- **No ledger integration:** these providers do not write usage/cost rows. Token usage is normalized on each `BatchResult` (`prompt_tokens`, `completion_tokens`, `total_tokens`); callers record cumulative usage (for example by iterating results). `results()` may be called repeatedly.
- **`OpenAIBatchProvider(api_key_env="OPENAI_API_KEY", base_url="https://api.openai.com/v1", endpoint="/v1/chat/completions", completion_window="24h", model=None, default_params=None, ...)`**:
  - Uploads a JSONL request file (`POST /v1/files`, `purpose=batch`), creates the batch (`POST /v1/batches`), polls `GET /v1/batches/{id}`, downloads output/error files and cancels via `POST /v1/batches/{id}/cancel`. `submit(..., metadata={str: str})`.
  - `model` comes from provider config or each request's `params["model"]`; all requests in one input file must use the same model. `stream=true` is rejected. Default `max_requests=50_000`, max result lines 100,000.
- **`AnthropicBatchProvider(api_key_env="ANTHROPIC_API_KEY", base_url="https://api.anthropic.com/v1", anthropic_version="2026-10-21", model=None, max_tokens=1024, default_params=None, ...)`**:
  - Uses the Message Batches API (`POST /messages/batches`, `GET /messages/batches/{id}`, results JSONL, cancel). Authentication is `x-api-key` plus configurable `anthropic-version` (default `2026-10-21`).
  - `custom_id` must match `^[a-zA-Z0-9_-]{1,64}$`. System-role messages are moved into top-level `system` (string or content blocks) and merged with an existing `system` param; `user`/`assistant` content stays in `messages`. `model` and `max_tokens` (integer `>= 1`, default `1024`) may be set per request or from provider config; `stream=true` is rejected. Default `max_requests=100_000`.
  - Anthropic `processing_status="ended"` normalizes to `completed`, or `canceled`/`expired` when request counts show every request ended that way.
- **`GeminiBatchProvider(api_key_env="GEMINI_API_KEY", base_url="https://generativelanguage.googleapis.com/v1beta", model=None, display_name="struaxis-batch", default_params=None, ...)`**:
  - **Inline `batchGenerateContent` only**: submits `POST /models/{model}:batchGenerateContent` with inline `input_config.requests.requests` entries (`{"request": ..., "metadata": {"key": custom_id}}`), polls `GET /batches/{id}`, cancels via `POST /batches/{id}:cancel` (falling back to `get` on empty responses), and supports `delete(batch_id)`. API key is sent in `x-goog-api-key`. `submit(..., display_name=None, priority=None)`.
  - Requests must share one model (the model is in the URL path); `assistant` messages become Gemini `model` role, system messages become `system_instruction`, and params pass through as GenerateContent fields. `priority` must be an integer if supplied. Default `max_requests=50_000`.
  - Reads results from `inlinedResponses`/`inlined_responses`. **File-based batches and embeddings are unsupported**: if a completed operation returns a responses file instead of inline responses, `results()` raises `BatchError` explaining the limitation. Inline batch support only covers text generation.

## Kubernetes Job backend (`[k8s]`)

`struaxis.adapters.k8s` manages Kubernetes Batch v1 Jobs. Importing the package never imports `kubernetes`; the optional client is loaded lazily on first API use, and injected API objects avoid the dependency entirely:

- `KubernetesJobConfig(namespace="default", name_prefix="struaxis", image=None, service_account=None, env=None, resources=None, labels=None, backoff_limit=0, active_deadline_seconds=None, ttl_seconds_after_finished=None, image_pull_policy=None, restart_policy="Never", job_label="job-name")` — validates DNS-1123 labels/names, env/labels/resources mappings, pull/restart policies. `env` values are treated as secrets: excluded from reprs and redacted from errors.
- `KubernetesJobBackend(config=None, *, batch_api=None, core_api=None, kube_config=None, context=None, in_cluster=None, client_configuration=None, poll_interval=5.0, sleep=None)`:
  - `submit_job(name, command, *, image=None, env=None, labels=None, resources=None, active_deadline_seconds=None, ttl_seconds_after_finished=None, service_account=None, backoff_limit=None)` builds a plain **dict manifest** matching the `batch/v1` Job schema and passes it to `create_namespaced_job(namespace=..., body=manifest)`. Per-call `env`/`labels` merge over config values (call wins); container name is `job`. Defaults include `backoffLimit: 0` and `restartPolicy: Never`.
  - `get_job(name)`, `list_jobs(label_selector=None)` (string or mapping), `wait_for_job(name, timeout=300.0, poll_interval=None, sleep=None)`, `logs(name, *, container=None, tail_lines=None, timestamps=False)`, `cancel_job(name, propagation_policy="Background")` and alias `delete_job(...)`, `close()` / context manager. Propagation policies are `Background`, `Foreground`, `Orphan`.
  - **Terminal state is defined only by `Complete` / `Failed` Job conditions.** `KubernetesJob` exposes `status` (`Pending`, `Running`, `Complete`, `Failed`), `active`/`succeeded`/`failed` pod counts, normalized `conditions`, timestamps, `reason`, `message`; properties `is_complete`, `is_failed`, `active_pods`, `succeeded_pods`, `failed_pods`. **Failed pod counts are informational only** because a Job with retries (`backoffLimit > 0`) may still recover. `wait_for_job` returns on `Complete`, raises `KubernetesJobFailedError` on `Failed`, and `KubernetesJobTimeoutError` on timeout.
  - `logs()` selects the latest active pod of the Job (or the latest pod if none is active) by label selector `<job_label>=<name>`. **`job_label` defaults to `job-name`** (controller behavior in older clusters); newer clusters that only apply `batch.kubernetes.io/job-name` should set `job_label="batch.kubernetes.io/job-name"`.
  - Errors: `KubernetesError`, `KubernetesJobError`, `KubernetesJobNotFoundError`, `KubernetesJobTimeoutError`, `KubernetesJobFailedError`, `KubernetesJobConfigError` (with `status_code`/`reason` where available). Kubeconfig loading failures and API error bodies are redacted of config/env secrets; secret values never appear in reprs or error text. `close()` releases an owned `ApiClient` and owned API objects; injected APIs are left untouched.

## Hugging Face Hub adapter (`[hf]`)

`struaxis.adapters.huggingface` wraps `huggingface_hub` lazily (imported only when the client needs it; injected APIs/downloaders work without it):

- `HuggingFaceConfig(token_env="HF_TOKEN", endpoint=None, timeout=60.0, require_token=False)` with `resolve_token(environ=None, require=False)`. **Token lookup happens at call time** from `token_env` (or injected `environ`); tokens are never stored on config/client, shown in reprs or included in errors (only the env var name is named). When no token is present and `require_token=False`, reads run anonymously and explicitly pass `token=False` to `huggingface_hub` so credentials cached on disk are not used implicitly. **Uploads always require a token**; `require_token=True` makes reads fail too.
- `HuggingFaceHubClient(config=None, *, api=None, snapshot_download=None, hf_hub_download=None, environ=None)`:
  - `repo_info(repo_id, *, repo_type="model", revision=None) -> RepoInfo` (repo types: `model`, `dataset`, `space`, `kernel`).
  - `download_snapshot(repo_id, local_dir, *, repo_type="model", revision=None, allow_patterns=None, ignore_patterns=None) -> SnapshotResult`: downloads into `local_dir` and returns a deterministic, path-sorted manifest of `FileDigest(path, size_bytes, sha256)`. Root `.cache` metadata is **excluded** from the manifest, as are symlinks resolving outside `local_dir`.
  - `download_file(repo_id, filename, local_dir, *, repo_type="model", revision=None, expected_sha256=None) -> DownloadResult`: rejects absolute/`..`/backslash paths, verifies the resolved file stays under `local_dir`, computes SHA-256, and deletes the downloaded file on a best-effort basis if `expected_sha256` mismatches (`HuggingFaceIntegrityError`).
  - `upload_file(repo_id, local_path, path_in_repo, *, repo_type="model", revision=None, commit_message=None, create_repo=False, private=False, expected_sha256=None) -> UploadResult`: **explicit single-file upload only**; hashes the local file and checks `expected_sha256` before any API call, then uploads exactly that file to the explicit repo path (folders/wildcards are never auto-uploaded). Repository creation occurs only when `create_repo=True` (with `exist_ok=True` and the explicit `private` flag).
  - `verify_sha256(path, expected_sha256)` verifies a local file; `close()` / context manager closes an owned API object only.
  - `timeout` in `HuggingFaceConfig` is validated and stored but is **not forwarded** to `huggingface_hub` calls; configure timeouts through the library/environment if needed. `endpoint` is forwarded to the API and download calls.
  - Errors: `HuggingFaceError`, `HuggingFaceConfigError`, `HuggingFaceDownloadError`, `HuggingFaceUploadError`, `HuggingFaceIntegrityError`; messages are redacted of tokens and raw metadata.

## Webhook notifier (`[http]`)

`struaxis.adapters.notify` sends pipeline/run notifications to HTTP webhooks:

- `WebhookConfig(url_env="STRUAXIS_WEBHOOK_URL", url=None, timeout=10.0, max_attempts=3, backoff_base=0.5, backoff_max=8.0, format="generic", headers=None)`.
  - The URL comes from explicit `url` (takes precedence) or from `url_env`, **read at call time**. Missing URL raises `WebhookConfigError` naming only the env var.
  - Webhook URLs are treated as secrets: never shown in reprs or errors; header values are masked in reprs and redacted in errors/payloads. Header names/values and metadata/fields are validated before sending.
  - Formats: `generic` sends JSON with `event`, `run_id`, `status`, `message`, `metadata`, `timestamp` and optional `fields`; `slack` sends `{"text": summary}`; `discord` sends `{"content": summary}` (truncated to Discord's 2000-character limit).
- `WebhookNotifier(config=None, *, client=None, sleep=None, headers=None, environ=None)`:
  - `notify(event, *, run_id=None, status=None, message=None, metadata=None, fields=None) -> NotificationResult(delivered, status_code, attempts, error)` is **best-effort**: transport failures and non-2xx responses after retries return a failure result instead of raising. Validation/config errors and a missing `[http]` extra still raise.
  - `notify_or_raise(...)` raises `WebhookDeliveryError(status_code, attempts)` on failure.
  - `notify_run(run_id, status, ...)` is a convenience wrapper for event `"run.status"`.
  - Retries cover transport errors and HTTP 408/425/429/5xx up to `max_attempts`; a numeric non-negative `Retry-After` is honored verbatim, otherwise deterministic exponential backoff `min(backoff_max, backoff_base * 2**(attempt-1))`. Other non-2xx responses are not retried. Error text is redacted and URLs stripped.
  - Payload fields, message and nested metadata are redacted of URL/query values, header secrets and secret-like keys. Injected clients are not closed; owned lazy `httpx` clients close via `close()`/context manager.

## Gates

Dependency-free gates in `struaxis.adapters.gates`. Each `.check(...)` returns `GateResult(gate, accepted, errors, stats)`; `.require(...)` raises `GateRejected` on failure. Gate callables support `gate(records)` as shorthand for `check`.

| Gate | API | What it enforces |
| --- | --- | --- |
| Schema subset | `SchemaGate(schema)`, `validate_schema(value, schema)` | `type` (incl. lists), `required`, `properties`, `additionalProperties`, `items`, `enum`, `const`, string/number/array/object limits, `pattern`, `uniqueItems` |
| Frozen hash lock | `HashLockGate(expected, base_dir=...)`, `load_hash_manifest(path)` | Files exist and match expected SHA-256 digests; read-only |
| License registry | `LicenseRegistryGate(sources, allowed=("MIT","Apache-2.0"), required_fields=..., statuses=("active",))` | Active sources carry allowed licenses and required provenance fields; no active sources is rejected |
| Overlap | `OverlapGate(forbidden, candidate_text_fields=("text",), forbidden_text_fields=None, id_field="id", ngram_size=5, jaccard_threshold=None)` | Exact normalized text overlap; optional n-gram Jaccard near-duplicate threshold |
| PII | `PiiGate(types=None, *, text_fields=("text",), id_field="id", custom_patterns=None, name="pii")`, `scan_pii(text, types=None, custom_patterns=None)` | Rejects records containing PII; returns masked `PiiFinding(kind, start, end, masked)` previews |
| Dedup | `DedupGate(reference_records=None, *, text_fields=("text",), id_field="id", ngram_size=5, jaccard_threshold=0.8, normalize=True, min_chars=1, name="dedup")`, alias `NearDuplicateGate` | Rejects exact and near-duplicate records in a batch and against optional reference records |

### PII gate and scanner

- Built-in types (`DEFAULT_PII_TYPES`): `email`, `phone` (conservative), `ssn` (formatted), `credit_card` (Luhn-validated, 13–19 digits, separated or plain), `ip_address` (IPv4/IPv6).
- `scan_pii(text, types=None, custom_patterns=None)` returns deterministic, non-overlapping findings sorted by position; `types` defaults to all built-ins plus any custom pattern names. Custom regexes are named and cannot override built-in type names.
- `PiiGate` scans mappings' `text_fields` (default `"text"`), using `id_field` (`"id"`, fallback to record index) for reporting; plain string records are also accepted with index ids and field `"text"`. Missing/`None`/empty fields are skipped.
- Findings and errors contain only record ids/indexes, field names, finding kinds and **masked previews** — never raw field text or raw PII. `stats` reports `records`, `findings` and `by_type` counts.
- **Heuristics, not compliance-grade:** regex/validation detectors have false positives and false negatives. Treat the gate as an admission aid, not a legal/compliance guarantee.

### Dedup gate

- Normalizes text with `normalize_text` when `normalize=True` (NFKC, lowercase, whitespace collapse); exact duplicates compare normalized/raw equality, near duplicates use word n-gram Jaccard with deterministic prefix/shingle indexing and exact Jaccard verification (no approximate similarity is ever reported).
- Optional `reference_records` are compared against candidates but not against each other; missing/empty/whitespace texts and texts shorter than `min_chars` (after normalization) are ignored; fields of the same record are never compared with each other.
- Errors report record ids/indexes, field names and similarity scores only — **raw text is never included**. `stats` reports `records`, `duplicate_pairs`, `exact_duplicates`, `near_duplicates`.

Gate nodes built with `make_*_gate_node` set `cache=False` so frozen-hash/overlap/PII/dedup admission checks always execute.

## Observability

`struaxis.adapters.observability` is a dependency-free structured facade with optional OpenTelemetry export:

- `ObservabilityAdapter(sinks, *, service_name="struaxis", sensitive_keys=None, fail_open=True, secrets=(), on_error=None)`:
  - `emit_event(name, attributes=None)`, `record_metric(name, value, unit=None, attributes=None)`, `start_span(name, attributes=None)`, `finish_span(handle, status="ok", attributes=None, error=None)`, `span(name, attributes=None)` context manager, `flush()`, `close()`, context manager.
  - All attributes are sanitized (JSON-safe, depth-limited) and redacted via `struaxis.redaction` using `secrets` and `sensitive_keys` before any sink sees them; caller mappings are never mutated. Error text stored on span records is redacted; attributes are omitted from record reprs.
  - **`fail_open=True` (default):** sink failures are swallowed and counted in `error_count`/`errors`, with an optional `on_error(operation, exc)` callback. **`fail_open=False`:** sink failures raise `ObservabilityError` without embedding the underlying sink exception message. Configuration/name/value validation errors always raise `ObservabilityConfigError`; emitting on a closed adapter raises `ObservabilityError`, while `flush()`/`close()` after close are no-ops.
- Sinks: `Sink` protocol (`emit(record)`, `flush()`, `close()`); `MemorySink()` keeps a shallow-copy `records` list; `JsonlSink(path, *, sensitive_keys=None)` appends redacted JSON Lines with UTC timestamps, creates parent directories, is thread-safe and supports context management. Records are `EventRecord`, `MetricRecord`, `SpanRecord`; in-flight spans are `SpanHandle` (`ended`; repeated `finish_span` is a no-op).
- **`OpenTelemetryObserver(service_name="struaxis", *, tracer=None, meter=None, fail_open=True, sensitive_keys=None, secrets=())`** requires `[otel]` (`opentelemetry-api>=1.25`) and imports it lazily; `tracer`/`meter` may be injected. It mirrors the facade (`emit_event`, `record_metric`, `start_span`, `finish_span`, `span`, `flush` no-op, `close`) with the same redaction and fail-open semantics. Attributes and recorded exceptions are redacted before reaching OpenTelemetry; unitless non-negative integer-valued metrics use cached counters, other finite metrics use cached histograms; status/exception recording failures are protected by `fail_open`.

## AI presets

`struaxis.ai.nodes` (also re-exported from `struaxis.ai`) exposes generic node factories (no model identities):

- `make_schema_gate_node(schema, name="schema_gate")` — validates JSON `{ "value": ... }` input, returns `{value, report}` or fails with `GateRejected`.
- `make_overlap_gate_node(forbidden_records, ..., name="overlap")` — validates candidates list, returns `{candidates, report}` or fails.
- `make_pii_gate_node(types=None, *, text_fields=("text",), id_field="id", custom_patterns=None, name="pii_gate")` — uncached PII gate node; accepts a JSON candidates list or `{"records": [...]}`, returns `{candidates, report}` or fails with `GateRejected` (masked findings only in the error).
- `make_dedup_gate_node(reference_records=None, *, text_fields=("text",), id_field="id", ngram_size=5, jaccard_threshold=0.8, normalize=True, min_chars=1, name="dedup_gate")` — uncached exact/near-duplicate gate node with the same list/`records` input and `{candidates, report}` output.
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

Keep model families, tokenizer rules, prompts, training commands and evaluation sets in the consuming project:

- Define `@struaxis.node` functions in your package with explicit `version` and `config_keys`.
- Keep model names/endpoints in TOML/config; credentials behind env var names.
- Resolve paths from config; mark large in-place files with `reference_output(name)`.
- Bump `version` (or derive it from external script hashes) when non-Python dependencies change.
- Register pipeline factories as `module:callable` consumed by `struaxis run --config project.toml`.
