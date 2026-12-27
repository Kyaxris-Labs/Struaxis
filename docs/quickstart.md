# Struaxis quickstart

This guide gets you from install to a cached pipeline, then covers map nodes, dependency-aware cache keys, explain, partial resume, provenance/GC and secrets. Every command works as `struaxis ...`; if the console script isn't on your `PATH`, use `python -m struaxis ...`.

## 1. Install

Requirements: Python 3.11 or newer and `pip`.

```bash
pip install struaxis              # stdlib core + CLI
pip install "struaxis[http]"      # adds httpx for teacher, Vast.ai, Runpod, object store, batch APIs and webhooks
pip install "struaxis[hf]"        # adds huggingface_hub for the Hugging Face Hub adapter
pip install "struaxis[k8s]"       # adds kubernetes for the Kubernetes Job backend
pip install "struaxis[otel]"      # adds opentelemetry-api for the OpenTelemetry observer
pip install "struaxis[all]"       # all runtime extras
```

Or install from a checkout:

```bash
git clone https://github.com/Kyaxris-Labs/Struaxis.git
cd Struaxis
python -m pip install -e ".[all,dev]"
struaxis --version
```

## 2. Start with `struaxis init`

`init` creates a runnable `pipeline.py` and `struaxis.toml`:

```bash
struaxis init hello-project
cd hello-project
struaxis plan --config struaxis.toml        # validates and prints the plan JSON
struaxis run --config struaxis.toml         # executes the generated hello node
struaxis run --config struaxis.toml         # second run: cached_nodes == ["hello"]
struaxis status
struaxis explain --node hello --config struaxis.toml
```

Use `struaxis init .` to write into the current directory, `--name NAME` to change the pipeline name, and `--force` to overwrite existing generated files (it refuses otherwise). The generated `pipeline.py` looks like this:

```python
from struaxis import JSON, Pipeline, node


@node(name="hello", outputs={"message": JSON})
def hello(ctx, inputs, config):
    greeting = config.get("greeting", "Hello")
    return {"message": {"text": f"{greeting}, Struaxis!"}}


def build_pipeline(config):
    return Pipeline(
        name="hello",
        version="1",
        nodes=[hello],
        config=dict(config),
    )
```

The generated `struaxis.toml` points at that factory:

```toml
[pipeline]
factory = "pipeline:build_pipeline"

[pipeline.config]
greeting = "Hello"
```

`[pipeline].factory` is a `module:callable` imported from the workspace or config directory and called with the `[pipeline.config]` mapping. The callable receives no argument if it declares no positional parameters; otherwise it gets a copy of the config table. It must return a `Pipeline`.

## 3. A two-node pipeline with inputs

Replace `pipeline.py` with two bound nodes:

```python
import json
from struaxis import JSON, Pipeline, Value, node


@node(name="double", inputs={"n": Value}, outputs={"out": JSON})
def double(ctx, inputs, config):
    return {"out": {"value": inputs["n"] * 2}}


@node(
    name="label",
    inputs={"data": JSON},
    outputs={"text": JSON},
    config_keys=["label"],
)
def label(ctx, inputs, config):
    payload = json.loads(ctx.artifacts.read_bytes(inputs["data"]))
    return {"text": {"label": config["label"], "value": payload["value"]}}


def build_pipeline(config):
    return Pipeline(
        name="hello",
        nodes=[double, label],
        inputs={"n": Value},
        bindings={"double.n": "n", "label.data": "double.out"},
        config=config,
    )
```

Update `struaxis.toml`:

```toml
[pipeline]
factory = "pipeline:build_pipeline"

[pipeline.config]
label = "example"

[inputs]
n = 21

[run]
workspace = "."
home = ".struaxis"
max_parallel = 1
fail_fast = true
secrets_env = ["OPENAI_API_KEY", "VAST_API_KEY", "RUNPOD_API_KEY"]
```

Run from the directory containing both files:

```bash
struaxis plan --config struaxis.toml         # DAG order, bindings, inputs, config and nodes as JSON
struaxis run --config struaxis.toml          # first run executes both nodes
struaxis run --config struaxis.toml          # second run: cached_nodes == ["double", "label"]
struaxis status                              # recent runs
struaxis status <run-id>                     # run, nodes, outputs, events, usage
struaxis resume <run-id> --config struaxis.toml
struaxis logs <run-id> [--node label]
struaxis graph --config struaxis.toml --format mermaid   # mermaid | dot | json
struaxis doctor                              # Python, ledger schema/integrity, home, httpx, lease diagnostics
```

`struaxis validate --config struaxis.toml` prints the same plan JSON as `plan`. Useful overrides for `run` and `resume`: `--input n=7` (bare values parse as JSON when possible and fall back to text; `@relative-file` passes a path resolved against the workspace; `:=json` forces JSON), `--force-node NAME` (repeatable), `--no-cache`, `--max-parallel N`, `--no-fail-fast`. `run` also accepts `--run-id ID` and `--force`; `--home` and `--workspace` work before or after any command.

## 4. Map and fan-out nodes

`@map_node` turns a JSON list into a bounded parallel loop. The callable takes `(ctx, item, config)` and returns one JSON-serializable value per item. Results come back as one JSON/`Value` output list in input order.

```python
from struaxis import JSON, Pipeline, map_node


@map_node(
    name="clean",
    inputs={"records": JSON},
    outputs={"cleaned": JSON},
    items_input="records",
    results_output="cleaned",
    config_keys=["prefix"],
    max_concurrency=4,
    retries=1,
)
def clean(ctx, record, config):
    text = " ".join(str(record["text"]).split()).lower()
    return {"id": record["id"], "text": f"{config['prefix']}:{text}"}


def build_map_pipeline(config):
    return Pipeline(
        name="map-demo",
        nodes=[clean],
        inputs={"records": JSON},
        bindings={"clean.records": "records"},
        config=dict(config),
    )
```

```toml
[pipeline]
factory = "pipeline:build_map_pipeline"

[pipeline.config]
prefix = "doc"

[inputs]
records = [{ id = "a", text = " First  record " }, { id = "b", text = "Second record" }]
```

```bash
struaxis explain --node clean --config struaxis.toml
struaxis run --config struaxis.toml
python examples/map_pipeline.py             # standalone pure-core example (from the repo root)
```

The details that matter:

- `inputs` and `outputs` each declare exactly one entry and the output marker must be `JSON` or `Value`. If you leave them out they default to `{"items": JSON}` and `{"results": JSON}`; custom names can be given directly or through `items_input` / `results_output`.
- The input value must be a list (or an artifact containing a JSON list). Return a JSON-serializable value from each item call. A failure is reported as a node error naming the item index and, when the item is a mapping with `id`, that id.
- `RetryableError` retries per item under the node's retry policy. Once retries run out, the node fails; the whole node attempt isn't retried again by the engine.
- `max_concurrency` bounds the item thread pool (default 4). `timeout_seconds` applies to the whole map call, not each item. Map nodes allow only `executor="local"`, and the item callable shares the node's context and work directory, so avoid writing the same output filename from several items.
- The whole-node cache still works: an identical input list, config subset and dependency set is a normal `cached_nodes` hit. When the list changes, the engine runs the map node but each unchanged item can come from the per-item cache at `<home>/map_cache`, keyed by canonical item JSON content plus node signature (version, source fingerprint, `source_files`, `config_files`, `env_keys`, selected config, executor, input/output names, `timeout_seconds`). Corrupt item cache files are ignored and recomputed. A successful map run records `node_map_stats` with `items`, `cached_items`, `executed_items` and `retries`.
- `--no-cache`, `--force`, `--force-node`, or `cache=False` disables both whole-node cache reads and per-item cache reads/writes for that node. `gc` doesn't prune `<home>/map_cache`; remove it yourself if you need to reclaim that space.

See [`examples/map_pipeline.py`](../examples/map_pipeline.py) for a complete run showing a whole-node cache hit, two per-item cache hits and full invalidation after a config change.

## 5. Node contract

`@node(name=..., version="1", inputs={...}, outputs={...}, config_keys=[...], executor="local", retries=0, cache=True, resources=[...], source_files=[...], config_files=[...], env_keys=[...], timeout_seconds=None)`:

- `executor` is `"local"` (default), `"subprocess"` (runs in `python -m struaxis._worker`; the function must be importable from its module, so no local closures), or a custom executor key registered with `Engine(executors={...})` or a CLI-discovered executor plugin.
- Inputs resolve through explicit `bindings`: `"node.input": "pipeline_input"` or `"node.input": "upstream_node.output"`. Every declared input needs a binding.
- Upstream outputs reach downstream nodes as `ArtifactRef` objects. Pipeline inputs declared `File` become reference artifacts inside the workspace (or CAS copies if outside it); `JSON`/`Value` inputs pass through as supplied.
- Return a mapping of declared outputs:
  - `File`: an existing path or `bytes`. The default stores a CAS copy; call `ctx.reference_output("name")` first to keep a workspace file in place and record only its relative path and SHA-256.
  - `JSON`/`Value`: dict/list/scalar stored as canonical JSON; a `Path` is accepted when it contains valid JSON.
  - `Text`: inline string stored as UTF-8 text, or a path.
  - `ArtifactRef`: recorded directly.
- `ctx.output_path(name)` returns the node's work-directory output path. `ctx.artifacts.read_bytes(ref)` reads artifact content (pass `workspace=...` only when constructing a store yourself; engine nodes use the configured workspace). `ctx.logger` writes a redacted per-attempt log under `<home>/logs/<run_id>/<node>.log`.
- `ctx.config` is the full merged pipeline config; only dotted paths listed in `config_keys` enter the cache key. A literal top-level key such as `"a.b"` wins over nested lookup.

Dependency metadata and timeouts:

- `source_files` and `config_files` take workspace-relative paths or glob patterns (`*`, `?`, `**`). Struaxis hashes each matched file with SHA-256 and records missing paths as missing. Creating a missing file, changing a matched file, adding or removing a glob match, or changing `source_files`/`config_files` changes the cache key. Absolute paths and globs also work; relative paths resolve against the workspace.
- `env_keys` lists environment variable names from the engine's environment. The cache key includes whether each variable is present and a SHA-256 digest of its value, never the raw value. Changing a value or adding/removing the variable changes the key. `struaxis explain` shows the same presence and digest.
- `timeout_seconds` must be positive and finite, or `None`. It bounds each execution attempt and is part of the cache key. On timeout the attempt fails with `NodeTimeoutError`, which subclasses `RetryableError`, so the node's retry policy applies. For `local`, custom and map nodes the engine stops waiting promptly but a Python thread can't be forcibly killed, so the daemon thread may keep running until it returns. Use `executor="subprocess"` when you need a hard kill: the worker is terminated and then killed, and the error says the subprocess was terminated.

## 6. Explain a cache key

```bash
struaxis explain --node double --config struaxis.toml --input n=7
```

The JSON output includes `node`, `cache_key`, `reason`, `components` and `cache_policy`. `components` lists name, version, `source_fingerprint`, `source_files`, `config_files`, `env_keys`, the selected redacted `config`, resolved `inputs`, executor, `timeout_seconds` and schema (`struaxis-node-v2`). Map nodes add `map` metadata with `max_concurrency`, `items_input` and `results_output`.

If a node input comes from an upstream node output, `explain` marks that input `pending` and returns `cache_key: null` with a reason that names the upstream node and output. It doesn't execute upstream nodes and doesn't create a run or ledger rows. Raw config secrets and environment values never appear in the output; config secrets show `[REDACTED]` via `Engine(secrets=...)` / `[run].secrets_env`, and env keys show only presence and SHA-256.

Programmatically, call `engine.explain(pipeline, "double", inputs={"n": 7})` (it also accepts `config=...`). Asking for `label` in the two-node pipeline returns `cache_key: null` because its input comes from `double.out`.

## 7. Home, workspace, cache, resume and selection

- **Workspace**: project root for relative paths and reference artifacts. Comes from `--workspace`, `[run].workspace`, or the current directory.
- **Home**: runtime state from `--home`, `[run].home`, or `.struaxis` relative to the workspace. It holds `ledger.sqlite3`, `artifacts/sha256/<first2>/<sha256>`, `map_cache/`, `work/<run_id>/<node>/`, and `logs/<run_id>/<node>.log`.

Cache and resume rules:

- **Cache key (schema `struaxis-node-v2`):** SHA-256 over schema, node name and version, source fingerprint (module source digest, function source/code, referenced helpers/globals, defaults, closures; path-free), `source_files`/`config_files` hashes, `env_keys` presence and value digests, selected config subset, resolved input hashes (artifact SHA or canonical JSON hash), executor, `timeout_seconds`, and for map nodes the map input/output names.
- **Cache hit:** requires a prior succeeded node run with the same key and every recorded output still present and hash-valid. The new run links the outputs and materializes CAS outputs at the new work path; node code doesn't run. Reference artifacts have to stay at their workspace path unchanged.
- **Forced execution:** `--force` / `force=True` bypasses cache lookup for every node; `--force-node NAME` (Python `force_nodes=[...]`) bypasses one node; `--no-cache` skips cache reads while still recording outputs for later runs.
- **Retries:** only `RetryableError` retries, up to the node's `retries` (or `retry_policy`), with exponential backoff and jitter. Permanent errors fail once.
- **Scheduling:** deterministic topological order up to `max_parallel`. Nodes sharing any `resources` string never run concurrently. With `fail_fast=true` (default), pending nodes wait after a failure; with `fail_fast=false`, independent nodes finish and descendants of a failed node are marked `cancelled`.
- **Resume:** `Engine.resume(run_id, pipeline, inputs=..., config=...)` / `struaxis resume` reuses valid succeeded nodes in the same run, reruns failed, cancelled or pending nodes, and records `node_drift` before rerunning a node whose key changed because code, config, dependencies, environment or inputs changed. A deleted or corrupt output records `node_cache_invalid`. Passing the same inputs/config as the original run gives matching keys; a different input value triggers drift on the affected nodes.
- **Statuses:** `pending -> running -> succeeded | failed | cancelled`. Cache hits are succeeded rows with `cached_from_node_run_id`; resumed unchanged nodes stay succeeded and appear in `resumed_nodes`.

Partial selection:

```bash
struaxis run --config struaxis.toml --to label     # label plus its ancestors (both nodes here)
struaxis run --config struaxis.toml --only double  # only double; label is skipped
struaxis run --config struaxis.toml --from double  # double plus descendants (both nodes)
struaxis resume <run-id> --config struaxis.toml --failed   # failed/cancelled/pending nodes and unfinished descendants
```

- Selection flags are mutually exclusive within one command; each is repeatable (`--only a --only b`). `--only` selects exact nodes, `--from` adds all descendants, and `--to` adds all ancestors. In Python the parameters are `only_nodes`, `from_nodes`, `to_nodes`, and `retry_failed` (only valid with `resume`).
- On a fresh `run`, a selected node that needs outputs from an unselected upstream node raises `DagValidationError` before any run is created. Unselected nodes show as `skipped` and aren't executed or written to the ledger. Use `--to` (or include the dependencies) to pull ancestors in.
- On `resume`, unselected succeeded nodes with valid outputs are reused to supply inputs to selected nodes. Other unselected nodes keep their existing status, or show `skipped` if they never ran. If a selected node needs an unselected upstream output that is missing or invalid, resume fails validation before reopening the run.
- `--failed` (alias `--retry-failed`) selects failed, cancelled and pending nodes plus their non-succeeded descendants. Running it on a fully succeeded run is a no-op. `resume` also accepts `--only`, `--from`, `--to`, `--force-node`, `--no-cache`, `--max-parallel`, `--no-fail-fast` and `--input`.

```python
from struaxis import Engine
from pipeline import build_pipeline

with Engine(home=".struaxis", workspace=".") as engine:
    result = engine.run(build_pipeline({"label": "example"}), inputs={"n": 21})
    print(result.status, result.node_states, result.cached_nodes)
    print(engine.status(result.run_id)["run"]["status"])
    resumed = engine.resume(
        result.run_id,
        build_pipeline({"label": "example"}),
        inputs={"n": 21},
        retry_failed=True,
    )
```

## 8. Export, verify, garbage-collect and costs

```bash
struaxis export <run-id> --out run-bundle.zip
struaxis export <run-id> --out run-bundle-dir --no-logs --config struaxis.toml
struaxis gc --dry-run
struaxis gc
struaxis costs --run-id <run-id>
struaxis costs
```

- `export` verifies every recorded output before writing, unless you pass `--no-verify`. A `.zip` target is written atomically; any other path is treated as a directory that must not exist or must be empty. The bundle contains `manifest.json`, `README.md`, CAS artifact blobs under `artifacts/<sha256>`, and redacted attempt logs under `logs/`. Reference artifacts appear as metadata only and their bytes stay in your workspace. `--no-cas-artifacts` and `--no-logs` shrink the bundle; `--config` reads `[run].secrets_env` so those values are redacted from manifest, logs and metadata.
- `gc` prunes ledger artifact rows that no `node_outputs` row references, then deletes CAS blobs whose SHA-256 isn't referenced by any node output. It never touches reference files in your workspace, and it ignores malformed or temporary entries in the CAS. `--dry-run` reports `would_delete_*` and `would_free_bytes` without changing anything. `clean --cas --yes` runs the same collection, optionally after `clean --run RUN_ID --yes` deletes a run (which cascades its rows). `<home>/map_cache` isn't part of GC.
- `costs` is read-only. It aggregates usage rows (tokens, spend, cached vs uncached) and lease estimates for active and released leases, with breakdowns by provider, model, run and node. `--run-id` filters usage and leases whose metadata records that `run_id`. Active lease spend is an estimate from `hourly_cost` and elapsed time, not a provider bill. `doctor` prints active and expired lease counts without reaping them.

Complete Python snippets for bundles, verification and collection live in [`recipes.md`](recipes.md).

## 9. Secrets

```bash
export OPENAI_API_KEY="..."    # OpenAI-compatible teacher/batch default api_key_env
export ANTHROPIC_API_KEY="..." # Anthropic teacher/batch default api_key_env
export GEMINI_API_KEY="..."    # Gemini teacher/batch default api_key_env
export VAST_API_KEY="..."      # Vast.ai adapter
export RUNPOD_API_KEY="..."    # Runpod adapter
export HF_TOKEN="..."          # Hugging Face Hub adapter (optional for reads, required for uploads)
export STRUAXIS_WEBHOOK_URL="..."  # default webhook URL env name
```

For other services, the stdlib secret backends (`EnvSecrets`, `FileSecrets`, `CommandSecrets`, `ChainedSecrets`) provide one lookup API; see [`adapters.md`](adapters.md).

- Never store secret values in TOML, Python config, CLI arguments, issues or logs. Config stores env var *names* only.
- `[run].secrets_env` lists environment variable names whose values are redacted from logs, errors, ledger metadata and exported bundles in addition to pattern-based redaction (`Bearer`, URL credentials, `token=...`, secret-named keys).
- Teacher response cache hits work without an API key. Real requests look up the env var at request time and never log headers or bodies.
- `PersistentTeacherBudgetGuard` (alias `LedgerTeacherBudgetGuard`) seeds counters from matching ledger usage, skips local cache hits, and doesn't poll afterward; call `refresh_from_ledger()` when another process may have recorded usage. See [`adapters.md`](adapters.md#budget-guard).

## 10. Optional extras and adapters

`pip install struaxis` includes the core, artifacts, ledger, runtime, map nodes, provenance/GC, executors, gates (including PII/dedup), secret backends, AI presets, JSONL/memory observability and CLI. HTTP-backed adapters (teacher, Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier) need `"struaxis[http]"`; Hugging Face needs `[hf]`, Kubernetes needs `[k8s]` and OpenTelemetry needs `[otel]`. Without an extra, importing Struaxis still works and using the affected adapter raises `AdapterUnavailableError` with the install hint.

## 11. Development and tests

```bash
python -m pip install -e ".[all,dev]"
python -m pytest -q
python -m pytest --cov=struaxis --cov-report=term-missing
ruff check .
mypy src/struaxis
python examples/map_pipeline.py
```

See [`../AGENTS.md`](../AGENTS.md) and [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for package boundaries, offline-test rules, secret handling and documentation style. Tests live under `tests/{core,runtime,adapters,ai,cli}`; [`../tests/README.md`](../tests/README.md) maps them.

## 12. Troubleshooting

- **`AdapterUnavailableError`**: install the extra named in the error message in the same environment, for example `pip install "struaxis[http]"`, `struaxis[hf]`, `struaxis[k8s]` or `struaxis[otel]`.
- **`ConfigError` or factory load error**: `[pipeline].factory` must be `module:callable` importable from the workspace or config directory (or a `struaxis.pipelines` plugin name with no colon), and it must return a `Pipeline`.
- **A node isn't cached**: run `struaxis explain --node NAME --config struaxis.toml` and compare `source_fingerprint`, `source_files`, `config_files`, `env_keys`, `config`, `inputs` and `timeout_seconds` with the earlier run. Also check version changes, output integrity, reference files still at their workspace path, and whether `--force`, `--force-node`, `--no-cache` or `cache=False` was used.
- **`node_drift` on resume**: the current pipeline produced a different cache key for a previously succeeded node. The node and its dependents rerun on purpose.
- **Selection validation error**: on a fresh run use `--to` (or include upstream nodes) when a selected node reads an upstream output. On resume, either include the dependency or run the upstream node first so a valid succeeded output exists.
- **Map node fails on one item**: the error includes the item index (and `id` when present). Only `RetryableError` retries per item; other exceptions fail the item immediately.
- **A Vast.ai or Runpod start is denied**: preflight credit, balance, hourly or estimated-total checks blocked it. Read the `reasons` list and adjust policy deliberately; don't hardcode credentials or bypass the guard.
- **Expired lease still shows in `doctor`**: `doctor` only reports. Build a `RemoteLeaseManager` with the provider stop callback and call `enforce_expired()` (alias `reap_orphans()`) to stop the instance or pod and release the lease.
