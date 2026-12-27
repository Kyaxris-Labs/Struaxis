# Struaxis quickstart

This guide installs Struaxis, builds a cached two-node pipeline, explains home/workspace/TOML configuration, and walks through the real CLI and Python APIs.

## 1. Install

Requirements: Python 3.11+ and `pip`.

```bash
pip install struaxis              # stdlib-only core + CLI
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

## 2. A tiny cached pipeline

Create `pipeline.py`:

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
        inputs={"n": Value},
        nodes=[double, label],
        bindings={"double.n": "n", "label.data": "double.out"},
        config=config,
    )
```

Create `struaxis.toml` next to it:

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

The `[pipeline].factory` points at a `module:callable`. Struaxis imports it from the workspace or config directory and calls it with the `[pipeline.config]` table. The returned `Pipeline` may also contain its own config; CLI `[pipeline.config]` values are passed through the factory.

Run from the directory containing both files:

```bash
struaxis plan --config struaxis.toml         # validates and prints DAG order/bindings/inputs as JSON
struaxis run --config struaxis.toml          # first run executes both nodes
struaxis run --config struaxis.toml          # second run: cached_nodes == ["double", "label"]
struaxis status                              # recent runs
struaxis status <run-id>                     # run, nodes, outputs, events, usage
struaxis resume <run-id> --config struaxis.toml
struaxis logs <run-id> [--node label]
struaxis graph --config struaxis.toml --format mermaid   # mermaid | dot | json
struaxis doctor                              # Python, ledger schema/integrity, home, httpx availability
```

Useful run overrides: `--input n=7` (or `@relative-file` for a path, `:=json` for explicit JSON), `--force`, `--force-node NAME`, `--no-cache`, `--max-parallel N`, `--no-fail-fast`, `--run-id ID`. Common options `--home` and `--workspace` may be placed before or after the command.

## 3. Node contract

- `@node(name=..., version="1", inputs={...}, outputs={...}, config_keys=[...], executor="local", retries=0, cache=True, resources=[...])`.
- `executor` is `"local"` (default), `"subprocess"` (runs the node in `python -m struaxis._worker`; the function must be importable from a module), or a custom executor key registered with `Engine(executors={...})`.
- Inputs resolve through explicit `bindings`: `"node.input": "pipeline_input"` or `"node.input": "upstream_node.output"`.
- Upstream node outputs reach downstream nodes as `ArtifactRef` objects. Pipeline inputs declared `File` become reference artifacts (or CAS copies if outside the workspace); `JSON`/`Value` inputs pass through as supplied.
- Return a mapping of declared outputs:
  - `File` output: an existing path (or `bytes`). Default stores a CAS copy; call `ctx.reference_output("name")` first to keep a workspace file in place and record only its relative path + SHA-256.
  - `JSON`/`Value` output: dict/list/scalar stored as canonical JSON; a `Path` is accepted if it contains valid JSON.
  - `Text`: inline string stored as UTF-8 text, or a path.
  - `ArtifactRef`: recorded directly.
- `ctx.output_path(name)` returns the node's work-directory output path. `ctx.artifacts.read_bytes(ref)` reads artifact content. `ctx.logger` writes a redacted per-attempt log under `<home>/logs/<run_id>/<node>.log`.
- `ctx.config` is the full pipeline config; only the dotted paths listed in `config_keys` enter the cache key (a literal top-level key like `"a.b"` wins over nested lookup).

## 4. Home, workspace and cache/resume

- **Workspace** — project root for relative paths and reference artifacts (from `--workspace`, `[run].workspace`, or the current directory).
- **Home** — runtime state (`--home`, `[run].home`, default `.struaxis` relative to the workspace): `ledger.sqlite3`, `artifacts/sha256/<first2>/<sha256>`, `work/<run_id>/<node>/`, and `logs/<run_id>/<node>.log`.

Semantics:

- **Cache key:** `sha256` over schema, node name/version, source fingerprint (function source/closure), declared config subset, resolved input hashes/values, and executor identity.
- **Cache hit:** requires a prior succeeded node run with the same key and all recorded outputs still present and hash-valid. Outputs are linked into the new run's ledger and CAS outputs are materialized at the new work path; no node code runs. Reference artifacts must remain at their recorded workspace path unchanged.
- **Forced execution:** `--force` / `force=True` bypasses cache for every node; `--force-node NAME` bypasses one; `--no-cache` disables cache reads (outputs are still recorded for future runs).
- **Retries:** only `RetryableError` is retried, up to the node's `retries`, with exponential backoff + jitter; permanent errors fail once.
- **Scheduling:** deterministic topological order, up to `max_parallel`; nodes sharing any resource string never run concurrently. With `fail_fast=true` (default), pending nodes stay paused after a failure; with `fail_fast=false`, independent nodes finish and descendants of a failed node are marked `cancelled`.
- **Resume:** `Engine.resume(run_id, pipeline, inputs=..., config=...)` / `struaxis resume` reuses valid succeeded nodes in the same run, reruns failed/cancelled/pending nodes, and records `node_drift` before rerunning a node whose cache key changed because code, config or inputs changed.
- **Statuses:** `pending -> running -> succeeded | failed | cancelled`. Cache hits are succeeded rows with `cached_from_node_run_id`; resumed unchanged nodes stay succeeded and are listed in `resumed_nodes`.

Programmatic use:

```python
from struaxis import Engine
from pipeline import build_pipeline

with Engine(home=".struaxis", workspace=".") as engine:
    result = engine.run(build_pipeline({"label": "example"}), inputs={"n": 21})
    print(result.status, result.node_states, result.cached_nodes)
    print(engine.status(result.run_id)["run"]["status"])
    resumed = engine.resume(result.run_id, build_pipeline({"label": "example"}), inputs={"n": 21})
```

## 5. Secrets

```bash
export OPENAI_API_KEY="..."    # OpenAI-compatible teacher/batch default api_key_env
export ANTHROPIC_API_KEY="..." # Anthropic teacher/batch default api_key_env
export GEMINI_API_KEY="..."    # Gemini teacher/batch default api_key_env
export VAST_API_KEY="..."      # Vast.ai adapter
export RUNPOD_API_KEY="..."    # Runpod adapter
export HF_TOKEN="..."          # Hugging Face Hub adapter (optional for reads, required for uploads)
```

For other services, the stdlib secret backends (`EnvSecrets`, `FileSecrets`, `CommandSecrets`, `ChainedSecrets`) provide a uniform lookup API; see [`adapters.md`](adapters.md).

- Never store secret values in TOML, Python config, CLI arguments, issues or logs. Config stores the env var *name* only.
- `[run].secrets_env` lists environment variable names whose values are redacted from Engine logs, errors and ledger metadata in addition to pattern-based redaction (`Bearer`, URL credentials, `token=...`, secret-named keys).
- Teacher response cache hits work without an API key; real requests look up the env var at request time and never log headers or bodies.

## 6. Optional extras and adapters

`pip install struaxis` includes core, artifacts, ledger, runtime, executors, gates (including PII/dedup), secret backends, AI presets, JSONL/memory observability and CLI. HTTP-backed adapters (teacher, Vast.ai, Runpod, S3-compatible object store, provider batch APIs, webhook notifier) need `pip install "struaxis[http]"`; Hugging Face needs `[hf]`, Kubernetes needs `[k8s]` and OpenTelemetry needs `[otel]`. Without an extra, importing Struaxis still works and using the affected adapter raises `AdapterUnavailableError` with the exact install hint. See [`adapters.md`](adapters.md).

## 7. Development and tests

```bash
python -m pip install -e ".[all,dev]"
python -m pytest
python -m pytest --cov=struaxis --cov-report=term-missing
ruff check .
mypy src/struaxis
```

The stdlib-only core is also tested without optional runtime extras in CI (`core-minimal` installs `.[dev]` and runs the core, runtime, gates, config, CLI and AI-preset tests; optional-dependency adapter tests are skipped). CI runs the full matrix on Ubuntu and Windows for Python 3.11–3.13, builds sdist/wheel with `twine check`, and runs CodeQL. See [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for TDD, offline-test, provenance and secret-handling expectations. Tests are organized under `tests/{core,runtime,adapters,ai,cli}`; see [`../tests/README.md`](../tests/README.md).

## 8. Troubleshooting

- **`AdapterUnavailableError`** — install the extra named in the error message in the same environment (for example `pip install "struaxis[http]"`, `struaxis[hf]`, `struaxis[k8s]` or `struaxis[otel]`).
- **`ConfigError` / factory load error** — `[pipeline].factory` must be `module:callable` importable from the workspace or config directory, and must return a `Pipeline`.
- **A node is not cached** — check source/version drift, `config_keys`, resolved input hash, output integrity, reference files still at their workspace path, and whether cache was forced off.
- **`node_drift` on resume** — the current pipeline produced a different cache key for a previously succeeded node; the node and its dependents are rerun deliberately.
- **A Vast.ai or Runpod start is denied** — preflight credit/balance/hourly/estimated-cost checks blocked it. Adjust policy deliberately; never bypass by hardcoding credentials.
