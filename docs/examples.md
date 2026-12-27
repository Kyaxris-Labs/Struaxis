# Examples

This page mirrors [`examples/README.md`](../examples/README.md) in the repository. Runnable v1.0 examples need only the standard library after `python -m pip install -e .` for the pure-core ones. Install `python -m pip install -e ".[all]"` if you want every optional adapter available.

| Example | Demonstrates | Run |
| --- | --- | --- |
| [`hello_pipeline.py`](../examples/hello_pipeline.py) | Two-node typed pipeline with explicit bindings and cache hits on the second run. No keys or extras. | `python examples/hello_pipeline.py` |
| [`map_pipeline.py`](../examples/map_pipeline.py) | `@map_node` fan-out with bounded concurrency and per-item cache. Shows a whole-node hit, two unchanged items reused after one record changes, and full invalidation after a config change. No keys or extras. | `python examples/map_pipeline.py` |
| [`teacher_batch.py`](../examples/teacher_batch.py) | Generic OpenAI-compatible teacher batch node; reads `OPENAI_API_KEY` from the environment, configures model/base URL via `STRUAXIS_TEACHER_MODEL` / `OPENAI_BASE_URL`, and prints sanitized responses/usage. | `OPENAI_API_KEY=... python examples/teacher_batch.py` |
| [`remote_gpu.py`](../examples/remote_gpu.py) | Detached SSH job with heartbeat/status polling, incremental logs, timeout and cleanup. | `STRUAXIS_SSH_HOST=host python examples/remote_gpu.py` |
| [`vast_lifecycle.py`](../examples/vast_lifecycle.py) | Vast.ai credit query, budget policy and guarded start/stop; never starts when preflight denies. | `VAST_API_KEY=... python examples/vast_lifecycle.py [--start ID] [--stop ID]` |
| [`runpod_lifecycle.py`](../examples/runpod_lifecycle.py) | Runpod v2 balance/billing-mode query, budget policy and guarded pod list/start/stop/terminate; never starts when preflight denies. Prints a configuration hint and exits 2 when `RUNPOD_API_KEY` is missing. | `RUNPOD_API_KEY=... python examples/runpod_lifecycle.py [--start POD_ID] [--stop POD_ID] [--terminate POD_ID]` |

Notes:

- Examples contain no real credentials. Secrets are read from environment variables by name only.
- `hello_pipeline.py` and `map_pipeline.py` are offline and key-free. `teacher_batch.py`, `vast_lifecycle.py` and `runpod_lifecycle.py` need the `[http]` extra (`pip install -e ".[http]"` or `".[all]"`).
- `vast_lifecycle.py` starts only with explicit `--start` and applies `--min-credit`, `--max-hourly`, `--max-runtime-hours` and optional `--max-total`.
- `runpod_lifecycle.py` starts only with explicit `--start` and applies `--min-balance`, `--max-hourly`, `--max-runtime-hours`, optional `--max-total` and `--require-postpaid-balance`.
- For S3, provider batch, Kubernetes, Hugging Face, webhooks, secret backends, gates and observability APIs, use the reference in [Adapters](adapters.md). For complete scripts covering cache dependencies, map nodes, managed leases with cost reports, batch resume with a ledger and budget, provenance export/GC and Kubernetes Jobs, see [Recipes](recipes.md).
- For a CLI project created with `struaxis init`, see [Quickstart](quickstart.md).
