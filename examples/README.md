# Examples

Runnable v1.0 examples. Install from the repo root first:

```bash
python -m pip install -e ".[all]"
```

| Example | Demonstrates | Run |
| --- | --- | --- |
| [`hello_pipeline.py`](hello_pipeline.py) | Two-node typed pipeline with explicit bindings and cache hits on the second run. | `python examples/hello_pipeline.py` |
| [`teacher_batch.py`](teacher_batch.py) | Generic OpenAI-compatible teacher batch node; reads `OPENAI_API_KEY` from the environment, configures model/base URL via `STRUAXIS_TEACHER_MODEL` / `OPENAI_BASE_URL`, and prints sanitized responses/usage. | `OPENAI_API_KEY=... python examples/teacher_batch.py` |
| [`remote_gpu.py`](remote_gpu.py) | Detached SSH job with heartbeat/status polling, incremental logs, timeout and cleanup. | `STRUAXIS_SSH_HOST=host python examples/remote_gpu.py` |
| [`vast_lifecycle.py`](vast_lifecycle.py) | Vast.ai credit query, budget policy and guarded start/stop; never starts when preflight denies. | `VAST_API_KEY=... python examples/vast_lifecycle.py [--start ID] [--stop ID]` |
| [`runpod_lifecycle.py`](runpod_lifecycle.py) | Runpod v2 balance/billing-mode query, budget policy and guarded pod list/start/stop/terminate; never starts when preflight denies. Prints a configuration hint and exits 2 when `RUNPOD_API_KEY` is missing. | `RUNPOD_API_KEY=... python examples/runpod_lifecycle.py [--start POD_ID] [--stop POD_ID] [--terminate POD_ID]` |

Notes:

- Examples contain no real credentials. Secrets are read from environment variables by name only.
- Teacher/Vast/Runpod examples need the `[http]` extra (`pip install -e ".[all]"` installs `[http]`, `[hf]`, `[k8s]` and `[otel]`).
- Examples cover the core runtime, teacher, SSH and GPU lifecycle adapters; other adapters (S3-compatible object store, batch APIs, Kubernetes Jobs, Hugging Face Hub, webhook notifier, PII/dedup gates, secrets and observability) are documented with API examples in [`../docs/adapters.md`](../docs/adapters.md).
- `vast_lifecycle.py` starts only with explicit `--start` and applies `--min-credit`, `--max-hourly`, `--max-runtime-hours` and optional `--max-total`.
- `runpod_lifecycle.py` starts only with explicit `--start` and applies `--min-balance`, `--max-hourly`, `--max-runtime-hours`, optional `--max-total` and `--require-postpaid-balance`.
- For a CLI workflow with a factory and TOML config, see [`../README.md`](../README.md#quickstart) and [`../docs/quickstart.md`](../docs/quickstart.md).
