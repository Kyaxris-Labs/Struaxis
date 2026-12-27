# Struaxis

Struaxis runs reproducible, cached DAGs on one machine. Core and standard-library adapters need no third-party packages; optional extras add teacher models, remote GPU lifecycles, S3-compatible storage, provider batch APIs, Kubernetes Jobs, Hugging Face Hub transfers, webhooks and OpenTelemetry.

Everything lives in your workspace and a `<home>` directory: a SQLite ledger, content-addressed artifacts, work files and redacted logs. There's no server to host.

## Install

```bash
pip install struaxis              # stdlib core and CLI
pip install "struaxis[http]"      # HTTP-backed adapters
pip install "struaxis[k8s]"       # Kubernetes Job backend
pip install "struaxis[all]"       # all runtime extras
```

Requires Python 3.11 or newer.

## First run

```bash
struaxis init my-first-pipeline
cd my-first-pipeline
python -m struaxis plan --config struaxis.toml
python -m struaxis run --config struaxis.toml
python -m struaxis explain --node hello --config struaxis.toml
```

`init` creates `pipeline.py` and `struaxis.toml`. `python -m struaxis` is interchangeable with the `struaxis` console script.

## Where to go next

- [Quickstart](quickstart.md): install, node contract, map nodes, dependency-aware cache keys, explain, partial resume, export/GC and secrets.
- [Recipes](recipes.md): complete scripts for cache dependencies, fan-out with per-item cache, managed Vast.ai leases and cost reports, provider batch resume with ledger/budget, provenance export/GC and Kubernetes Jobs.
- [Design](design.md): package boundaries, cache key v2, map runner, timeout semantics, selection, provenance, leases, batch ledger idempotency and plugin discovery.
- [Adapters](adapters.md): exact APIs and caveats for teacher clients and budgets, Vast.ai, Runpod, S3, batch, Kubernetes, Hugging Face, secrets, webhooks, gates, observability and AI presets.
- [Examples](examples.md): runnable files in `examples/`, including the key-free `map_pipeline.py`.

The MkDocs site config lives in [`mkdocs.yml`](../mkdocs.yml) and uses the built-in `readthedocs` theme with no extra plugins. The repository [`README.md`](../README.md) has the CLI command summary, extras table and safety notes.
