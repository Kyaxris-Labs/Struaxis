# Contributor and agent notes

Struaxis is a local-first, adapter-driven DAG runtime. The runtime core runs on the Python standard library; optional adapters add HTTP, Kubernetes, Hugging Face Hub and OpenTelemetry support.

## Commands

```bash
python -m pip install -e ".[all,dev]"   # full dev environment
python -m pytest -q                     # test suite (offline)
ruff check .                            # lint
mypy src/struaxis                       # types
```

Use `python -m pip install -e ".[dev]"` in a clean environment when checking the zero-dependency core path; optional adapter tests skip when their extra is missing. Run the relevant example after changing it, for example `python examples/map_pipeline.py`.

## Package boundaries

- `src/struaxis/core/`, `artifacts/`, `ledger/`, `runtime/`, `config.py`, `redaction.py`, `costs.py` and `plugins.py` are stdlib-only. `pyproject.toml` keeps `dependencies = []`; don't add a runtime dependency to the core.
- Optional dependencies live behind extras (`http`, `hf`, `k8s`, `otel`, `all`) and lazy imports inside `adapters/`. Missing packages must raise `AdapterUnavailableError` with the install hint. Keep `httpx` inside HTTP adapters.
- `core/` and `ai/` stay model- and vendor-neutral. Model names, endpoints, paths and commands belong in consuming projects or pipeline config.
- `runtime/engine.py` owns scheduling, cache keys (v2), selection and resume. `runtime/map_runner.py` owns per-item map execution and its cache. `runtime/provenance.py` owns `verify_run`, `export_run_bundle` and `garbage_collect`. `adapters/lifecycle.py` owns ledger-backed leases, expiry and spend estimates. `cli/completion.py` and `cli/main.py` own the CLI.
- Plugin entry points use `struaxis.pipelines`, `struaxis.executors` and `struaxis.adapters`; the CLI loads executor plugins, while programmatic `Engine(...)` requires explicit `executors=`.
- Public behavior changes need doc updates in the same change: `README.md`, the relevant file under `docs/`, `CHANGELOG.md` and `examples/` when a runnable example fits. `docs/examples.md` mirrors `examples/README.md` for the MkDocs site; keep both in sync.

## Tests and examples

- Tests live under `tests/{core,runtime,adapters,ai,cli}`. Write or update a failing test before implementation, especially for cache, resume, artifact integrity, redaction, retries, timeouts and guardrail denials.
- Keep tests offline and deterministic. Use fake clients, `httpx.MockTransport`, temporary directories and synthetic data. No real credentials, datasets or network calls.
- Optional-dependency tests belong in `tests/adapters/` and should cover the missing-package error path too.
- Pure-core examples run with no API keys. Examples that call paid or remote services must read credentials from environment variable names and must not start anything without explicit flags or policy checks.

## Secrets and safety

- Never commit `.env` files, keys, tokens, private keys or real credentials. Config stores environment variable names only: `api_key_env`, `secrets_env`, `VAST_API_KEY`, `RUNPOD_API_KEY`, `HF_TOKEN`, AWS credential variables, webhook URL variables.
- Resolved secret values stay out of config, logs, events, errors, ledger rows, bundles and reprs. Use `struaxis.redaction` helpers and run tests asserting secrets don't leak.
- Paid-resource guardrails (teacher budgets, Vast.ai/Runpod preflight and runtime checks, K8s secret handling) are client-side safety rails. Don't weaken denial paths or bypass them in examples.
- `RemoteLeaseManager` expiry and heartbeat are explicit calls; there is no background daemon. Don't describe TTLs as automatic stops unless `managed_start`/`managed_lease` or `enforce_expired()` runs.

## Documentation voice

Load the `anti-ai-slop-writing` skill and read its `references/banned-words.md` before writing or rewriting docs. Follow it strictly:

- Write like a person explaining real behavior: concrete examples, actual defaults and numbers, active voice, contractions and varied sentence lengths.
- Cut hype and filler. Avoid every word and phrase in the skill's banned-words list, rule-of-three padding, uniform bullet soup, and more than one em dash per 500 words. Prefer zero em dashes.
- Verify every API name, flag, default and caveat against `src/struaxis` and `tests/` before writing it. Don't invent benchmarks, usage numbers or guarantees.
- Keep quickstarts scannable and runnable. Put longer, complete snippets in `docs/recipes.md`; keep `README.md` a concise landing page rather than a changelog.

## Repo hygiene

- Work only on the files your task names. Don't edit `LICENSE` or `NOTICE` text, and don't commit generated state (`.struaxis/`, `.home/`, `dist/`, caches).
- Keep edits consistent with surrounding style: Python 3.11+, `from __future__ import annotations`, ruff line length 110, ASCII unless a file already uses Unicode, LF endings.
- Apache-2.0 contributions only; preserve provenance and attribution.
