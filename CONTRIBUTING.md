# Contributing to Struaxis

Thanks for your interest in Struaxis. The project is at v1.0.0; the implementation, tests and [`docs/design.md`](docs/design.md) describe current behavior. For substantial changes or anything that touches public APIs, config or CLI behavior, open an issue or discussion first so the approach can be agreed before you write code.

## Ground rules

- **Stdlib-only core.** Core and first-party imports must work without any third-party package. Optional dependencies belong behind lazy imports in adapters and declared extras (`http`, `hf`, `k8s`, `otel`, `all`); `httpx` is limited to the HTTP adapters.
- **Model-agnostic runtime.** No vendor or model identifiers in `src/struaxis/core/` or `src/struaxis/ai/`. Model names, endpoints, paths and commands come from consuming projects via config.
- **TDD is required.** Write a failing test that captures the bug or feature first, then the smallest implementation that makes it pass, then refactor. Bug fixes need a regression test.
- **No secrets or private data.** Never commit `.env` files, keys, tokens, private keys, real credentials or private datasets. Tests and fixtures use synthetic data and env var names only.
- **Apache-2.0 and clean provenance.** Only contribute code or data you have the right to submit under Apache-2.0-compatible terms.

## Development setup

Prerequisites: Python 3.11 or newer and git. CI tests Python 3.11, 3.12 and 3.13 on Ubuntu and Windows.

```bash
git clone https://github.com/Kyaxris-Labs/Struaxis.git
cd Struaxis

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -e ".[all,dev]"
```

- `[http]` adds `httpx` for the HTTP adapters (teacher, Vast.ai, Runpod, provider batches, S3-compatible object store, webhooks).
- `[hf]` adds `huggingface_hub`; `[k8s]` adds the Kubernetes client; `[otel]` adds `opentelemetry-api`.
- `[all]` installs all optional runtime dependencies (`httpx`, `huggingface_hub`, `kubernetes`, `opentelemetry-api`).
- `[dev]` adds pytest, pytest-cov, ruff and mypy; it intentionally does **not** include runtime extras, so you can test the core in isolation.
- To check the zero-dependency core path: `python -m pip install -e ".[dev]"` in a clean environment.

## Tests, lint and types

```bash
python -m pytest
python -m pytest --cov=struaxis --cov-report=term-missing
ruff check .
mypy src/struaxis
```

CI runs four checks on every push and pull request, plus CodeQL:

- **test** — Ubuntu and Windows × Python 3.11, 3.12, 3.13 with `.[all,dev]` and coverage.
- **lint** — `ruff check .` and `mypy src/struaxis` on Python 3.12. Both must pass; there is no `continue-on-error`.
- **package** — `python -m build` for sdist and wheel, then `twine check dist/*`.
- **core-minimal** - installs `.[dev]` without `[http]` and runs the dependency-free contract, DAG, artifacts, ledger, gates, config, runtime, CLI and AI-preset tests to prove core and lazy adapter imports work without `httpx`.

Test expectations:

- **Offline and deterministic.** No live calls to teacher or batch endpoints, Vast.ai, Runpod, Kubernetes clusters, Hugging Face Hub, S3-compatible stores, webhook receivers, SSH hosts or other networks. No real credentials. Use fake clients/transports, temporary directories and synthetic fixtures.
- **Fast enough for the matrix.** Keep sleeps tiny and avoid timing assumptions that flake on loaded Windows or Ubuntu runners.
- **Cover failure semantics.** Cache hits/misses, resume after interruption, cache-key changes, redaction, missing optional dependencies (`AdapterUnavailableError`), retries only for `RetryableError`, cancellation, and budget/credit guardrail denials deserve explicit tests.

## Project layout and scopes

| Area | Location | Notes |
| --- | --- | --- |
| DAG core | `src/struaxis/core/` | Nodes, pipelines, bindings, validation, contexts, errors, type markers |
| Artifacts | `src/struaxis/artifacts/` | `ArtifactRef`, CAS, reference artifacts |
| Ledger | `src/struaxis/ledger/` | SQLite schema, migrations, run/attempt/artifact/usage/lease records |
| Runtime | `src/struaxis/runtime/` | Scheduler, cache/resume engine, subprocess worker protocol |
| Executors | `src/struaxis/adapters/executors/` | Local, subprocess, thread/async pools, SSH remote jobs |
| Teacher adapter | `src/struaxis/adapters/teacher/` | OpenAI-compatible/Anthropic/Gemini async clients, budget guard, cache, retries, usage/cost |
| Provider batch APIs | `src/struaxis/adapters/batch/` | OpenAI/Anthropic/Gemini batch submission, polling, results, cancellation |
| Compute adapters | `src/struaxis/adapters/vast/`, `runpod/`, `k8s/` | Instance/Pod lifecycle, credit/balance guardrails, Kubernetes batch Jobs |
| Storage and secrets | `src/struaxis/adapters/object_store/`, `secrets/` | S3-compatible object store with SigV4; env/file/command/chained secret backends |
| Integrations | `src/struaxis/adapters/huggingface/`, `notify/`, `observability/` | Hub downloads/explicit uploads, webhooks, JSONL/OTel telemetry |
| Gates | `src/struaxis/adapters/gates/` | Schema subset, frozen-hash locks, license/provenance registry, overlap, PII, dedup |
| AI presets | `src/struaxis/ai/` | Generic, vendor-neutral presets; no model identities |
| CLI | `src/struaxis/cli/` | `plan`, `run`, `status`, `resume`, `logs`, `clean`, `graph`, `doctor`, `instances`, `runpod` |
| Docs and examples | `docs/`, `examples/` | Design, quickstart, adapter guide, runnable examples |

Scope guidance:

- Scheduler, cache, artifact and ledger changes are high-impact: cover crash/resume and hash-integrity invariants, and keep cache-key inputs explicit.
- Adapter changes need tests for missing optional dependencies, retries/timeouts, redaction and budget-denial paths. Never add a mandatory dependency to core.
- Keep model-specific logic out of upstream Struaxis; put it in your consuming project and upstream only generic, vendor-neutral pieces.
- Keep pull requests focused. Separate refactors from behavior changes so review is tractable.

## Coding style

- Follow the ruff configuration in `pyproject.toml` (line length 110; rules `E`, `F`, `I`, `UP`, `B`, `SIM`; `E501` ignored).
- Use `from __future__ import annotations`, type annotations on new public functions, small modules and dataclasses where they fit.
- mypy runs in non-strict mode on `src/struaxis` and must pass without new errors or blanket ignores. Do not silence real failures with `# type: ignore` unless narrowly justified.
- Prefer raising explicit errors from `struaxis.core.errors` over generic exceptions, and keep error messages free of secrets.
- Use ASCII unless a file already needs Unicode. LF line endings, UTF-8 encoding.
- If behavior or interfaces change, update `docs/design.md`, the README and the relevant docs in the same PR.

## License and provenance

- By submitting a contribution, you agree that it is licensed under the Apache License 2.0 (see section 5 of [`LICENSE`](LICENSE)). No separate CLA or DCO sign-off is required.
- Submit only original work, or work you can clearly license under Apache-2.0-compatible terms. Do not paste code from GPL/AGPL, unlicensed repositories, scraped sources or proprietary material.
- Preserve existing copyright, license and attribution notices. If your contribution includes third-party-derived code or data, state its origin, license and attribution in the PR description and update [`NOTICE`](NOTICE) when required.
- Do not commit model weights, datasets, tokenizer files or generated corpora to the repository. Examples and tests use tiny synthetic fixtures.
- Respect the licenses and terms of any datasets, models or APIs your code interacts with. The license/provenance gates must not be weakened without documented rationale.

## Secrets and safety

- Never commit `.env`, API keys, tokens, private keys or credentials. `.gitignore` covers common patterns, but review your diff before pushing.
- Config references secrets by environment variable name only. New logging, error and ledger paths must preserve redaction; add tests asserting secrets do not leak.
- Do not put real secrets in issues, pull requests, discussions, CI logs or screenshots.
- Changes to paid-resource guardrails (Vast.ai credit/budget checks, teacher cost accounting) must include tests proving jobs are not started and running instances are stopped when checks fail.
- To report a security vulnerability, follow [`SECURITY.md`](SECURITY.md) and use GitHub Security Advisories privately.

## Pull request process

1. Open an issue/discussion first for larger changes, public API changes or new extras.
2. Branch from `main` and keep the change focused.
3. Write or update tests first (TDD), then implementation, then docs.
4. Run locally: `python -m pytest`, `ruff check .`, `mypy src/struaxis`.
5. Fill in the pull request template, including the TDD, license/provenance and secrets checklist.
6. Conventional commit-style messages are welcome (for example `feat(teacher): cache batch responses`, `fix(ledger): ...`) but not required; clear, imperative subjects are enough.
7. Ensure all CI jobs pass (test matrix, lint, package, core-minimal, CodeQL). Maintainers may ask for changes or additional tests before merging.
8. Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.

## Reporting bugs and ideas

Use the GitHub issue forms for reproducible bugs and feature requests. Use GitHub Discussions for questions and usage help. Security issues go through private GitHub Security Advisories only. All project spaces follow the [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
