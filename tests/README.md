# Struaxis tests

Tests are grouped by the part of Struaxis they cover. Run them from the repository root;
`pytest` discovers every `test_*.py` under `tests/`:

```bash
python -m pytest
python -m pytest tests/core tests/runtime
python -m pytest --cov=struaxis --cov-report=term-missing
```

| Directory | Scope |
| --- | --- |
| `core/` | Public contracts, pipeline/DAG validation, and config loading/validation. |
| `runtime/` | Engine scheduling/cache/resume, artifacts and CAS integrity, SQLite ledger, and executors. |
| `adapters/` | Gates, teacher adapter, Vast.ai adapter, and other optional-dependency adapters. |
| `ai/` | AI presets and related node helpers. |
| `cli/` | CLI commands, config handling, and end-to-end command flows. |

Tests must stay offline, deterministic and dependency-free outside the optional extras they target.
Put new tests in the directory matching the code they exercise; adapter tests that require optional
dependencies belong in `adapters/` and should also cover the missing-dependency error path.
