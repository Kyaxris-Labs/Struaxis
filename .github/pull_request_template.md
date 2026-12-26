## Summary

<!-- What does this change do, and why? Link the relevant issue or discussion. -->

## Type of change

- [ ] Bug fix
- [ ] Feature / enhancement
- [ ] Documentation / examples
- [ ] Refactor / maintenance
- [ ] CI / packaging

## TDD and tests

- [ ] I wrote or updated a failing test first (or explained below why a test is not applicable)
- [ ] New behavior and bug fixes are covered by tests
- [ ] Tests are offline and deterministic (no live network calls, real credentials, or paid API usage)
- [ ] `python -m pytest` passes locally
- [ ] `ruff check .` passes locally
- [ ] `mypy src/struaxis` passes locally

## Design and docs

- [ ] Change is consistent with `docs/design.md` (or the design doc is updated in this PR)
- [ ] README / docs / `CHANGELOG.md` `[Unreleased]` updated for user-visible changes
- [ ] Core stays stdlib-only; optional dependencies are lazy adapter imports behind extras
- [ ] No vendor or model identifiers were added to core or AI presets

## Safety, license and secrets

- [ ] No secrets, tokens, `.env` files, private keys or private data in code, tests, fixtures, logs or screenshots
- [ ] New logging/error/ledger paths preserve secret redaction, with tests
- [ ] Guardrail changes include tests proving jobs are not started or continued when credit/budget checks fail
- [ ] I have the right to submit this work under Apache-2.0; any borrowed code or data is attributed with its license and provenance above
- [ ] No model weights, datasets or generated corpora were added to the repository

## Breaking changes and migration

<!-- Note any API, config or CLI changes. v0.1 APIs are still being finalized. -->

## Related issues

<!-- Fixes #... / Relates to #... -->
