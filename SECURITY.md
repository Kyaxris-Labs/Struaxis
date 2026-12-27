# Security Policy

Struaxis is a v1.0.0 project. We welcome good-faith security reports and appreciate coordinated disclosure.

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x (including `main`) | Yes — security fixes target the latest release and `main` |
| < 1.0 / other prereleases | No |

Only the latest published 1.0.x release and the current `main` branch receive security fixes. Always test against the latest release before reporting.

## Reporting a vulnerability

**Do not open a public issue, discussion or pull request for security vulnerabilities.** Do not include secrets, API keys, tokens, credentials or private data in any public issue, log or attachment.

Report privately using GitHub Security Advisories:

1. Go to <https://github.com/Kyaxris-Labs/Struaxis/security/advisories/new> (or the repository's **Security** tab → **Advisories** → **Report a vulnerability**).
2. Describe the problem and its impact, including:
   - affected version (or commit SHA) and Python/OS environment,
   - install extras used (for example `[all]`, `[http]`),
   - reproduction steps or a proof of concept, sanitized of real credentials and private data,
   - any suggested fix or mitigation,
   - whether you have disclosed the issue elsewhere.
3. Use synthetic placeholders for keys, URLs, hostnames and data.

GitHub Security Advisories let us discuss the report privately, prepare a fix and publish an advisory. There is no dedicated security email address and no bug bounty program. This is a volunteer project, so responses are best-effort; we will acknowledge reports as time permits and ask that you allow time for a fix before public disclosure. We will credit reporters in the advisory unless you prefer otherwise.

## Scope

### In scope

- Core runtime: DAG validation, scheduler, cache/resume engine, subprocess worker protocol.
- Artifacts and ledger: content-addressed store, reference artifacts, path handling, SQLite ledger and migrations, hash validation.
- Executors: local, subprocess, thread/async pools, and the SSH remote job runner (command construction, injection, cleanup, cancellation).
- Secret handling: redaction in logs, events, errors and ledger metadata; config handling that stores env var names rather than values.
- Teacher and provider batch adapters: credential handling, request caching, retry/backoff behavior, usage/cost accounting, budget guard discipline and secret leakage in messages or errors.
- Compute adapters: Vast.ai and Runpod API key handling, credit/balance/budget/runtime guardrail bypasses, unintended auto-start or failure to stop on violation; Kubernetes job authorization, manifest construction, log access and cleanup.
- Storage and secret adapters: S3-compatible request signing and credential leakage; env/file/command/chained secret resolution and redaction.
- Hugging Face, webhook and observability adapters: token/webhook URL handling, redaction, explicit upload boundaries and telemetry leakage.
- Gates: bypasses of schema, frozen-file hash lock, license/provenance registry, overlap, PII or dedup checks when used as documented.
- CLI: command injection into local shells, unsafe file handling, unintended remote operations.
- Packaging and repository automation in this repo (optional dependency handling, workflows, publishing configuration), excluding GitHub platform issues.

### Out of scope

- Vulnerabilities in third-party services or software (teacher/batch providers, Vast.ai, Runpod, S3-compatible stores, Kubernetes, Hugging Face Hub, webhook receivers, observability backends, SSH servers, operating systems). Report those upstream, but tell us if Struaxis handling exposes users to them.
- User-written node code, user-supplied commands, model/dataset licensing, or misconfigured budgets and policies.
- Spending caused by pipelines you chose to run with limits you configured too high, or credentials leaked outside Struaxis.
- Denial of service against your own machine from pipelines you chose to execute.
- Automated scanner output without a demonstrated, actionable impact.
- GitHub platform and infrastructure vulnerabilities.

## Security model notes

- **Secrets live in environment variables.** Config refers to the env var name only. Logs, events, errors and ledger metadata are redacted, but redaction is defense in depth: never print or share raw environment values, and review anything you paste publicly.
- **Nodes are trusted code.** Nodes execute Python, subprocess commands and remote SSH commands with your privileges and credentials. Struaxis does not sandbox node code. Only run pipelines you trust.
- **Paid-resource guardrails are client-side controls.** Teacher usage/cost accounting and Vast.ai/Runpod credit, budget and runtime checks reduce accidental spend, but they are not billing enforcement. API failures, polling delays or manually created resources can still incur cost, so monitor your accounts.
- **Optional extras are lazy.** Core imports work without third-party packages; optional adapters load their dependencies (`httpx`, `huggingface_hub`, `kubernetes`, `opentelemetry-api`) only when invoked. Optional adapter dependencies are part of the supply chain you should pin and review in your own deployments.
- **No warranty.** The project is distributed under the Apache License 2.0 on an "AS IS" basis; see [`LICENSE`](LICENSE).
