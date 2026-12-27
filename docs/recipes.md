# Recipes

Six working snippets for common Struaxis jobs. The Python ones are complete scripts: run them from a checkout or project with the extras they name installed. Replace placeholder model names and instance IDs with your own. None of them store credentials in code; provider adapters read environment variables by name.

## 1. Cache from code, config files and environment values

This node depends on a helper file (`lexicon.txt`), a config file (`settings.toml`), a declared config key (`label`) and an environment variable (`SCORE_TAG`). Each one feeds the cache key, so editing any of them triggers a rerun. `explain` shows the hashes and presence flags without executing the node.

```python
from __future__ import annotations

import json
import os
import tempfile
import tomllib
from pathlib import Path

from struaxis import Engine, JSON, Pipeline, Value, node


@node(
    name="score",
    version="1",
    inputs={"value": Value},
    outputs={"result": JSON},
    config_keys=["label"],
    source_files=["lexicon.txt"],
    config_files=["settings.toml"],
    env_keys=["SCORE_TAG"],
    timeout_seconds=10,
)
def score(ctx, inputs, config):
    words = (ctx.workspace / "lexicon.txt").read_text(encoding="utf-8").split()
    settings = tomllib.loads(
        (ctx.workspace / "settings.toml").read_text(encoding="utf-8")
    )
    tag = os.environ.get("SCORE_TAG", "dev")
    return {
        "result": {
            "value": inputs["value"] * settings["scoring"]["scale"],
            "words": len(words),
            "label": config["label"],
            "tag": tag,
        }
    }


def build_pipeline(label: str = "baseline") -> Pipeline:
    return Pipeline(
        name="dependency-cache-recipe",
        nodes=[score],
        inputs={"value": Value},
        bindings={"score.value": "value"},
        config={"label": label},
    )


def main() -> None:
    os.environ["SCORE_TAG"] = "v1"
    with tempfile.TemporaryDirectory(prefix="struaxis-cache-") as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        (workspace / "lexicon.txt").write_text("alpha beta\n", encoding="utf-8")
        (workspace / "settings.toml").write_text(
            "[scoring]\nscale = 2\n", encoding="utf-8"
        )
        with Engine(home=Path(tmp) / ".struaxis", workspace=workspace) as engine:
            pipeline = build_pipeline()
            first = engine.run(pipeline, inputs={"value": 5})
            assert first.status == "succeeded", first.errors

            info = engine.explain(pipeline, "score", inputs={"value": 5})
            print(json.dumps(info["components"], indent=2, sort_keys=True))
            key_before = info["cache_key"]
            assert key_before == engine.cache_key(
                score, config=pipeline.config, resolved_inputs={"value": 5}
            )
            env_entries = {
                entry["name"]: entry for entry in info["components"]["env_keys"]
            }
            assert env_entries["SCORE_TAG"]["present"] is True
            assert len(env_entries["SCORE_TAG"]["sha256"]) == 64

            (workspace / "settings.toml").write_text(
                "[scoring]\nscale = 3\n", encoding="utf-8"
            )
            os.environ["SCORE_TAG"] = "v2"
            after_change = engine.run(build_pipeline(), inputs={"value": 5})
            assert after_change.status == "succeeded", after_change.errors
            assert after_change.cached_nodes == []

            info_after = engine.explain(build_pipeline(), "score", inputs={"value": 5})
            assert info_after["cache_key"] != key_before

            repeat = engine.run(build_pipeline(), inputs={"value": 5})
            assert repeat.cached_nodes == ["score"]
            print("first:", first.run_id, "rerun:", after_change.run_id)


if __name__ == "__main__":
    main()
```

`source_files` and `config_files` accept workspace-relative paths or globs (`*`, `**`). Missing files are recorded as missing, so creating one later changes the key too. `env_keys` stores only presence and a SHA-256 of the value. Raise `version` when something outside those files changes the node's behavior.

## 2. Fan-out with a per-item cache

`@map_node` runs `fn(ctx, item, config)` for each list element and returns a list in input order. When the list changes, only the changed items run; unchanged items come from `<home>/map_cache`. The whole-node cache still handles a repeat of the exact same list.

```python
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from struaxis import Engine, JSON, Pipeline, map_node


@map_node(
    name="classify",
    inputs={"rows": JSON},
    outputs={"labeled": JSON},
    items_input="rows",
    results_output="labeled",
    config_keys=["labels"],
    max_concurrency=4,
    retries=1,
)
def classify(ctx, row, config):
    text = str(row["text"]).lower()
    label = next((name for name in config["labels"] if name in text), "other")
    return {"id": row["id"], "label": label}


def build_pipeline(labels: list[str] | None = None) -> Pipeline:
    return Pipeline(
        name="map-recipe",
        nodes=[classify],
        inputs={"rows": JSON},
        bindings={"classify.rows": "rows"},
        config={"labels": labels or ["billing", "bug", "howto"]},
    )


def map_stats(engine: Engine, run_id: str) -> dict[str, int]:
    events = engine.ledger.list_events(run_id, limit=None)
    return next(e["data"] for e in events if e["event_type"] == "node_map_stats")


def main() -> None:
    rows = [
        {"id": "t-1", "text": "Howto reset my password"},
        {"id": "t-2", "text": "Billing charge looks wrong"},
        {"id": "t-3", "text": "Bug in the export button"},
    ]
    changed_rows = rows[:2] + [{"id": "t-4", "text": "Howto invite a teammate"}]

    with tempfile.TemporaryDirectory(prefix="struaxis-map-recipe-") as tmp:
        root = Path(tmp)
        with Engine(home=root / ".struaxis", workspace=root) as engine:
            first = engine.run(build_pipeline(), inputs={"rows": rows})
            assert first.status == "succeeded", first.errors
            assert map_stats(engine, first.run_id) == {
                "items": 3,
                "cached_items": 0,
                "executed_items": 3,
                "retries": 0,
            }

            changed = engine.run(build_pipeline(), inputs={"rows": changed_rows})
            assert changed.status == "succeeded", changed.errors
            assert changed.cached_nodes == []
            assert map_stats(engine, changed.run_id)["cached_items"] == 2
            assert map_stats(engine, changed.run_id)["executed_items"] == 1

            ref = changed.outputs["classify"]["labeled"]
            print(json.dumps(json.loads(engine.artifacts.read_bytes(ref)), indent=2))


if __name__ == "__main__":
    main()
```

The item cache key covers canonical item JSON, node version and source fingerprint, `source_files`, `config_files`, `env_keys`, the selected config subset, executor, input/output names and `timeout_seconds`. A different `labels` config runs all items again. `--no-cache`, `--force`, `--force-node` or `cache=False` disables item-cache reads and writes. Only `RetryableError` retries create per-item retries; other item failures fail the map node with the item index (and `id` when the item has one). The callable is synchronous and shares the node's `ctx` and work directory across threads, so don't write to the same output filename from multiple items.

## 3. Managed Vast.ai lease, auto-stop and cost report

This starts an existing Vast.ai instance only if the credit and hourly/total budget checks pass, opens a ledger lease with a 4-hour TTL, heartbeats it, and stops/releases it on context exit (including exceptions). Reaping expired leases is explicit; call `enforce_expired()` on startup or from a small cron job to catch crashes.

```python
from __future__ import annotations

from struaxis import Ledger
from struaxis.adapters.lifecycle import LeasePolicy
from struaxis.adapters.vast import BudgetPolicy, VastClient, VastCreditGuard
from struaxis.costs import cost_report

INSTANCE_ID = 12345678  # an existing Vast.ai instance ID
RUN_ID = "gpu-run-1"

with Ledger(".struaxis/ledger.sqlite3") as ledger:
    if ledger.get_run(RUN_ID) is None:
        ledger.create_run(RUN_ID, "gpu-recipe")

    client = VastClient()  # reads VAST_API_KEY at request time
    try:
        guard = VastCreditGuard(
            client,
            BudgetPolicy(
                min_credit_usd=5.0,
                max_hourly_usd=2.0,
                max_runtime_hours=4.0,
                max_total_usd=5.0,
            ),
            ledger=ledger,
        )
        manager = guard.lease_manager(policy=LeasePolicy(ttl_seconds=4 * 3600))

        with guard.managed_start(
            INSTANCE_ID,
            hourly_cost=1.25,
            metadata={"run_id": RUN_ID, "node_name": "train"},
            manager=manager,
        ) as lease:
            print("lease:", lease.lease_id, "expires:", lease.expires_at)
            client.wait_ready(INSTANCE_ID, timeout=300.0, poll_interval=5.0)
            # Run your remote job here. Heartbeats renew the lease expiry.
            manager.heartbeat(lease.lease_id, extend_seconds=600)

        # Exiting the context stopped the instance and released the lease.
        reaped = manager.enforce_expired()
        print("expired leases reaped:", reaped)

        report = cost_report(ledger, run_id=RUN_ID)
        print("lease estimate USD:", report["totals"]["lease_spend_usd"])
        print("released leases:", len(report["leases"]["released_leases"]))
    finally:
        client.close()
```

Preflight runs before `start_instance`; a denied decision raises `VastCreditError` and starts nothing. On a normal exit the lease closes with reason `finished`; an exception or cancellation closes it with `error` or `cancelled` before the original exception propagates. If the stop callback fails, the lease still releases and close metadata records `stop_error`; `close_lease` raises `RemoteLeaseError` on a normal exit, while an unwinding body exception wins. The Runpod guard mirrors this with `RunpodBalanceGuard.managed_start(pod_id, ...)` and `RunpodGuardPolicy`. `lease_spend_usd` is an estimate from `hourly_cost` and elapsed lease time, not a provider invoice. For TTL behavior without `managed_start`, call `manager.enforce_expired()`/`manager.reap_orphans()` yourself; `struaxis doctor` only reports active and expired leases.

The same numbers show up in the CLI:

```bash
struaxis costs --run-id gpu-run-1
struaxis doctor
```

## 4. Provider batch: submit, resume from the ledger, budget

Provider batches outlive one process, so `BatchExecutor` records events and lets a later run attach by batch ID or by the latest ledger event. `results()` records aggregate token usage and cost once per batch, and the persistent teacher budget seeds from ledger usage on construction.

```python
from __future__ import annotations

from struaxis import Ledger
from struaxis.adapters.batch import BatchExecutor, BatchRequest, OpenAIBatchProvider
from struaxis.adapters.teacher import PersistentTeacherBudgetGuard, TeacherBudgetPolicy
from struaxis.costs import cost_report

RUN_ID = "batch-run-1"
LEDGER_PATH = ".struaxis/ledger.sqlite3"
PRICING = {"input_cost_per_million": 0.15, "output_cost_per_million": 0.60}

requests = [
    BatchRequest(
        "row-1",
        [{"role": "user", "content": "Summarize this ticket in one line: ..."}],
        {"max_tokens": 64},
    ),
    BatchRequest(
        "row-2",
        [{"role": "user", "content": "Summarize this ticket in one line: ..."}],
        {"max_tokens": 64},
    ),
]

# Process 1: submit and return immediately.
with Ledger(LEDGER_PATH) as ledger:
    if ledger.get_run(RUN_ID) is None:
        ledger.create_run(RUN_ID, "batch-recipe")
    budget = PersistentTeacherBudgetGuard(
        TeacherBudgetPolicy(max_requests=100, max_spend_usd=0.50),
        ledger=ledger,
        run_id=RUN_ID,
        provider="openai",
        **PRICING,
    )
    provider = OpenAIBatchProvider(model="your-model", budget=budget, **PRICING)
    with BatchExecutor(provider, ledger=ledger, run_id=RUN_ID, node_name="author") as executor:
        job = executor.submit(requests, estimated_cost_usd=0.05)
        print("submitted:", job.batch_id, job.status)

# Process 2 (later, or after a crash): attach from the stored batch_submitted event.
with Ledger(LEDGER_PATH) as ledger:
    budget = PersistentTeacherBudgetGuard(
        TeacherBudgetPolicy(max_requests=100, max_spend_usd=0.50),
        ledger=ledger,
        run_id=RUN_ID,
        provider="openai",
        **PRICING,
    )
    provider = OpenAIBatchProvider(model="your-model", budget=budget, **PRICING)
    with BatchExecutor(provider, ledger=ledger, run_id=RUN_ID, node_name="author") as executor:
        job = executor.resume_from_event()  # or executor.resume("batch_id")
        completed = executor.wait(job.batch_id, timeout=3600.0, poll_interval=15.0)
        results = executor.results()  # records aggregate usage and budget once
        for result in results:
            if result.error:
                print("failed:", result.custom_id, result.error)
            else:
                print(result.custom_id, result.content)
        print(completed.status, "budget requests:", budget.requests)
    print("batch spend USD:", cost_report(ledger, run_id=RUN_ID)["totals"]["usage_spend_usd"])
```

A few behaviors worth knowing before you wire this up:

- `max_spend_usd=0.50` is a hard cap. On `submit`, the budget guard needs a cost estimate; pass `estimated_cost_usd=...` as above or the guard denies safely because the projected cost is unknown. `max_requests` and token caps don't need an estimate.
- Set both `input_cost_per_million` and `output_cost_per_million` on the provider to get a non-zero `cost_usd` on the aggregate usage row. Tokens are recorded either way; unpriced batches record `cost_usd: 0.0`.
- `batch_submitted`, `batch_attached`, terminal events (`batch_completed`, `batch_failed`, `batch_canceled`, `batch_expired`) and `batch_usage_recorded` are written to the run's event log once per batch ID. Calling `results()` twice, or attaching from a second process, doesn't write a second usage row.
- Failed, expired and canceled batches record their terminal event but no usage row and no budget spend. Per-request failures inside a completed batch come back as `BatchResult` objects with `error` set and `content=None`.
- The Anthropic and Gemini providers accept the same `ledger`, `run_id`, `node_name`, pricing and `budget` arguments. `BatchExecutor.attach(batch_id)` works when you already know the ID.

## 5. Verify, export and garbage-collect a run

`verify_run` checks every CAS blob and reference file recorded for the run. `export_run_bundle` writes a portable directory or `.zip` only after verification passes, redacting logs and metadata. `garbage_collect` prunes unreferenced ledger artifact rows and CAS blobs; reference workspace files are never touched.

```python
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from struaxis import Engine, File, JSON, Pipeline, node
from struaxis.runtime.provenance import export_run_bundle, garbage_collect, verify_run

TOKEN = "recipe-secret-token-123"


@node(name="make_report", outputs={"report": File, "features": File, "meta": JSON})
def make_report(ctx, inputs, config):
    ctx.logger.info("starting report with token=%s", config.get("api_token", ""))
    report = ctx.output_path("report")
    report.write_text("row,count\na,2\nb,3\n", encoding="utf-8")

    features = ctx.workspace / "exports" / "features.csv"
    features.parent.mkdir(parents=True, exist_ok=True)
    features.write_text("feature,weight\nx,0.5\n", encoding="utf-8")
    ctx.reference_output("features")

    return {"report": report, "features": features, "meta": {"rows": 2}}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="struaxis-provenance-") as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        pipeline = Pipeline(
            name="provenance-recipe",
            nodes=[make_report],
            config={"api_token": TOKEN},
        )
        with Engine(
            home=root / "home", workspace=workspace, secrets=(TOKEN,)
        ) as engine:
            result = engine.run(pipeline)
            assert result.status == "succeeded", result.errors
            run_id = result.run_id

            verification = verify_run(engine.ledger, engine.workspace, run_id)
            assert verification["ok"], verification
            print("checked outputs:", verification["checked"])

            bundle_dir = root / "bundle"
            export = export_run_bundle(
                engine.ledger,
                engine.workspace,
                run_id,
                bundle_dir,
                secrets=(TOKEN,),
                artifacts=engine.artifacts,
            )
            zip_report = export_run_bundle(
                engine.ledger,
                engine.workspace,
                run_id,
                root / "bundle.zip",
                include_logs=False,
                secrets=(TOKEN,),
                artifacts=engine.artifacts,
            )
            print("files in bundle:", len(export["files"]))
            print("zip sha256:", zip_report["archive_sha256"])

            manifest = json.loads(
                (bundle_dir / "manifest.json").read_text(encoding="utf-8")
            )
            assert manifest["verification"]["ok"] is True
            assert TOKEN not in (bundle_dir / "manifest.json").read_text(encoding="utf-8")
            log_text = (bundle_dir / "logs" / "make_report" / "attempt-1.log").read_text(
                encoding="utf-8"
            )
            assert TOKEN not in log_text and "[REDACTED]" in log_text
            features_entry = next(
                item for item in manifest["outputs"] if item["name"] == "features"
            )
            assert features_entry["storage"] == "reference"
            assert features_entry["bundle_path"] is None

            orphan = engine.artifacts.put_bytes(b"orphan blob")
            dry = garbage_collect(engine.ledger, engine.artifacts, dry_run=True)
            assert dry["would_delete_cas_blobs"] == 1
            print("would free bytes:", dry["would_free_bytes"])

            real = garbage_collect(engine.ledger, engine.artifacts)
            print("deleted blobs:", real["cas_blobs_deleted"])
            assert not engine.artifacts.blob_path(orphan.sha256).exists()
            assert (workspace / "exports" / "features.csv").is_file()


if __name__ == "__main__":
    main()
```

Bundle details: `.zip` targets are written to a temp file and replaced atomically; directory targets must not exist or must be empty. The bundle holds `manifest.json`, `README.md`, CAS blobs at `artifacts/<sha256>` (each digest once) and redacted attempt logs under `logs/`. Reference artifacts appear in the manifest with their workspace path and hash, but their bytes aren't copied. Passing `verify=True` (the default) raises `ProvenanceError` before writing if anything is missing or corrupt; `verify=False` / `--no-verify` skips that check.

`garbage_collect` first reads live CAS hashes from `node_outputs`, then removes artifact rows no output references, then deletes CAS blobs whose hash isn't live. Malformed or temporary CAS entries are left alone. `clean --run RUN_ID --yes` deletes a run and cascades its rows; run `gc` (or `clean --cas --yes`) afterward to free blobs that are no longer referenced. `<home>/map_cache` isn't collected.

CLI equivalents (with home `.struaxis` and the config's `[run].secrets_env` used for redaction):

```bash
struaxis export <run-id> --out bundle.zip --config struaxis.toml
struaxis gc --dry-run
struaxis gc
```

## 6. Kubernetes Job with secrets, volumes and scheduling

`KubernetesJobConfig` carries the pod defaults and `submit_job` takes per-call overrides. Job manifests are plain `batch/v1` dicts passed to the official client; `env_from_secrets` and `env_from_config_maps` reference Kubernetes Secret and ConfigMap names rather than embedding values in the Job.

```python
from __future__ import annotations

from struaxis.adapters.k8s import KubernetesJobBackend, KubernetesJobConfig

config = KubernetesJobConfig(
    namespace="default",
    image="ghcr.io/example/trainer:1.0",
    service_account="trainer",
    env={"MODE": "train"},
    env_from_secrets=["trainer-secrets"],
    env_from_config_maps=["trainer-config"],
    volumes=[
        {
            "name": "checkpoints",
            "persistentVolumeClaim": {"claimName": "checkpoints-pvc"},
        },
        {"name": "scratch", "emptyDir": {"sizeLimit": "20Gi"}},
        {
            "name": "creds",
            "secret": {"secretName": "trainer-creds", "defaultMode": 0o600},
        },
    ],
    volume_mounts=[
        {"name": "checkpoints", "mountPath": "/checkpoints"},
        {"name": "scratch", "mountPath": "/scratch"},
        {"name": "creds", "mountPath": "/var/run/creds", "readOnly": True},
    ],
    resources={
        "requests": {"cpu": "2", "memory": "8Gi"},
        "limits": {"nvidia.com/gpu": "1"},
    },
    node_selector={"accelerator": "nvidia"},
    tolerations=[
        {
            "key": "gpu",
            "operator": "Equal",
            "value": "true",
            "effect": "NoSchedule",
        }
    ],
    affinity={
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [
                    {
                        "matchExpressions": [
                            {"key": "zone", "operator": "In", "values": ["us-east-1a"]}
                        ]
                    }
                ]
            }
        }
    },
    priority_class_name="training-high",
    backoff_limit=2,
    active_deadline_seconds=6 * 3600,
    ttl_seconds_after_finished=3600,
    job_label="batch.kubernetes.io/job-name",
)

with KubernetesJobBackend(config=config) as backend:
    job = backend.submit_job(
        "train-run-1",
        ["python", "train.py", "--config", "/checkpoints/train.yaml"],
        env={"RUN_ID": "run-1"},              # merged over config.env
        node_selector={"pool": "gpu"},        # merged over config.node_selector
    )
    print("submitted:", job.name, job.status)
    try:
        finished = backend.wait_for_job(
            job.name, timeout=6 * 3600, poll_interval=10.0
        )
        print("finished:", finished.status, finished.reason)
    except Exception:
        print(backend.logs(job.name, tail_lines=200))
        backend.cancel_job(job.name, propagation_policy="Background")
        raise
```

Merge and validation rules:

- Per-call `env`, `labels` and `node_selector` merge over config values; call values win. Fields such as `resources`, `env_from_secrets`, `env_from_config_maps`, `volumes`, `volume_mounts`, `tolerations`, `affinity`, `priority_class_name`, `service_account`, `backoff_limit`, `active_deadline_seconds` and `ttl_seconds_after_finished` replace config values when provided (an empty list like `env_from_secrets=[]` counts as provided).
- `volumes` accepts exactly one source per entry from `persistentVolumeClaim`, `configMap`, `secret` or `emptyDir`; other Kubernetes volume types aren't supported by the validator. Volume names and Secret/ConfigMap references must be valid DNS-1123 labels and unique. Every `volume_mounts[].name` must match a declared volume, `mountPath` can't contain `:`, and `mountPropagation` is limited to `None`, `HostToContainer` or `Bidirectional`.
- `tolerations` allow `key`, `operator` (`Equal` or `Exists`), `value`, `effect` (`NoSchedule`, `PreferNoSchedule`, `NoExecute`) and non-negative `tolerationSeconds`. `node_selector` values must be strings. `env_from_secrets` and `env_from_config_maps` take DNS-1123 names.
- `affinity` is checked only as a mapping with non-empty string keys and JSON-like values; Struaxis doesn't validate the Kubernetes affinity schema, so the API server may reject a typo at submit time. `resources` is deep-copied and checks only that `requests`/`limits` are mappings when present.
- `job_label` defaults to `job-name`, which matches older Job controllers. Newer clusters may only set `batch.kubernetes.io/job-name`; set `job_label` accordingly so `logs()` finds the Job's pods. Failed pod counts are informational; only `Complete`/`Failed` Job conditions are terminal.

The backend loads kubeconfig lazily on first API call (or uses in-cluster config with `in_cluster=True`) and closes only clients it created; injected `batch_api`/`core_api` objects stay untouched. Pass `labels=` or `env=` per call when a run needs its own metadata.
