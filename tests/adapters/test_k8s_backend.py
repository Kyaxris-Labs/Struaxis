"""Offline tests for the optional Kubernetes Batch v1 Job backend.

These tests never import the ``kubernetes`` package: API access is exercised
through injected fake BatchV1Api/CoreV1Api objects, and the lazy loader is
either monkeypatched or the import is blocked.
"""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from struaxis.adapters.k8s import (
    ALLOWED_PROPAGATION_POLICIES,
    KubernetesError,
    KubernetesJob,
    KubernetesJobBackend,
    KubernetesJobConfig,
    KubernetesJobConfigError,
    KubernetesJobError,
    KubernetesJobFailedError,
    KubernetesJobNotFoundError,
    KubernetesJobTimeoutError,
    build_label_selector,
)
from struaxis.adapters.k8s import jobs as k8s_jobs_module
from struaxis.core.errors import AdapterUnavailableError, StruaxisError

ENV_SECRET = "env-secret-value-123"
CALL_SECRET = "call-secret-value-456"
API_SECRET = "api-secret-token-789"


class FakeApiException(Exception):
    """Mimics kubernetes.client.rest.ApiException without importing it."""

    def __init__(self, status: int, reason: str = "", body: Any = None) -> None:
        super().__init__(f"fake api error {status}")
        self.status = status
        self.reason = reason
        self.body = body


class StatusCodeError(Exception):
    """Exception exposing ``status_code`` and ``message`` instead of ``status``."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _raise_if_exception(value: Any) -> Any:
    if isinstance(value, Exception):
        raise value
    return value


class FakeBatchV1Api:
    """Records Batch v1 calls and returns configured results or raises."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.create_result: Any = None
        self.read_results: Any = None
        self.list_results: Any = {"items": []}
        self.delete_results: Any = None
        self.closed = 0

    def _resolve(self, value: Any, **kwargs: Any) -> Any:
        _raise_if_exception(value)
        if callable(value):
            return value(**kwargs)
        return value

    def create_namespaced_job(self, namespace: str, body: dict[str, Any]) -> Any:
        self.calls.append(("create_namespaced_job", {"namespace": namespace, "body": body}))
        return self._resolve(self.create_result, namespace=namespace, body=body)

    def read_namespaced_job(self, name: str, namespace: str) -> Any:
        self.calls.append(("read_namespaced_job", {"name": name, "namespace": namespace}))
        return self._resolve(self.read_results, name=name, namespace=namespace)

    def list_namespaced_job(self, namespace: str, **kwargs: Any) -> Any:
        self.calls.append(("list_namespaced_job", {"namespace": namespace, **kwargs}))
        return self._resolve(self.list_results, namespace=namespace, **kwargs)

    def delete_namespaced_job(self, name: str, namespace: str, **kwargs: Any) -> Any:
        self.calls.append(
            ("delete_namespaced_job", {"name": name, "namespace": namespace, **kwargs})
        )
        return self._resolve(self.delete_results, name=name, namespace=namespace, **kwargs)

    def close(self) -> None:
        self.closed += 1


class FakeCoreV1Api:
    """Records Core v1 pod/log calls and returns configured results or raises."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.pod_list_results: Any = {"items": []}
        self.log_results: Any = ""
        self.closed = 0

    def _resolve(self, value: Any, **kwargs: Any) -> Any:
        _raise_if_exception(value)
        if callable(value):
            return value(**kwargs)
        return value

    def list_namespaced_pod(self, namespace: str, **kwargs: Any) -> Any:
        self.calls.append(("list_namespaced_pod", {"namespace": namespace, **kwargs}))
        return self._resolve(self.pod_list_results, namespace=namespace, **kwargs)

    def read_namespaced_pod_log(self, name: str, namespace: str, **kwargs: Any) -> Any:
        self.calls.append(
            ("read_namespaced_pod_log", {"name": name, "namespace": namespace, **kwargs})
        )
        return self._resolve(self.log_results, name=name, namespace=namespace, **kwargs)

    def close(self) -> None:
        self.closed += 1


def _config(**overrides: Any) -> KubernetesJobConfig:
    values: dict[str, Any] = {
        "namespace": "ml",
        "image": "registry.example/trainer:1",
    }
    values.update(overrides)
    return KubernetesJobConfig(**values)


def _make_backend(
    config: KubernetesJobConfig | None = None,
    *,
    batch: FakeBatchV1Api | None = None,
    core: FakeCoreV1Api | None = None,
    **kwargs: Any,
) -> tuple[KubernetesJobBackend, FakeBatchV1Api, FakeCoreV1Api]:
    resolved_config = _config() if config is None else config
    resolved_batch = FakeBatchV1Api() if batch is None else batch
    resolved_core = FakeCoreV1Api() if core is None else core
    backend = KubernetesJobBackend(
        resolved_config,
        batch_api=resolved_batch,
        core_api=resolved_core,
        **kwargs,
    )
    return backend, resolved_batch, resolved_core


def _job_payload(
    name: str = "train-1",
    namespace: str = "ml",
    *,
    status: Any = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace},
    }
    if status is not None:
        payload["status"] = status
    return payload


def _pod(
    name: str,
    phase: str = "Running",
    created: str = "2026-01-01T00:00:00Z",
) -> dict[str, Any]:
    return {
        "metadata": {"name": name, "creationTimestamp": created},
        "status": {"phase": phase},
    }


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeKubeConfigModule:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.error = error

    def _record(self, name: str, kwargs: dict[str, Any]) -> None:
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error

    def load_kube_config(self, **kwargs: Any) -> None:
        self._record("load_kube_config", kwargs)

    def load_incluster_config(self, **kwargs: Any) -> None:
        self._record("load_incluster_config", kwargs)


def _fake_k8s_modules(
    loader: FakeKubeConfigModule, created: list[tuple[str, Any]]
) -> Any:
    class ApiClient:
        def __init__(self, configuration: Any = None) -> None:
            self.configuration = configuration
            self.closed = 0
            created.append(("ApiClient", self))

        def close(self) -> None:
            self.closed += 1

    class BatchV1Api:
        def __init__(self, api_client: Any = None) -> None:
            self.api_client = api_client
            created.append(("BatchV1Api", self))

        def list_namespaced_job(self, namespace: str, **kwargs: Any) -> dict[str, Any]:
            return {"items": []}

    class CoreV1Api:
        def __init__(self, api_client: Any = None) -> None:
            self.api_client = api_client
            created.append(("CoreV1Api", self))

    return SimpleNamespace(
        client=SimpleNamespace(
            ApiClient=ApiClient,
            BatchV1Api=BatchV1Api,
            CoreV1Api=CoreV1Api,
        ),
        config=loader,
    )


# ---------------------------------------------------------------------------
# Configuration and errors
# ---------------------------------------------------------------------------


def test_config_defaults_validation_and_defensive_copy():
    default = KubernetesJobConfig()
    assert default.namespace == "default"
    assert default.name_prefix == "struaxis"
    assert default.image is None
    assert default.service_account is None
    assert default.env is None
    assert default.resources is None
    assert default.labels is None
    assert default.backoff_limit == 0
    assert default.active_deadline_seconds is None
    assert default.ttl_seconds_after_finished is None
    assert default.image_pull_policy is None
    assert default.restart_policy == "Never"
    assert default.job_label == "job-name"

    source_env = {"A": "1"}
    source_labels = {"app": "struaxis"}
    source_resources = {"requests": {"cpu": "1"}}
    config = KubernetesJobConfig(
        image="img:1",
        env=source_env,
        labels=source_labels,
        resources=source_resources,
        active_deadline_seconds=1,
        ttl_seconds_after_finished=0,
        backoff_limit=2,
        image_pull_policy="IfNotPresent",
        restart_policy="OnFailure",
        job_label="batch.kubernetes.io/job-name",
    )
    source_env["A"] = "changed"
    source_labels["app"] = "changed"
    source_resources["requests"]["cpu"] = "2"
    assert config.env == {"A": "1"}
    assert config.labels == {"app": "struaxis"}
    assert config.resources == {"requests": {"cpu": "1"}}

    with pytest.raises(FrozenInstanceError):
        config.namespace = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"namespace": ""},
        {"namespace": "Bad"},
        {"namespace": "name_with_underscore"},
        {"namespace": "a" * 64},
        {"namespace": None},
        {"name_prefix": ""},
        {"name_prefix": "Bad"},
        {"image": "   "},
        {"image": 5},
        {"service_account": ""},
        {"service_account": 5},
        {"backoff_limit": -1},
        {"backoff_limit": True},
        {"backoff_limit": 1.5},
        {"active_deadline_seconds": 0},
        {"active_deadline_seconds": -5},
        {"active_deadline_seconds": True},
        {"ttl_seconds_after_finished": -1},
        {"ttl_seconds_after_finished": True},
        {"image_pull_policy": "Sometimes"},
        {"restart_policy": "Always"},
        {"env": "not-a-mapping"},
        {"env": {"": "x"}},
        {"env": {"A": 1}},
        {"labels": "app=x"},
        {"labels": {"app": 1}},
        {"labels": {"": "x"}},
        {"resources": ["cpu"]},
        {"resources": {"requests": "1"}},
        {"resources": {"requests": {"cpu": 1}, 5: "x"}},
        {"job_label": ""},
        {"job_label": "bad label"},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(KubernetesJobConfigError):
        KubernetesJobConfig(**kwargs)


def test_config_and_backend_repr_hide_env_values():
    config = _config(env={"SECRET_TOKEN": ENV_SECRET, "PLAIN": "visible-value"})
    config_text = repr(config)
    assert ENV_SECRET not in config_text
    assert "visible-value" not in config_text
    assert "SECRET_TOKEN" in config_text
    assert "PLAIN" in config_text
    assert "registry.example/trainer:1" in config_text

    backend, _, _ = _make_backend(config)
    backend_text = repr(backend)
    assert ENV_SECRET not in backend_text
    assert "visible-value" not in backend_text
    assert "ml" in backend_text
    assert "5.0" in backend_text


def test_error_hierarchy_and_redaction():
    assert issubclass(KubernetesError, StruaxisError)
    assert issubclass(KubernetesJobError, KubernetesError)
    for cls in (
        KubernetesJobNotFoundError,
        KubernetesJobTimeoutError,
        KubernetesJobFailedError,
    ):
        assert issubclass(cls, KubernetesJobError)
    assert issubclass(KubernetesJobConfigError, KubernetesError)
    assert issubclass(KubernetesJobConfigError, ValueError)

    err = KubernetesJobError(
        "failed with Bearer abc.def and token=xyz999",
        status_code=500,
        reason="token=reason-secret",
    )
    assert err.status_code == 500
    text = str(err)
    assert "abc.def" not in text
    assert "xyz999" not in text
    assert "reason-secret" not in (err.reason or "")
    assert "[REDACTED]" in text

    not_found = KubernetesJobNotFoundError(
        "Kubernetes job 'x' was not found in namespace 'default'"
    )
    assert not_found.status_code == 404
    assert "not found" in str(not_found)


# ---------------------------------------------------------------------------
# KubernetesJob parsing
# ---------------------------------------------------------------------------


def test_job_from_api_parses_dict_payload():
    payload = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "train-1", "namespace": "ml"},
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {"name": "job", "env": [{"name": "TOKEN", "value": ENV_SECRET}]}
                    ]
                }
            }
        },
        "status": {
            "active": 0,
            "succeeded": 1,
            "failed": 0,
            "startTime": "2026-01-01T00:00:00Z",
            "completionTime": "2026-01-01T00:05:00Z",
            "conditions": [
                {
                    "type": "Complete",
                    "status": "True",
                    "reason": "Completed",
                    "message": "job done",
                    "lastTransitionTime": "2026-01-01T00:05:00Z",
                }
            ],
        },
    }
    job = KubernetesJob.from_api(payload)

    assert job.name == "train-1"
    assert job.namespace == "ml"
    assert job.status == "Complete"
    assert job.active == 0
    assert job.succeeded == 1
    assert job.failed == 0
    assert job.conditions == (
        {
            "type": "Complete",
            "status": "True",
            "reason": "Completed",
            "message": "job done",
            "last_transition_time": "2026-01-01T00:05:00Z",
        },
    )
    assert job.started_at == "2026-01-01T00:00:00Z"
    assert job.completed_at == "2026-01-01T00:05:00Z"
    assert job.reason == "Completed"
    assert job.message == "job done"
    assert job.is_complete is True
    assert job.is_failed is False
    assert job.active_pods == 0
    assert job.succeeded_pods == 1
    assert job.failed_pods == 0
    assert (
        job.raw["spec"]["template"]["spec"]["containers"][0]["env"][0]["value"]
        == ENV_SECRET
    )
    assert job.raw_status["succeeded"] == 1
    text = repr(job)
    assert ENV_SECRET not in text
    assert "job done" not in text
    assert "train-1" in text
    assert "Complete" in text


def test_job_from_api_parses_attribute_style_objects():
    condition = SimpleNamespace(
        type="Failed",
        status="True",
        reason="BackoffLimitExceeded",
        message="Job has reached the specified backoff limit",
        last_transition_time=datetime(2026, 2, 1, 12, 30, tzinfo=UTC),
        last_probe_time=None,
    )
    status_obj = SimpleNamespace(
        active=0,
        succeeded=0,
        failed=2,
        start_time=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
        completion_time=None,
        conditions=[condition],
        to_dict=lambda: {"active": 0, "succeeded": 0, "failed": 2},
    )
    job_obj = SimpleNamespace(
        metadata=SimpleNamespace(name="train-attr", namespace="prod"),
        status=status_obj,
        to_dict=lambda: {"metadata": {"name": "train-attr", "namespace": "prod"}},
    )

    job = KubernetesJob.from_api(job_obj)
    assert job.name == "train-attr"
    assert job.namespace == "prod"
    assert job.status == "Failed"
    assert job.failed == 2
    assert job.started_at == "2026-02-01T12:00:00+00:00"
    assert job.completed_at == "2026-02-01T12:30:00+00:00"
    assert job.conditions[0]["type"] == "Failed"
    assert job.conditions[0]["status"] == "True"
    assert job.conditions[0]["last_transition_time"] == "2026-02-01T12:30:00+00:00"
    assert job.conditions[0]["reason"] == "BackoffLimitExceeded"
    assert job.reason == "BackoffLimitExceeded"
    assert job.message == "Job has reached the specified backoff limit"
    assert job.is_failed is True
    assert job.raw_status["failed"] == 2
    assert job.raw["metadata"]["name"] == "train-attr"


@pytest.mark.parametrize(
    ("status", "expected_status", "is_complete", "is_failed"),
    [
        (None, "Pending", False, False),
        ({}, "Pending", False, False),
        ({"failed": 1}, "Pending", False, False),
        (
            {"conditions": [{"type": "FailureTarget", "status": "True"}]},
            "Pending",
            False,
            False,
        ),
        (
            {
                "failed": 2,
                "conditions": [{"type": "Failed", "status": "True"}],
            },
            "Failed",
            False,
            True,
        ),
        (
            {
                "failed": 2,
                "succeeded": 1,
                "conditions": [{"type": "Complete", "status": "True"}],
            },
            "Complete",
            True,
            False,
        ),
        ({"active": 1, "failed": 1}, "Running", False, False),
        ({"succeeded": 2}, "Running", False, False),
        (
            {
                "start_time": "2026-03-01T00:00:00Z",
                "active": 1,
                "conditions": [
                    {
                        "type": "Suspended",
                        "status": False,
                        "last_transition_time": "2026-03-01T00:00:00Z",
                    }
                ],
            },
            "Running",
            False,
            False,
        ),
    ],
)
def test_job_status_normalization(status, expected_status, is_complete, is_failed):
    payload = _job_payload(status=status)
    job = KubernetesJob.from_api(payload)
    assert job.status == expected_status
    assert job.is_complete is is_complete
    assert job.is_failed is is_failed
    if status is not None and "start_time" in status:
        assert job.started_at == "2026-03-01T00:00:00Z"
        assert job.conditions[0]["status"] == "False"


def test_job_from_api_rejects_invalid_payloads():
    for payload in (
        None,
        "not-a-job",
        {},
        {"metadata": {}},
        {"metadata": {"name": "   "}},
        {"metadata": {"name": 123}},
        {"metadata": {"name": True}},
        {"status": {}},
    ):
        with pytest.raises(KubernetesJobError):
            KubernetesJob.from_api(payload)


# ---------------------------------------------------------------------------
# submit_job
# ---------------------------------------------------------------------------


def test_submit_job_minimal_manifest_and_result():
    batch = FakeBatchV1Api()
    batch.create_result = _job_payload(
        "train-minimal", "ml", status={"active": 0, "conditions": []}
    )
    backend, _, _ = _make_backend(batch=batch)

    job = backend.submit_job("train-minimal", ["python", "train.py"])

    assert isinstance(job, KubernetesJob)
    assert job.name == "train-minimal"
    assert job.namespace == "ml"
    assert job.status == "Pending"
    assert len(batch.calls) == 1
    method, call = batch.calls[0]
    assert method == "create_namespaced_job"
    assert call["namespace"] == "ml"
    assert call["body"] == {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "train-minimal", "namespace": "ml"},
        "spec": {
            "backoffLimit": 0,
            "template": {
                "metadata": {},
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [
                        {
                            "name": "job",
                            "image": "registry.example/trainer:1",
                            "command": ["python", "train.py"],
                        }
                    ],
                },
            },
        },
    }


def test_submit_job_merges_env_labels_resources_and_overrides():
    config = _config(
        service_account="config-sa",
        env={"BASE": "1", "OVERRIDE": "config-value", "SECRET_TOKEN": ENV_SECRET},
        resources={"requests": {"cpu": "1", "memory": "1Gi"}},
        labels={"app": "struaxis", "tier": "base"},
        backoff_limit=1,
        active_deadline_seconds=120,
        ttl_seconds_after_finished=60,
        image_pull_policy="IfNotPresent",
        restart_policy="OnFailure",
    )
    backend, batch, _ = _make_backend(config=config)
    batch.create_result = None

    backend.submit_job(
        "train-full",
        ["python", "train.py", "--epochs", "2"],
        image="registry.example/trainer:2",
        env={"OVERRIDE": "call-value", "EXTRA": "2", "CALL_SECRET": CALL_SECRET},
        labels={"tier": "override", "team": "ml"},
        resources={"limits": {"memory": "2Gi", "nvidia.com/gpu": "1"}},
        active_deadline_seconds=300,
        ttl_seconds_after_finished=0,
        service_account="override-sa",
        backoff_limit=3,
    )

    body = batch.calls[0][1]["body"]
    expected_labels = {"app": "struaxis", "tier": "override", "team": "ml"}
    assert body["metadata"] == {
        "name": "train-full",
        "namespace": "ml",
        "labels": expected_labels,
    }
    assert body["spec"] == {
        "backoffLimit": 3,
        "activeDeadlineSeconds": 300,
        "ttlSecondsAfterFinished": 0,
        "template": {
            "metadata": {"labels": expected_labels},
            "spec": {
                "restartPolicy": "OnFailure",
                "serviceAccountName": "override-sa",
                "containers": [
                    {
                        "name": "job",
                        "image": "registry.example/trainer:2",
                        "command": ["python", "train.py", "--epochs", "2"],
                        "env": [
                            {"name": "BASE", "value": "1"},
                            {"name": "CALL_SECRET", "value": CALL_SECRET},
                            {"name": "EXTRA", "value": "2"},
                            {"name": "OVERRIDE", "value": "call-value"},
                            {"name": "SECRET_TOKEN", "value": ENV_SECRET},
                        ],
                        "resources": {
                            "limits": {"memory": "2Gi", "nvidia.com/gpu": "1"}
                        },
                        "imagePullPolicy": "IfNotPresent",
                    }
                ],
            },
        },
    }


def test_submit_job_uses_config_defaults_when_not_overridden():
    config = _config(
        image="registry.example/config-image:1",
        env={"MODE": "config"},
        labels={"app": "struaxis"},
        resources={"requests": {"cpu": "1"}},
        service_account="config-sa",
        backoff_limit=2,
        active_deadline_seconds=90,
        ttl_seconds_after_finished=30,
        image_pull_policy="Never",
        restart_policy="OnFailure",
    )
    backend, batch, _ = _make_backend(config=config)
    batch.create_result = None

    backend.submit_job("train-config", ["python", "-V"])

    body = batch.calls[0][1]["body"]
    assert body["metadata"]["labels"] == {"app": "struaxis"}
    assert body["spec"]["backoffLimit"] == 2
    assert body["spec"]["activeDeadlineSeconds"] == 90
    assert body["spec"]["ttlSecondsAfterFinished"] == 30
    assert body["spec"]["template"]["metadata"]["labels"] == {"app": "struaxis"}
    pod_spec = body["spec"]["template"]["spec"]
    assert pod_spec["serviceAccountName"] == "config-sa"
    assert pod_spec["restartPolicy"] == "OnFailure"
    container = pod_spec["containers"][0]
    assert container["image"] == "registry.example/config-image:1"
    assert container["env"] == [{"name": "MODE", "value": "config"}]
    assert container["resources"] == {"requests": {"cpu": "1"}}
    assert container["imagePullPolicy"] == "Never"


def test_submit_job_returns_parsed_attribute_response_and_fallback_pending():
    batch = FakeBatchV1Api()
    batch.create_result = SimpleNamespace(
        metadata=SimpleNamespace(name="train-attr", namespace="ml"),
        status=SimpleNamespace(active=1, succeeded=0, failed=0, conditions=[]),
    )
    backend, _, _ = _make_backend(batch=batch)

    job = backend.submit_job("train-attr", ["echo", "hi"])
    assert job.name == "train-attr"
    assert job.namespace == "ml"
    assert job.status == "Running"
    assert job.active == 1

    batch.create_result = None
    fallback = backend.submit_job("train-none", ["echo", "hi"])
    assert fallback.name == "train-none"
    assert fallback.namespace == "ml"
    assert fallback.status == "Pending"
    assert (fallback.active, fallback.succeeded, fallback.failed) == (0, 0, 0)

    batch.create_result = {}
    fallback_empty = backend.submit_job("train-empty", ["echo", "hi"])
    assert fallback_empty.name == "train-empty"
    assert fallback_empty.status == "Pending"


@pytest.mark.parametrize(
    ("status", "reason"),
    [(409, "Conflict"), (404, "Not Found"), (403, "Forbidden"), (500, "InternalError")],
)
def test_submit_job_wraps_api_errors_and_redacts_secrets(status, reason):
    batch = FakeBatchV1Api()
    batch.create_result = FakeApiException(
        status,
        reason,
        body=json.dumps(
            {
                "message": f"rejected {ENV_SECRET} {CALL_SECRET}",
                "token": "tok-secret",
            }
        ),
    )
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend, _, _ = _make_backend(config=config, batch=batch)

    with pytest.raises(KubernetesJobError) as excinfo:
        backend.submit_job("train-1", ["echo", "hi"], env={"CALL_SECRET": CALL_SECRET})

    err = excinfo.value
    assert not isinstance(err, KubernetesJobNotFoundError)
    assert err.status_code == status
    message = str(err)
    assert str(status) in message
    assert reason in message
    assert "train-1" in message
    assert "ml" in message
    assert ENV_SECRET not in message
    assert CALL_SECRET not in message
    assert "tok-secret" not in message
    assert "[REDACTED]" in message


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Train",
        "train_1",
        "-train",
        "train-",
        "train.1",
        "a" * 64,
        "train 1",
        None,
        123,
    ],
)
def test_submit_job_rejects_invalid_names(name):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.submit_job(name, ["echo", "hi"])
    assert batch.calls == []


@pytest.mark.parametrize(
    "command",
    [[], "echo hi", ["", "arg"], ["echo", 1], None, {"echo": "hi"}, ("echo", None)],
)
def test_submit_job_rejects_invalid_commands(command):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.submit_job("train-1", command)
    assert batch.calls == []


def test_submit_job_requires_image_and_accepts_63_char_name():
    backend, batch, _ = _make_backend(config=_config(image=None))
    with pytest.raises(KubernetesJobConfigError, match="image"):
        backend.submit_job("train-1", ["echo", "hi"])
    assert batch.calls == []

    with pytest.raises(KubernetesJobConfigError, match="image"):
        backend.submit_job("train-1", ["echo", "hi"], image="   ")
    assert batch.calls == []

    name63 = "a" * 63
    batch.create_result = None
    job = backend.submit_job(
        name63, ["echo", "hi"], image="registry.example/image:1"
    )
    assert job.name == name63
    assert job.namespace == "ml"
    assert batch.calls[0][1]["body"]["metadata"]["name"] == name63


@pytest.mark.parametrize(
    "kwargs",
    [
        {"env": {"A": 1}},
        {"env": {"": "x"}},
        {"env": ["A=1"]},
        {"labels": {"app": 1}},
        {"labels": "app=x"},
        {"resources": {"requests": "1"}},
        {"resources": "cpu=1"},
        {"active_deadline_seconds": 0},
        {"active_deadline_seconds": -1},
        {"active_deadline_seconds": True},
        {"active_deadline_seconds": 1.5},
        {"ttl_seconds_after_finished": -1},
        {"ttl_seconds_after_finished": True},
        {"service_account": ""},
        {"service_account": 5},
        {"backoff_limit": -1},
        {"backoff_limit": True},
        {"backoff_limit": "2"},
    ],
)
def test_submit_job_validates_optional_overrides(kwargs):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.submit_job("train-1", ["echo", "hi"], **kwargs)
    assert batch.calls == []


# ---------------------------------------------------------------------------
# get_job / list_jobs
# ---------------------------------------------------------------------------


def test_get_job_parses_response_and_calls_api():
    batch = FakeBatchV1Api()
    batch.read_results = _job_payload(
        "train-1",
        "ml",
        status={"active": 1, "startTime": "2026-01-01T00:00:00Z"},
    )
    backend, _, _ = _make_backend(batch=batch)

    job = backend.get_job("train-1")
    assert job.name == "train-1"
    assert job.namespace == "ml"
    assert job.status == "Running"
    assert job.started_at == "2026-01-01T00:00:00Z"
    assert batch.calls == [
        ("read_namespaced_job", {"name": "train-1", "namespace": "ml"})
    ]


def test_get_job_not_found_and_api_error_redaction():
    batch = FakeBatchV1Api()
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend, _, _ = _make_backend(config=config, batch=batch)

    batch.read_results = FakeApiException(
        404,
        "Not Found",
        body=json.dumps({"message": f"missing {ENV_SECRET}", "token": "tok-secret"}),
    )
    with pytest.raises(KubernetesJobNotFoundError) as excinfo:
        backend.get_job("missing-job")
    err = excinfo.value
    assert err.status_code == 404
    message = str(err)
    assert "missing-job" in message
    assert "ml" in message
    assert "not found" in message.lower()
    assert ENV_SECRET not in message
    assert "tok-secret" not in message

    batch.read_results = StatusCodeError(403, f"forbidden {ENV_SECRET}")
    with pytest.raises(KubernetesJobError) as excinfo2:
        backend.get_job("train-1")
    err2 = excinfo2.value
    assert not isinstance(err2, KubernetesJobNotFoundError)
    assert err2.status_code == 403
    assert ENV_SECRET not in str(err2)
    assert "forbidden" in str(err2)

    with pytest.raises(KubernetesJobConfigError):
        backend.get_job("Bad_Name")
    assert len(batch.calls) == 2


def test_list_jobs_parses_and_filters():
    batch = FakeBatchV1Api()
    batch.list_results = {
        "items": [
            {
                "metadata": {"name": "job-a", "namespace": "ml"},
                "status": {
                    "succeeded": 1,
                    "conditions": [{"type": "Complete", "status": "True"}],
                },
            },
            SimpleNamespace(
                metadata=SimpleNamespace(name="job-b", namespace="ml"),
                status=SimpleNamespace(active=1, succeeded=0, failed=0, conditions=[]),
            ),
        ]
    }
    backend, _, _ = _make_backend(batch=batch)

    jobs = backend.list_jobs()
    assert [job.name for job in jobs] == ["job-a", "job-b"]
    assert [job.status for job in jobs] == ["Complete", "Running"]
    assert batch.calls[-1] == ("list_namespaced_job", {"namespace": "ml"})

    assert [job.name for job in backend.list_jobs(label_selector="app=trainer")] == [
        "job-a",
        "job-b",
    ]
    assert batch.calls[-1] == (
        "list_namespaced_job",
        {"namespace": "ml", "label_selector": "app=trainer"},
    )

    backend.list_jobs(label_selector={"team": "ml", "app": "trainer"})
    assert batch.calls[-1] == (
        "list_namespaced_job",
        {"namespace": "ml", "label_selector": "app=trainer,team=ml"},
    )

    batch.list_results = {"items": []}
    assert backend.list_jobs() == []

    batch.list_results = [_job_payload("list-direct", "ml")]
    assert [job.name for job in backend.list_jobs()] == ["list-direct"]

    batch.list_results = SimpleNamespace(items=[_job_payload("attr-list", "ml")])
    assert [job.name for job in backend.list_jobs()] == ["attr-list"]


def test_list_jobs_malformed_errors_and_label_selector_helper():
    batch = FakeBatchV1Api()
    backend, _, _ = _make_backend(batch=batch)

    batch.list_results = {"items": "not-a-list"}
    with pytest.raises(KubernetesJobError, match="items"):
        backend.list_jobs()

    batch.list_results = {"items": [{"metadata": {}}]}
    with pytest.raises(KubernetesJobError):
        backend.list_jobs()

    batch.list_results = FakeApiException(
        503, "ServiceUnavailable", body=f"unavailable token={API_SECRET}"
    )
    with pytest.raises(KubernetesJobError) as excinfo:
        backend.list_jobs()
    err = excinfo.value
    assert err.status_code == 503
    assert API_SECRET not in str(err)
    assert "[REDACTED]" in str(err)

    assert build_label_selector({"team": "ml", "app": "trainer"}) == "app=trainer,team=ml"
    assert build_label_selector({}) == ""
    with pytest.raises(KubernetesJobConfigError):
        build_label_selector({"app": "bad,value"})
    with pytest.raises(KubernetesJobConfigError):
        build_label_selector({"bad=key": "x"})
    with pytest.raises(KubernetesJobConfigError):
        build_label_selector({"app": 1})
    with pytest.raises(KubernetesJobConfigError):
        build_label_selector("app=trainer")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# wait_for_job
# ---------------------------------------------------------------------------


def _block_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden_sleep(seconds: float) -> None:
        raise AssertionError(f"real time.sleep must not be called (got {seconds})")

    monkeypatch.setattr(k8s_jobs_module.time, "sleep", forbidden_sleep)


def test_wait_for_job_polls_until_complete_without_real_sleep(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(k8s_jobs_module.time, "monotonic", clock.monotonic)
    _block_real_sleep(monkeypatch)

    responses = iter(
        [
            _job_payload("train-1", "ml", status={"active": 1, "failed": 1}),
            _job_payload(
                "train-1",
                "ml",
                status={
                    "failed": 1,
                    "succeeded": 1,
                    "conditions": [{"type": "Complete", "status": "True"}],
                },
            ),
        ]
    )
    batch = FakeBatchV1Api()
    batch.read_results = lambda name, namespace: next(responses)
    backend, _, _ = _make_backend(batch=batch)

    job = backend.wait_for_job(
        "train-1", timeout=30.0, poll_interval=5.0, sleep=clock.sleep
    )

    assert job.status == "Complete"
    assert job.is_complete is True
    assert job.is_failed is False
    assert job.succeeded == 1
    assert job.failed == 1
    assert clock.sleeps == [5.0]
    assert [call[0] for call in batch.calls] == [
        "read_namespaced_job",
        "read_namespaced_job",
    ]


@pytest.mark.parametrize(
    "status",
    [
        {
            "conditions": [
                {
                    "type": "Failed",
                    "status": "True",
                    "reason": "BackoffLimitExceeded",
                    "message": f"failed with env {ENV_SECRET}",
                }
            ]
        },
        {
            "failed": 2,
            "conditions": [
                {
                    "type": "Failed",
                    "status": "True",
                    "reason": "DeadlineExceeded",
                }
            ],
        },
    ],
)
def test_wait_for_job_raises_failed_error(monkeypatch, status):
    clock = FakeClock()
    monkeypatch.setattr(k8s_jobs_module.time, "monotonic", clock.monotonic)
    _block_real_sleep(monkeypatch)

    batch = FakeBatchV1Api()
    batch.read_results = _job_payload(
        "train-fail", "ml", status={"active": 1, **status}
    )
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend, _, _ = _make_backend(config=config, batch=batch)

    with pytest.raises(KubernetesJobFailedError) as excinfo:
        backend.wait_for_job("train-fail", timeout=60.0, sleep=clock.sleep)

    err = excinfo.value
    assert isinstance(err, KubernetesJobError)
    assert not isinstance(err, KubernetesJobNotFoundError)
    assert err.status_code is None
    message = str(err)
    assert "train-fail" in message
    assert "ml" in message
    assert "failed" in message.lower()
    assert ENV_SECRET not in message
    assert "reason=" in message or "failed pods" in message
    assert clock.sleeps == []


def test_wait_for_job_timeout_and_constructor_sleep(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(k8s_jobs_module.time, "monotonic", clock.monotonic)
    _block_real_sleep(monkeypatch)

    batch = FakeBatchV1Api()
    batch.read_results = _job_payload("train-slow", "ml", status={"active": 1})
    backend, _, _ = _make_backend(batch=batch, sleep=clock.sleep)

    with pytest.raises(KubernetesJobTimeoutError) as excinfo:
        backend.wait_for_job("train-slow", timeout=10.0, poll_interval=4.0)

    err = excinfo.value
    assert isinstance(err, KubernetesJobError)
    message = str(err)
    assert "10.0s" in message
    assert "train-slow" in message
    assert "ml" in message
    assert "Running" in message
    assert clock.sleeps == [4.0, 4.0, 2.0]
    assert [call[0] for call in batch.calls] == ["read_namespaced_job"] * 4


def test_wait_for_job_keeps_polling_on_failed_count_until_timeout(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(k8s_jobs_module.time, "monotonic", clock.monotonic)
    _block_real_sleep(monkeypatch)

    batch = FakeBatchV1Api()
    batch.read_results = _job_payload("train-retry", "ml", status={"failed": 2})
    backend, _, _ = _make_backend(batch=batch, sleep=clock.sleep)

    with pytest.raises(KubernetesJobTimeoutError) as excinfo:
        backend.wait_for_job("train-retry", timeout=10.0, poll_interval=4.0)

    assert not isinstance(excinfo.value, KubernetesJobFailedError)
    message = str(excinfo.value)
    assert "train-retry" in message
    assert "ml" in message
    assert "Pending" in message
    assert clock.sleeps == [4.0, 4.0, 2.0]
    assert [call[0] for call in batch.calls] == ["read_namespaced_job"] * 4


@pytest.mark.parametrize(
    "timeout",
    [0, -1, float("nan"), float("inf"), True, "10", None],
)
def test_wait_for_job_rejects_invalid_timeout(timeout):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.wait_for_job("train-1", timeout=timeout)
    assert batch.calls == []


@pytest.mark.parametrize(
    "poll_interval", [0, -1, -0.5, float("nan"), float("inf"), True, "5"]
)
def test_wait_for_job_rejects_invalid_poll_interval(poll_interval):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.wait_for_job("train-1", timeout=10.0, poll_interval=poll_interval)
    assert batch.calls == []

    with pytest.raises(KubernetesJobConfigError):
        backend.wait_for_job("Bad_Name", timeout=10.0, poll_interval=1.0)
    assert batch.calls == []


def test_backend_constructor_validates_poll_interval_config_and_sleep():
    batch = FakeBatchV1Api()
    core = FakeCoreV1Api()
    for poll_interval in (0, -1, float("nan"), float("inf"), True, "5"):
        with pytest.raises(KubernetesJobConfigError):
            KubernetesJobBackend(
                _config(), batch_api=batch, core_api=core, poll_interval=poll_interval
            )
    with pytest.raises(KubernetesJobConfigError):
        KubernetesJobBackend(_config(), batch_api=batch, core_api=core, sleep="nope")  # type: ignore[arg-type]
    with pytest.raises(KubernetesJobConfigError):
        KubernetesJobBackend("not-a-config", batch_api=batch, core_api=core)  # type: ignore[arg-type]
    with pytest.raises(KubernetesJobConfigError):
        KubernetesJobBackend(
            _config(), batch_api=batch, core_api=core, kube_config=""  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------


def test_logs_selects_latest_active_pod_and_passes_options():
    core = FakeCoreV1Api()
    core.pod_list_results = {
        "items": [
            _pod("old-running", "Running", "2026-01-01T00:00:00Z"),
            _pod("new-succeeded", "Succeeded", "2026-01-03T00:00:00Z"),
            _pod("mid-failed", "Failed", "2026-01-02T00:00:00Z"),
        ]
    }
    core.log_results = "log line 1\nlog line 2\n"
    backend, _, _ = _make_backend(core=core)

    output = backend.logs(
        "train-1", container="trainer", tail_lines=25, timestamps=True
    )
    assert output == "log line 1\nlog line 2\n"
    assert core.calls == [
        (
            "list_namespaced_pod",
            {"namespace": "ml", "label_selector": "job-name=train-1"},
        ),
        (
            "read_namespaced_pod_log",
            {
                "name": "old-running",
                "namespace": "ml",
                "container": "trainer",
                "tail_lines": 25,
                "timestamps": True,
            },
        ),
    ]

    core2 = FakeCoreV1Api()
    core2.pod_list_results = {"items": [_pod("only-pod")]}
    core2.log_results = "plain"
    backend2, _, _ = _make_backend(core=core2)
    assert backend2.logs("train-1") == "plain"
    assert core2.calls[-1] == (
        "read_namespaced_pod_log",
        {
            "name": "only-pod",
            "namespace": "ml",
            "container": None,
            "tail_lines": None,
            "timestamps": False,
        },
    )


def test_logs_falls_back_to_latest_pod_deterministically():
    core = FakeCoreV1Api()
    core.pod_list_results = {
        "items": [
            _pod("job-older", "Failed", "2026-01-02T00:00:00Z"),
            _pod("job-newer", "Failed", "2026-01-03T00:00:00Z"),
        ]
    }
    core.log_results = "latest"
    backend, _, _ = _make_backend(core=core)
    assert backend.logs("train-1") == "latest"
    assert core.calls[-1][1]["name"] == "job-newer"

    core2 = FakeCoreV1Api()
    core2.pod_list_results = {
        "items": [
            _pod("job-a", "Succeeded", "2026-01-03T00:00:00Z"),
            _pod("job-z", "Succeeded", "2026-01-03T00:00:00Z"),
        ]
    }
    backend2, _, _ = _make_backend(core=core2)
    backend2.logs("train-1")
    assert core2.calls[-1][1]["name"] == "job-z"

    attr_pod = SimpleNamespace(
        metadata=SimpleNamespace(
            name="attr-running",
            creation_timestamp=datetime(2026, 5, 1, tzinfo=UTC),
        ),
        status=SimpleNamespace(phase="Running"),
    )
    core3 = FakeCoreV1Api()
    core3.pod_list_results = SimpleNamespace(
        items=[_pod("dict-pod", "Running", "2026-04-01T00:00:00Z"), attr_pod]
    )
    backend3, _, _ = _make_backend(core=core3)
    backend3.logs("train-1")
    assert core3.calls[-1][1]["name"] == "attr-running"


def test_logs_custom_job_label_attribute_pods_and_bytes():
    config = _config(job_label="batch.kubernetes.io/job-name")
    core = FakeCoreV1Api()
    core.pod_list_results = SimpleNamespace(
        items=[
            SimpleNamespace(
                metadata=SimpleNamespace(
                    name="attr-pod",
                    creation_timestamp=datetime(2026, 6, 1, tzinfo=UTC),
                ),
                status=SimpleNamespace(phase="Running"),
            )
        ]
    )
    core.log_results = b"hello\nworld\n"
    backend, _, _ = _make_backend(config=config, core=core)

    assert backend.logs("train-1") == "hello\nworld\n"
    assert core.calls[0] == (
        "list_namespaced_pod",
        {
            "namespace": "ml",
            "label_selector": "batch.kubernetes.io/job-name=train-1",
        },
    )

    core.log_results = None
    assert backend.logs("train-1") == ""


def test_logs_no_pods_errors_and_validation():
    batch = FakeBatchV1Api()
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend, _, core = _make_backend(config=config, batch=batch)

    with pytest.raises(KubernetesJobNotFoundError) as excinfo:
        backend.logs("train-1")
    assert excinfo.value.status_code == 404
    assert "train-1" in str(excinfo.value)
    assert "ml" in str(excinfo.value)
    assert [call[0] for call in core.calls] == ["list_namespaced_pod"]

    core.pod_list_results = FakeApiException(
        500,
        "InternalError",
        body=json.dumps({"message": f"boom {ENV_SECRET}", "token": "tok-secret"}),
    )
    with pytest.raises(KubernetesJobError) as excinfo2:
        backend.logs("train-1")
    err = excinfo2.value
    assert err.status_code == 500
    assert ENV_SECRET not in str(err)
    assert "tok-secret" not in str(err)

    core.pod_list_results = {"items": [_pod("pod-1")]}
    core.log_results = FakeApiException(404, "Not Found")
    with pytest.raises(KubernetesJobNotFoundError) as excinfo3:
        backend.logs("train-1")
    assert excinfo3.value.status_code == 404
    assert "train-1" in str(excinfo3.value)

    calls_before = len(core.calls)
    for kwargs in (
        {"tail_lines": 0},
        {"tail_lines": -5},
        {"tail_lines": True},
        {"tail_lines": "10"},
        {"container": ""},
        {"container": 5},
    ):
        with pytest.raises(KubernetesJobConfigError):
            backend.logs("train-1", **kwargs)
    with pytest.raises(KubernetesJobConfigError):
        backend.logs("Bad_Name")
    assert len(core.calls) == calls_before


# ---------------------------------------------------------------------------
# cancel_job / delete_job
# ---------------------------------------------------------------------------


def test_cancel_and_delete_job_propagation_policies():
    backend, batch, _ = _make_backend()

    assert backend.cancel_job("train-1") is None
    assert backend.cancel_job("train-1", propagation_policy="Foreground") is None
    assert backend.delete_job("train-1", propagation_policy="Orphan") is None

    assert set(ALLOWED_PROPAGATION_POLICIES) == {
        "Background",
        "Foreground",
        "Orphan",
    }
    assert batch.calls == [
        (
            "delete_namespaced_job",
            {
                "name": "train-1",
                "namespace": "ml",
                "propagation_policy": "Background",
            },
        ),
        (
            "delete_namespaced_job",
            {
                "name": "train-1",
                "namespace": "ml",
                "propagation_policy": "Foreground",
            },
        ),
        (
            "delete_namespaced_job",
            {
                "name": "train-1",
                "namespace": "ml",
                "propagation_policy": "Orphan",
            },
        ),
    ]


@pytest.mark.parametrize("policy", ["Now", "", "background", None, 5])
def test_cancel_job_rejects_invalid_policy_and_name(policy):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.cancel_job("train-1", propagation_policy=policy)
    with pytest.raises(KubernetesJobConfigError):
        backend.cancel_job("Bad_Name")
    with pytest.raises(KubernetesJobConfigError):
        backend.delete_job("train-1", propagation_policy=policy)
    assert batch.calls == []


def test_cancel_job_not_found_and_api_error_redaction():
    batch = FakeBatchV1Api()
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend, _, _ = _make_backend(config=config, batch=batch)

    batch.delete_results = FakeApiException(404, "Not Found")
    with pytest.raises(KubernetesJobNotFoundError) as excinfo:
        backend.cancel_job("missing-job")
    assert excinfo.value.status_code == 404
    assert "missing-job" in str(excinfo.value)
    assert "not found" in str(excinfo.value).lower()

    batch.delete_results = FakeApiException(
        500,
        "InternalError",
        body=json.dumps({"message": f"boom {ENV_SECRET}", "token": "tok-secret"}),
    )
    with pytest.raises(KubernetesJobError) as excinfo2:
        backend.cancel_job("train-1")
    err = excinfo2.value
    assert not isinstance(err, KubernetesJobNotFoundError)
    assert err.status_code == 500
    assert ENV_SECRET not in str(err)
    assert "tok-secret" not in str(err)
    assert "[REDACTED]" in str(err)


# ---------------------------------------------------------------------------
# Optional dependency and lazy client ownership
# ---------------------------------------------------------------------------


def test_missing_kubernetes_dependency_is_reported_lazily(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kubernetes" or name.startswith("kubernetes."):
            raise ImportError("kubernetes is unavailable in this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    backend = KubernetesJobBackend(config=_config(env={"SECRET_TOKEN": ENV_SECRET}))
    assert ENV_SECRET not in repr(backend)
    assert "ml" in repr(backend)

    calls = [
        lambda: backend.submit_job("train-1", ["true"]),
        lambda: backend.get_job("train-1"),
        lambda: backend.list_jobs(),
        lambda: backend.wait_for_job("train-1", timeout=1.0, sleep=lambda _: None),
        lambda: backend.logs("train-1"),
        lambda: backend.cancel_job("train-1"),
    ]
    for call in calls:
        with pytest.raises(AdapterUnavailableError) as excinfo:
            call()
        message = str(excinfo.value)
        assert "kubernetes" in message
        assert "struaxis[k8s]" in message
        assert "pip install" in message
        assert ENV_SECRET not in message

    backend.close()
    backend.close()


def test_adapter_import_does_not_import_kubernetes_eagerly():
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    code = (
        "import sys; import struaxis.adapters.k8s; "
        "import struaxis.adapters.k8s.jobs; "
        "assert not any(n == 'kubernetes' or n.startswith('kubernetes.') "
        "for n in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_lazy_client_creation_loads_kube_config_and_closes_owned_resources(monkeypatch):
    created: list[tuple[str, Any]] = []
    loader = FakeKubeConfigModule()
    monkeypatch.setattr(
        k8s_jobs_module, "_load_kubernetes", lambda: _fake_k8s_modules(loader, created)
    )
    cfg_obj = SimpleNamespace(name="custom-config")
    backend = KubernetesJobBackend(
        _config(),
        kube_config="C:/fake/kubeconfig",
        context="dev",
        client_configuration=cfg_obj,
    )

    assert created == []
    assert loader.calls == []

    assert backend.list_jobs() == []
    assert loader.calls == [
        (
            "load_kube_config",
            {
                "config_file": "C:/fake/kubeconfig",
                "context": "dev",
                "client_configuration": cfg_obj,
            },
        )
    ]
    assert [name for name, _ in created] == ["ApiClient", "BatchV1Api", "CoreV1Api"]
    api_client = created[0][1]
    assert api_client.configuration is cfg_obj
    assert created[1][1].api_client is api_client
    assert created[2][1].api_client is api_client

    assert backend.list_jobs() == []
    assert len(loader.calls) == 1
    assert len(created) == 3

    backend.close()
    assert api_client.closed == 1
    backend.close()
    assert api_client.closed == 1

    assert backend.list_jobs() == []
    assert len(created) == 6
    assert loader.calls[-1] == loader.calls[0]
    second_api_client = created[3][1]

    with backend:
        assert backend.list_jobs() == []
    assert second_api_client.closed == 1


def test_lazy_in_cluster_client_configuration_and_config_failure(monkeypatch):
    created: list[tuple[str, Any]] = []
    loader = FakeKubeConfigModule()
    monkeypatch.setattr(
        k8s_jobs_module, "_load_kubernetes", lambda: _fake_k8s_modules(loader, created)
    )
    backend = KubernetesJobBackend(_config(), in_cluster=True)
    assert backend.list_jobs() == []
    assert loader.calls == [("load_incluster_config", {})]
    assert [name for name, _ in created] == ["BatchV1Api", "CoreV1Api"]
    assert all(api.api_client is None for _, api in created)

    created2: list[tuple[str, Any]] = []
    loader2 = FakeKubeConfigModule()
    monkeypatch.setattr(
        k8s_jobs_module, "_load_kubernetes", lambda: _fake_k8s_modules(loader2, created2)
    )
    cfg_obj = SimpleNamespace(name="cfg")
    backend2 = KubernetesJobBackend(_config(), client_configuration=cfg_obj)
    assert backend2.list_jobs() == []
    assert loader2.calls == []
    assert [name for name, _ in created2] == ["ApiClient", "BatchV1Api", "CoreV1Api"]
    assert created2[0][1].configuration is cfg_obj

    created3: list[tuple[str, Any]] = []
    loader3 = FakeKubeConfigModule(
        error=RuntimeError("cannot load kubeconfig; token=config-secret-value")
    )
    monkeypatch.setattr(
        k8s_jobs_module, "_load_kubernetes", lambda: _fake_k8s_modules(loader3, created3)
    )
    config = _config(env={"SECRET_TOKEN": ENV_SECRET})
    backend3 = KubernetesJobBackend(config, kube_config="C:/missing/kubeconfig")
    with pytest.raises(KubernetesJobConfigError) as excinfo:
        backend3.get_job("train-1")
    message = str(excinfo.value)
    assert "Kubernetes configuration" in message
    assert "config-secret-value" not in message
    assert ENV_SECRET not in message
    assert "[REDACTED]" in message
    assert created3 == []
    assert loader3.calls == [
        ("load_kube_config", {"config_file": "C:/missing/kubeconfig"})
    ]


def test_injected_apis_are_not_closed_by_backend():
    batch = FakeBatchV1Api()
    core = FakeCoreV1Api()
    backend = KubernetesJobBackend(_config(), batch_api=batch, core_api=core)

    with backend:
        assert backend.list_jobs() == []
    assert batch.closed == 0
    assert core.closed == 0

    backend.close()
    assert batch.closed == 0
    assert core.closed == 0

    assert backend.list_jobs() == []
    assert len(batch.calls) == 2


# ---------------------------------------------------------------------------
# Extended pod configuration: envFrom, volumes, scheduling
# ---------------------------------------------------------------------------


def _full_extended_config() -> KubernetesJobConfig:
    return _config(
        env={"MODE": "train"},
        env_from_secrets=["db-secret"],
        env_from_config_maps=["app-config"],
        volumes=[
            {"name": "data", "persistentVolumeClaim": {"claimName": "train-data"}},
            {
                "name": "config",
                "configMap": {
                    "name": "trainer-config",
                    "items": [{"key": "train.yaml", "path": "train.yaml"}],
                    "optional": True,
                },
            },
            {
                "name": "creds",
                "secret": {
                    "secretName": "trainer-secret",
                    "defaultMode": 256,
                },
            },
            {"name": "scratch", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}},
        ],
        volume_mounts=[
            {"name": "data", "mountPath": "/data"},
            {"name": "config", "mountPath": "/config", "readOnly": True},
            {"name": "creds", "mountPath": "/creds", "readOnly": True},
            {"name": "scratch", "mountPath": "/scratch"},
        ],
        node_selector={"pool": "gpu", "arch": "amd64"},
        tolerations=[
            {
                "key": "dedicated",
                "operator": "Equal",
                "value": "gpu",
                "effect": "NoSchedule",
                "tolerationSeconds": 30,
            },
            {"operator": "Exists", "effect": "NoExecute"},
        ],
        affinity={
            "nodeAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [
                        {"matchExpressions": [{"key": "gpu", "operator": "Exists"}]}
                    ]
                }
            }
        },
        priority_class_name="high-priority",
    )


def test_extended_pod_config_defaults_and_defensive_copy():
    default = KubernetesJobConfig()
    assert default.env_from_secrets is None
    assert default.env_from_config_maps is None
    assert default.volumes is None
    assert default.volume_mounts is None
    assert default.node_selector is None
    assert default.tolerations is None
    assert default.affinity is None
    assert default.priority_class_name is None

    volumes = [{"name": "data", "persistentVolumeClaim": {"claimName": "pvc-1"}}]
    mounts = [{"name": "data", "mountPath": "/data"}]
    selector = {"pool": "cpu"}
    tolerations = [{"key": "gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"}]
    affinity = {"nodeAffinity": {"preferredDuringSchedulingIgnoredDuringExecution": []}}
    secrets = ["db-secret"]
    config_maps = ["app-config"]
    config = _config(
        env_from_secrets=secrets,
        env_from_config_maps=config_maps,
        volumes=volumes,
        volume_mounts=mounts,
        node_selector=selector,
        tolerations=tolerations,
        affinity=affinity,
    )
    volumes[0]["persistentVolumeClaim"]["claimName"] = "mutated"
    volumes.append({"name": "extra", "emptyDir": {}})
    mounts[0]["mountPath"] = "/mutated"
    selector["pool"] = "mutated"
    tolerations[0]["value"] = "mutated"
    affinity["nodeAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"].append(1)
    secrets.append("mutated-secret")
    config_maps.append("mutated-config")

    assert config.env_from_secrets == ["db-secret"]
    assert config.env_from_config_maps == ["app-config"]
    assert config.volumes == [
        {"name": "data", "persistentVolumeClaim": {"claimName": "pvc-1"}}
    ]
    assert config.volume_mounts == [{"name": "data", "mountPath": "/data"}]
    assert config.node_selector == {"pool": "cpu"}
    assert config.tolerations == [
        {"key": "gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"}
    ]
    assert config.affinity == {
        "nodeAffinity": {"preferredDuringSchedulingIgnoredDuringExecution": []}
    }


def test_submit_job_includes_env_from_volumes_mounts_and_scheduling_manifest():
    config = _full_extended_config()
    backend, batch, _ = _make_backend(config=config)
    batch.create_result = None

    backend.submit_job("train-extended", ["python", "train.py"])

    body = batch.calls[0][1]["body"]
    pod_spec = body["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]
    assert container["envFrom"] == [
        {"secretRef": {"name": "db-secret"}},
        {"configMapRef": {"name": "app-config"}},
    ]
    assert container["volumeMounts"] == config.volume_mounts
    assert pod_spec["volumes"] == config.volumes
    assert pod_spec["nodeSelector"] == {"pool": "gpu", "arch": "amd64"}
    assert pod_spec["tolerations"] == config.tolerations
    assert pod_spec["affinity"] == config.affinity
    assert pod_spec["priorityClassName"] == "high-priority"
    assert container["env"] == [{"name": "MODE", "value": "train"}]
    assert body["metadata"]["name"] == "train-extended"
    assert body["spec"]["backoffLimit"] == 0


def test_submit_job_accepts_per_call_overrides_for_extended_fields():
    config = _full_extended_config()
    backend, batch, _ = _make_backend(config=config)
    batch.create_result = None

    call_tolerations = [
        {"key": "spot", "operator": "Equal", "value": "true", "effect": "PreferNoSchedule"}
    ]
    call_volumes = [{"name": "work", "emptyDir": {}}]
    call_mounts = [{"name": "work", "mountPath": "/work"}]
    call_affinity = {"podAntiAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": []}}
    backend.submit_job(
        "train-override",
        ["python", "train.py"],
        env_from_secrets=["call-secret"],
        env_from_config_maps=[],
        volumes=call_volumes,
        volume_mounts=call_mounts,
        node_selector={"pool": "override"},
        tolerations=call_tolerations,
        affinity=call_affinity,
        priority_class_name="override-priority",
    )

    pod_spec = batch.calls[0][1]["body"]["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]
    assert container["envFrom"] == [{"secretRef": {"name": "call-secret"}}]
    assert container["volumeMounts"] == call_mounts
    assert pod_spec["volumes"] == call_volumes
    # nodeSelector merges over config values; other fields replace config values.
    assert pod_spec["nodeSelector"] == {"pool": "override", "arch": "amd64"}
    assert pod_spec["tolerations"] == call_tolerations
    assert pod_spec["affinity"] == call_affinity
    assert pod_spec["priorityClassName"] == "override-priority"
    # Manifest carries copies, not the caller's mutable objects.
    assert pod_spec["volumes"][0] is not call_volumes[0]
    assert container["volumeMounts"][0] is not call_mounts[0]


def test_submit_job_allows_call_mounts_referencing_config_volumes():
    config = _config(
        volumes=[{"name": "shared", "persistentVolumeClaim": {"claimName": "shared-pvc"}}]
    )
    backend, batch, _ = _make_backend(config=config)
    batch.create_result = None

    backend.submit_job(
        "train-mount",
        ["echo", "hi"],
        volume_mounts=[{"name": "shared", "mountPath": "/shared", "readOnly": False}],
    )

    body = batch.calls[0][1]["body"]
    pod_spec = body["spec"]["template"]["spec"]
    assert pod_spec["volumes"] == [
        {"name": "shared", "persistentVolumeClaim": {"claimName": "shared-pvc"}}
    ]
    assert pod_spec["containers"][0]["volumeMounts"] == [
        {"name": "shared", "mountPath": "/shared", "readOnly": False}
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"env_from_secrets": "db-secret"},
        {"env_from_secrets": ["Bad_Name"]},
        {"env_from_secrets": [5]},
        {"env_from_config_maps": ["UPPER"]},
        {"env_from_config_maps": ["ok", "bad_name"]},
        {"volumes": "not-a-list"},
        {"volumes": [{"name": "data"}]},
        {"volumes": [{"name": "Bad", "emptyDir": {}}]},
        {"volumes": [{"name": "data", "unknownSource": {}}]},
        {"volumes": [{"name": "data", "emptyDir": {}, "secret": {"secretName": "ok"}}]},
        {"volumes": [{"name": "data", "persistentVolumeClaim": {}}]},
        {"volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": "Bad_Name"}}]},
        {"volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": "ok", "readOnly": "yes"}}]},
        {"volumes": [{"name": "data", "configMap": {"name": "Bad_Name"}}]},
        {"volumes": [{"name": "data", "configMap": {"name": "ok", "items": [{"key": "k"}]}}]},
        {"volumes": [{"name": "data", "secret": {"secretName": "Bad_Name"}}]},
        {"volumes": [{"name": "data", "secret": {"secretName": "ok", "optional": "yes"}}]},
        {"volumes": [{"name": "data", "emptyDir": {"sizeLimit": 5}}]},
        {"volumes": [{"name": "data", "emptyDir": {}}, {"name": "data", "emptyDir": {}}]},
        {"volumes": [{5: "x", "name": "data", "emptyDir": {}}]},
        {"volume_mounts": [{"name": "missing", "mountPath": "/x"}]},
        {
            "volumes": [{"name": "data", "emptyDir": {}}],
            "volume_mounts": [{"name": "data"}],
        },
        {
            "volumes": [{"name": "data", "emptyDir": {}}],
            "volume_mounts": [{"name": "data", "mountPath": ""}],
        },
        {
            "volumes": [{"name": "data", "emptyDir": {}}],
            "volume_mounts": [{"name": "data", "mountPath": "/a:b"}],
        },
        {
            "volumes": [{"name": "data", "emptyDir": {}}],
            "volume_mounts": [{"name": "data", "mountPath": "/a", "readOnly": "yes"}],
        },
        {"node_selector": "pool=gpu"},
        {"node_selector": {"pool": 1}},
        {"node_selector": {"": "gpu"}},
        {"tolerations": "not-a-list"},
        {"tolerations": ["not-a-mapping"]},
        {"tolerations": [{"operator": "Nope"}]},
        {"tolerations": [{"effect": "Sometimes"}]},
        {"tolerations": [{"tolerationSeconds": -1}]},
        {"tolerations": [{"tolerationSeconds": True}]},
        {"affinity": ["not", "a", "mapping"]},
        {"affinity": {5: "x"}},
        {"priority_class_name": "   "},
    ],
)
def test_extended_config_rejects_invalid_values(kwargs):
    with pytest.raises(KubernetesJobConfigError):
        _config(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"env_from_secrets": ["Bad_Name"]},
        {"env_from_config_maps": "not-a-list"},
        {"volumes": [{"name": "data", "persistentVolumeClaim": {}}]},
        {"volumes": [{"name": "data", "emptyDir": {"sizeLimit": 1}}]},
        {"volumes": [{"name": "data", "emptyDir": {}}], "volume_mounts": [{"name": "other", "mountPath": "/x"}]},
        {"volume_mounts": [{"name": "missing", "mountPath": "/x"}]},
        {"node_selector": {"pool": 1}},
        {"tolerations": [{"effect": "Bad"}]},
        {"affinity": "not-a-mapping"},
        {"priority_class_name": ""},
    ],
)
def test_submit_job_rejects_invalid_extended_overrides_without_api_call(kwargs):
    backend, batch, _ = _make_backend()
    with pytest.raises(KubernetesJobConfigError):
        backend.submit_job("train-1", ["echo", "hi"], **kwargs)
    assert batch.calls == []


def test_extended_config_repr_and_errors_do_not_leak_secret_values():
    config = _config(
        env={"SECRET_TOKEN": ENV_SECRET},
        env_from_secrets=["db-secret"],
        volumes=[
            {"name": "data", "persistentVolumeClaim": {"claimName": "data-pvc"}},
            {"name": "creds", "secret": {"secretName": "trainer-secret"}},
        ],
        volume_mounts=[{"name": "data", "mountPath": "/data"}],
        node_selector={"pool": "gpu"},
        tolerations=[{"key": "dedicated", "value": CALL_SECRET, "effect": "NoSchedule"}],
        affinity={"nodeAffinity": {"secretValue": API_SECRET}},
    )
    text = repr(config)
    assert ENV_SECRET not in text
    assert CALL_SECRET not in text
    assert API_SECRET not in text
    assert "data" in text
    assert "env_from_secret_count=1" in text
    assert "has_affinity=True" in text

    backend, _, _ = _make_backend(config=config)
    assert API_SECRET not in repr(backend)

    with pytest.raises(KubernetesJobConfigError) as excinfo:
        _config(
            volumes=[
                {
                    "name": "creds",
                    "secret": {
                        "secretName": "ok",
                        "data": CALL_SECRET,
                    },
                }
            ]
        )
    assert CALL_SECRET not in str(excinfo.value)
    with pytest.raises(KubernetesJobConfigError) as excinfo2:
        _config(affinity={"nodeAffinity": {"   ": CALL_SECRET}})
    assert CALL_SECRET not in str(excinfo2.value)
    with pytest.raises(KubernetesJobConfigError) as excinfo3:
        _config(tolerations=[{"effect": f"Bad-{CALL_SECRET}"}])
    assert CALL_SECRET not in str(excinfo3.value)
