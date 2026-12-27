"""Kubernetes Batch v1 Job backend with an optional, lazily imported client."""

from __future__ import annotations

from struaxis.adapters.k8s.jobs import (
    ALLOWED_IMAGE_PULL_POLICIES,
    ALLOWED_PROPAGATION_POLICIES,
    ALLOWED_RESTART_POLICIES,
    CONTAINER_NAME,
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

__all__ = [
    "ALLOWED_IMAGE_PULL_POLICIES",
    "ALLOWED_PROPAGATION_POLICIES",
    "ALLOWED_RESTART_POLICIES",
    "CONTAINER_NAME",
    "KubernetesError",
    "KubernetesJob",
    "KubernetesJobBackend",
    "KubernetesJobConfig",
    "KubernetesJobConfigError",
    "KubernetesJobError",
    "KubernetesJobFailedError",
    "KubernetesJobNotFoundError",
    "KubernetesJobTimeoutError",
    "build_label_selector",
]
