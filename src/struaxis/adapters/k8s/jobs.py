"""Kubernetes Batch v1 Job backend with an optional, lazily imported client.

The ``kubernetes`` Python package is an optional dependency (extra ``k8s``).
Importing this module never imports ``kubernetes``: the package is loaded only
when the backend has to create API clients itself. Tests and callers can inject
``batch_api``/``core_api`` objects to avoid the dependency entirely.

Job manifests are built as plain dictionaries matching the ``batch/v1`` Job
schema and passed to ``BatchV1Api.create_namespaced_job``. The official
Kubernetes Python client serializes dictionary bodies for generated API
methods. Credentials are never stored or printed; kubeconfig loading errors are
redacted before being surfaced.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import redact_text, redact_value

CONTAINER_NAME = "job"
ALLOWED_PROPAGATION_POLICIES = frozenset({"Background", "Foreground", "Orphan"})
ALLOWED_IMAGE_PULL_POLICIES = frozenset({"Always", "IfNotPresent", "Never"})
ALLOWED_RESTART_POLICIES = frozenset({"Never", "OnFailure"})
ACTIVE_POD_PHASES_EXCLUDED = frozenset({"succeeded", "failed"})
_MAX_ERROR_DETAIL_CHARS = 500
_DNS1123_LABEL_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")


class KubernetesError(StruaxisError):
    """Base class for Kubernetes adapter failures."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        reason: str | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        self.status_code = status_code
        self.message = redact_text(str(message), secrets)
        self.reason = None if reason is None else redact_text(str(reason), secrets)
        super().__init__(self.message)


class KubernetesJobError(KubernetesError):
    """A Kubernetes Job API request failed or returned an unexpected payload."""


class KubernetesJobNotFoundError(KubernetesJobError):
    """A Kubernetes Job, or a pod belonging to it, was not found."""

    def __init__(
        self,
        message: str,
        status_code: int | None = 404,
        *,
        reason: str | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(message, status_code, reason=reason, secrets=secrets)


class KubernetesJobTimeoutError(KubernetesJobError):
    """Waiting for a Kubernetes Job exceeded its timeout."""


class KubernetesJobFailedError(KubernetesJobError):
    """A Kubernetes Job reported a terminal failure."""


class KubernetesJobConfigError(KubernetesError, ValueError):
    """Invalid Kubernetes backend configuration, arguments or kubeconfig."""


def _load_kubernetes() -> Any:
    """Import the optional ``kubernetes`` package lazily.

    Returns a module-like object exposing the generated ``client`` and
    ``config`` modules. Tests may monkeypatch this loader.
    """

    try:
        import kubernetes
        from kubernetes import client as k8s_client
        from kubernetes import config as k8s_config
    except ImportError as exc:
        raise AdapterUnavailableError(
            "The Kubernetes job backend requires the optional 'kubernetes' package. "
            "Install it with: pip install 'struaxis[k8s]'"
        ) from exc
    return SimpleNamespace(
        client=k8s_client,
        config=k8s_config,
        __name__=getattr(kubernetes, "__name__", "kubernetes"),
    )


def _shorten(text: str, limit: int = _MAX_ERROR_DETAIL_CHARS) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit] + "..."


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_dns1123_label(value: Any, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 63
        or _DNS1123_LABEL_RE.fullmatch(value) is None
    ):
        raise KubernetesJobConfigError(
            f"{field_name} must be a valid DNS-1123 label "
            "(1-63 lowercase alphanumeric characters or '-', starting and ending alphanumeric)"
        )
    return value


def _validate_non_empty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KubernetesJobConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_positive_int(value: Any, field_name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise KubernetesJobConfigError(f"{field_name} must be a positive integer")
    return value


def _validate_non_negative_int(value: Any, field_name: str) -> int:
    if not _is_int(value) or value < 0:
        raise KubernetesJobConfigError(f"{field_name} must be an integer >= 0")
    return value


def _validate_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KubernetesJobConfigError(f"{field_name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise KubernetesJobConfigError(f"{field_name} must be a positive finite number")
    return result


def _validate_str_mapping(value: Any, field_name: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping of strings")
    result: dict[str, str] = {}
    for key, child in value.items():
        if not isinstance(key, str) or not key.strip():
            raise KubernetesJobConfigError(f"{field_name} keys must be non-empty strings")
        if not isinstance(child, str):
            raise KubernetesJobConfigError(f"{field_name} values must be strings")
        result[key] = child
    return result


def _validate_label_key(value: Any, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or "=" in value
        or "," in value
        or any(ch.isspace() for ch in value)
    ):
        raise KubernetesJobConfigError(
            f"{field_name} keys must be non-empty strings without spaces, '=' or ','"
        )
    return value


def _validate_label_value(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or "=" in value or "," in value:
        raise KubernetesJobConfigError(
            f"{field_name} values must be strings without '=' or ','"
        )
    return value


def _validate_labels(value: Any, field_name: str = "labels") -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping of strings")
    result: dict[str, str] = {}
    for key, child in value.items():
        normalized_key = _validate_label_key(key, field_name)
        result[normalized_key] = _validate_label_value(child, field_name)
    return result


def _validate_resources(value: Any, field_name: str = "resources") -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping")
    for key, child in value.items():
        if not isinstance(key, str) or not key.strip():
            raise KubernetesJobConfigError(f"{field_name} keys must be non-empty strings")
        if key in ("requests", "limits") and child is not None and not isinstance(child, Mapping):
            raise KubernetesJobConfigError(f"{field_name}.{key} must be a mapping")
    try:
        copied = copy.deepcopy(dict(value))
    except Exception as exc:
        raise KubernetesJobConfigError(f"{field_name} must be copyable") from exc
    if not isinstance(copied, dict):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping")
    return copied


_TOLERATION_OPERATORS = frozenset({"Equal", "Exists"})
_TOLERATION_EFFECTS = frozenset({"NoSchedule", "PreferNoSchedule", "NoExecute"})
_VOLUME_SOURCE_KEYS = ("persistentVolumeClaim", "configMap", "secret", "emptyDir")
_MOUNT_PROPAGATIONS = frozenset({"None", "HostToContainer", "Bidirectional"})


def _validate_sequence(value: Any, field_name: str) -> Sequence[Any]:
    if (
        isinstance(value, (str, bytes, bytearray, Mapping))
        or not isinstance(value, Sequence)
    ):
        raise KubernetesJobConfigError(f"{field_name} must be a sequence")
    return value


def _deep_copy_mapping_tree(value: Any, field_name: str) -> Any:
    """Deep-copy a JSON-like value while validating mapping keys are strings."""

    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str) or not key.strip():
                raise KubernetesJobConfigError(
                    f"{field_name} keys must be non-empty strings"
                )
            result[key] = _deep_copy_mapping_tree(child, field_name)
        return result
    if isinstance(value, (list, tuple)):
        return [_deep_copy_mapping_tree(child, field_name) for child in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise KubernetesJobConfigError(f"{field_name} numbers must be finite")
        return value
    raise KubernetesJobConfigError(f"{field_name} must contain only JSON-like values")


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: set[str], field_name: str
) -> None:
    if any(key not in allowed for key in mapping):
        allowed_text = ", ".join(sorted(allowed))
        raise KubernetesJobConfigError(
            f"{field_name} has unsupported keys; allowed: {allowed_text}"
        )


def _validate_env_from_names(value: Any, field_name: str) -> list[str]:
    if (
        isinstance(value, (str, bytes, bytearray, Mapping))
        or not isinstance(value, Sequence)
    ):
        raise KubernetesJobConfigError(
            f"{field_name} must be a sequence of DNS-1123 names"
        )
    names: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise KubernetesJobConfigError(f"{field_name}[{index}] must be a string")
        names.append(_validate_dns1123_label(item, f"{field_name}[{index}]"))
    return names


def _validate_key_to_path_items(value: Any, field_name: str) -> list[dict[str, Any]]:
    items_raw = _validate_sequence(value, field_name)
    items: list[dict[str, Any]] = []
    for index, item in enumerate(items_raw):
        item_field = f"{field_name}[{index}]"
        if not isinstance(item, Mapping):
            raise KubernetesJobConfigError(f"{item_field} must be a mapping")
        copied = _deep_copy_mapping_tree(item, item_field)
        if not isinstance(copied, dict):
            raise KubernetesJobConfigError(f"{item_field} must be a mapping")
        _reject_unknown_keys(copied, {"key", "path", "mode"}, item_field)
        for required in ("key", "path"):
            if not isinstance(copied.get(required), str) or not copied[required].strip():
                raise KubernetesJobConfigError(
                    f"{item_field}.{required} must be a non-empty string"
                )
        if "mode" in copied:
            copied["mode"] = _validate_non_negative_int(
                copied["mode"], f"{item_field}.mode"
            )
        items.append(copied)
    return items


def _validate_volumes(value: Any, field_name: str = "volumes") -> list[dict[str, Any]]:
    volumes_raw = _validate_sequence(value, field_name)
    volumes: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, item in enumerate(volumes_raw):
        entry_field = f"{field_name}[{index}]"
        if not isinstance(item, Mapping):
            raise KubernetesJobConfigError(f"{entry_field} must be a mapping")
        copied = _deep_copy_mapping_tree(item, entry_field)
        if not isinstance(copied, dict):
            raise KubernetesJobConfigError(f"{entry_field} must be a mapping")
        allowed_top = {"name", *_VOLUME_SOURCE_KEYS}
        if any(key not in allowed_top for key in copied):
            raise KubernetesJobConfigError(
                f"{entry_field} has unsupported keys; allowed: name, "
                "persistentVolumeClaim, configMap, secret, emptyDir"
            )
        raw_name = copied.get("name")
        if not isinstance(raw_name, str):
            raise KubernetesJobConfigError(
                f"{entry_field}.name must be a non-empty string"
            )
        name = _validate_dns1123_label(raw_name, f"{entry_field}.name")
        if name in seen_names:
            raise KubernetesJobConfigError(f"{entry_field}.name duplicates another volume")
        seen_names.add(name)
        sources = [key for key in _VOLUME_SOURCE_KEYS if key in copied]
        if len(sources) != 1:
            raise KubernetesJobConfigError(
                f"{entry_field} must define exactly one volume source: "
                "persistentVolumeClaim, configMap, secret or emptyDir"
            )
        source = sources[0]
        source_field = f"{entry_field}.{source}"
        raw_source = copied[source]
        if not isinstance(raw_source, Mapping):
            raise KubernetesJobConfigError(f"{source_field} must be a mapping")
        source_spec = dict(raw_source)
        if source == "persistentVolumeClaim":
            _reject_unknown_keys(source_spec, {"claimName", "readOnly"}, source_field)
            if not isinstance(source_spec.get("claimName"), str):
                raise KubernetesJobConfigError(
                    f"{source_field}.claimName must be a non-empty string"
                )
            source_spec["claimName"] = _validate_dns1123_label(
                source_spec["claimName"], f"{source_field}.claimName"
            )
            if "readOnly" in source_spec and not isinstance(
                source_spec["readOnly"], bool
            ):
                raise KubernetesJobConfigError(f"{source_field}.readOnly must be a boolean")
        elif source == "configMap":
            _reject_unknown_keys(
                source_spec, {"name", "items", "defaultMode", "optional"}, source_field
            )
            if not isinstance(source_spec.get("name"), str):
                raise KubernetesJobConfigError(
                    f"{source_field}.name must be a non-empty string"
                )
            source_spec["name"] = _validate_dns1123_label(
                source_spec["name"], f"{source_field}.name"
            )
            if "items" in source_spec:
                source_spec["items"] = _validate_key_to_path_items(
                    source_spec["items"], f"{source_field}.items"
                )
            if "defaultMode" in source_spec:
                source_spec["defaultMode"] = _validate_non_negative_int(
                    source_spec["defaultMode"], f"{source_field}.defaultMode"
                )
            if "optional" in source_spec and not isinstance(
                source_spec["optional"], bool
            ):
                raise KubernetesJobConfigError(f"{source_field}.optional must be a boolean")
        elif source == "secret":
            _reject_unknown_keys(
                source_spec,
                {"secretName", "items", "defaultMode", "optional"},
                source_field,
            )
            if not isinstance(source_spec.get("secretName"), str):
                raise KubernetesJobConfigError(
                    f"{source_field}.secretName must be a non-empty string"
                )
            source_spec["secretName"] = _validate_dns1123_label(
                source_spec["secretName"], f"{source_field}.secretName"
            )
            if "items" in source_spec:
                source_spec["items"] = _validate_key_to_path_items(
                    source_spec["items"], f"{source_field}.items"
                )
            if "defaultMode" in source_spec:
                source_spec["defaultMode"] = _validate_non_negative_int(
                    source_spec["defaultMode"], f"{source_field}.defaultMode"
                )
            if "optional" in source_spec and not isinstance(
                source_spec["optional"], bool
            ):
                raise KubernetesJobConfigError(f"{source_field}.optional must be a boolean")
        else:  # emptyDir
            _reject_unknown_keys(source_spec, {"medium", "sizeLimit"}, source_field)
            if "medium" in source_spec and not isinstance(source_spec["medium"], str):
                raise KubernetesJobConfigError(f"{source_field}.medium must be a string")
            if "sizeLimit" in source_spec and (
                not isinstance(source_spec["sizeLimit"], str)
                or not source_spec["sizeLimit"].strip()
            ):
                raise KubernetesJobConfigError(
                    f"{source_field}.sizeLimit must be a non-empty string"
                )
        copied[source] = source_spec
        volumes.append(copied)
    return volumes


def _validate_volume_mounts(
    value: Any, field_name: str = "volume_mounts"
) -> list[dict[str, Any]]:
    mounts_raw = _validate_sequence(value, field_name)
    mounts: list[dict[str, Any]] = []
    allowed = {
        "name",
        "mountPath",
        "readOnly",
        "mountPropagation",
        "subPath",
        "subPathExpr",
    }
    for index, item in enumerate(mounts_raw):
        mount_field = f"{field_name}[{index}]"
        if not isinstance(item, Mapping):
            raise KubernetesJobConfigError(f"{mount_field} must be a mapping")
        copied = _deep_copy_mapping_tree(item, mount_field)
        if not isinstance(copied, dict):
            raise KubernetesJobConfigError(f"{mount_field} must be a mapping")
        _reject_unknown_keys(copied, allowed, mount_field)
        raw_name = copied.get("name")
        if not isinstance(raw_name, str):
            raise KubernetesJobConfigError(
                f"{mount_field}.name must be a non-empty string"
            )
        copied["name"] = _validate_dns1123_label(raw_name, f"{mount_field}.name")
        raw_path = copied.get("mountPath")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise KubernetesJobConfigError(
                f"{mount_field}.mountPath must be a non-empty string"
            )
        if ":" in raw_path:
            raise KubernetesJobConfigError(
                f"{mount_field}.mountPath must not contain ':'"
            )
        if "readOnly" in copied and not isinstance(copied["readOnly"], bool):
            raise KubernetesJobConfigError(f"{mount_field}.readOnly must be a boolean")
        if (
            "mountPropagation" in copied
            and copied["mountPropagation"] not in _MOUNT_PROPAGATIONS
        ):
            allowed_text = ", ".join(sorted(_MOUNT_PROPAGATIONS))
            raise KubernetesJobConfigError(
                f"{mount_field}.mountPropagation must be one of: {allowed_text}"
            )
        for key in ("subPath", "subPathExpr"):
            if key in copied and (
                not isinstance(copied[key], str) or not copied[key].strip()
            ):
                raise KubernetesJobConfigError(
                    f"{mount_field}.{key} must be a non-empty string"
                )
        mounts.append(copied)
    return mounts


def _validate_tolerations(
    value: Any, field_name: str = "tolerations"
) -> list[dict[str, Any]]:
    tolerations_raw = _validate_sequence(value, field_name)
    tolerations: list[dict[str, Any]] = []
    allowed = {"key", "operator", "value", "effect", "tolerationSeconds"}
    for index, item in enumerate(tolerations_raw):
        toleration_field = f"{field_name}[{index}]"
        if not isinstance(item, Mapping):
            raise KubernetesJobConfigError(f"{toleration_field} must be a mapping")
        copied = _deep_copy_mapping_tree(item, toleration_field)
        if not isinstance(copied, dict):
            raise KubernetesJobConfigError(f"{toleration_field} must be a mapping")
        _reject_unknown_keys(copied, allowed, toleration_field)
        if "key" in copied and (
            not isinstance(copied["key"], str) or not copied["key"].strip()
        ):
            raise KubernetesJobConfigError(
                f"{toleration_field}.key must be a non-empty string"
            )
        if "operator" in copied and (
            not isinstance(copied["operator"], str)
            or copied["operator"] not in _TOLERATION_OPERATORS
        ):
            allowed_text = ", ".join(sorted(_TOLERATION_OPERATORS))
            raise KubernetesJobConfigError(
                f"{toleration_field}.operator must be one of: {allowed_text}"
            )
        if "value" in copied and not isinstance(copied["value"], str):
            raise KubernetesJobConfigError(
                f"{toleration_field}.value must be a string"
            )
        if "effect" in copied and (
            not isinstance(copied["effect"], str)
            or copied["effect"] not in _TOLERATION_EFFECTS
        ):
            allowed_text = ", ".join(sorted(_TOLERATION_EFFECTS))
            raise KubernetesJobConfigError(
                f"{toleration_field}.effect must be one of: {allowed_text}"
            )
        if "tolerationSeconds" in copied:
            copied["tolerationSeconds"] = _validate_non_negative_int(
                copied["tolerationSeconds"], f"{toleration_field}.tolerationSeconds"
            )
        tolerations.append(copied)
    return tolerations


def _validate_affinity(value: Any, field_name: str = "affinity") -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping")
    copied = _deep_copy_mapping_tree(value, field_name)
    if not isinstance(copied, dict):
        raise KubernetesJobConfigError(f"{field_name} must be a mapping")
    return copied


def _validate_mount_references(
    volumes: Sequence[Mapping[str, Any]] | None,
    volume_mounts: Sequence[Mapping[str, Any]] | None,
) -> None:
    if volume_mounts is None:
        return
    volume_names = {
        str(volume.get("name")) for volume in (volumes or ()) if isinstance(volume, Mapping)
    }
    for index, mount in enumerate(volume_mounts):
        if mount.get("name") not in volume_names:
            raise KubernetesJobConfigError(
                f"volume_mounts[{index}].name must match a declared volume in volumes"
            )


def build_label_selector(labels: Mapping[str, str]) -> str:
    """Build a deterministic Kubernetes label selector from a mapping."""

    normalized = _validate_labels(labels, "labels")
    return ",".join(f"{key}={normalized[key]}" for key in sorted(normalized))


@dataclass(frozen=True)
class KubernetesJobConfig:
    """Configuration for :class:`KubernetesJobBackend`.

    ``env`` values may contain secrets; ``env`` and the pod/container content
    references (``env_from_secrets``, ``env_from_config_maps``, ``volumes``,
    ``volume_mounts``, ``tolerations`` and ``affinity``) are excluded from
    reprs and never echoed in validation error messages.
    """

    namespace: str = "default"
    name_prefix: str = "struaxis"
    image: str | None = None
    service_account: str | None = None
    env: Mapping[str, str] | None = field(default=None, repr=False)
    resources: Mapping[str, Any] | None = None
    labels: Mapping[str, str] | None = None
    backoff_limit: int = 0
    active_deadline_seconds: int | None = None
    ttl_seconds_after_finished: int | None = None
    image_pull_policy: str | None = None
    restart_policy: str = "Never"
    job_label: str = "job-name"
    env_from_secrets: Sequence[str] | None = field(default=None, repr=False)
    env_from_config_maps: Sequence[str] | None = field(default=None, repr=False)
    volumes: Sequence[Mapping[str, Any]] | None = field(default=None, repr=False)
    volume_mounts: Sequence[Mapping[str, Any]] | None = field(default=None, repr=False)
    node_selector: Mapping[str, str] | None = None
    tolerations: Sequence[Mapping[str, Any]] | None = field(default=None, repr=False)
    affinity: Mapping[str, Any] | None = field(default=None, repr=False)
    priority_class_name: str | None = None

    def __post_init__(self) -> None:
        namespace = _validate_dns1123_label(self.namespace, "namespace")
        name_prefix = _validate_dns1123_label(self.name_prefix, "name_prefix")
        image = None if self.image is None else _validate_non_empty_string(self.image, "image")
        service_account = (
            None
            if self.service_account is None
            else _validate_non_empty_string(self.service_account, "service_account")
        )
        env = None if self.env is None else _validate_str_mapping(self.env, "env")
        resources = None if self.resources is None else _validate_resources(self.resources)
        labels = None if self.labels is None else _validate_labels(self.labels)
        backoff_limit = _validate_non_negative_int(self.backoff_limit, "backoff_limit")
        active_deadline_seconds = (
            None
            if self.active_deadline_seconds is None
            else _validate_positive_int(self.active_deadline_seconds, "active_deadline_seconds")
        )
        ttl_seconds_after_finished = (
            None
            if self.ttl_seconds_after_finished is None
            else _validate_non_negative_int(
                self.ttl_seconds_after_finished, "ttl_seconds_after_finished"
            )
        )
        image_pull_policy = self.image_pull_policy
        if image_pull_policy is not None and image_pull_policy not in ALLOWED_IMAGE_PULL_POLICIES:
            allowed = ", ".join(sorted(ALLOWED_IMAGE_PULL_POLICIES))
            raise KubernetesJobConfigError(f"image_pull_policy must be one of: {allowed}")
        if self.restart_policy not in ALLOWED_RESTART_POLICIES:
            allowed = ", ".join(sorted(ALLOWED_RESTART_POLICIES))
            raise KubernetesJobConfigError(f"restart_policy must be one of: {allowed}")
        job_label = _validate_label_key(self.job_label, "job_label")
        env_from_secrets = (
            None
            if self.env_from_secrets is None
            else _validate_env_from_names(self.env_from_secrets, "env_from_secrets")
        )
        env_from_config_maps = (
            None
            if self.env_from_config_maps is None
            else _validate_env_from_names(self.env_from_config_maps, "env_from_config_maps")
        )
        volumes = None if self.volumes is None else _validate_volumes(self.volumes)
        volume_mounts = (
            None
            if self.volume_mounts is None
            else _validate_volume_mounts(self.volume_mounts)
        )
        _validate_mount_references(volumes, volume_mounts)
        node_selector = (
            None
            if self.node_selector is None
            else _validate_str_mapping(self.node_selector, "node_selector")
        )
        tolerations = (
            None
            if self.tolerations is None
            else _validate_tolerations(self.tolerations)
        )
        affinity = None if self.affinity is None else _validate_affinity(self.affinity)
        priority_class_name = (
            None
            if self.priority_class_name is None
            else _validate_non_empty_string(self.priority_class_name, "priority_class_name")
        )

        object.__setattr__(self, "namespace", namespace)
        object.__setattr__(self, "name_prefix", name_prefix)
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "service_account", service_account)
        object.__setattr__(self, "env", env)
        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "backoff_limit", backoff_limit)
        object.__setattr__(self, "active_deadline_seconds", active_deadline_seconds)
        object.__setattr__(
            self, "ttl_seconds_after_finished", ttl_seconds_after_finished
        )
        object.__setattr__(self, "job_label", job_label)
        object.__setattr__(self, "env_from_secrets", env_from_secrets)
        object.__setattr__(self, "env_from_config_maps", env_from_config_maps)
        object.__setattr__(self, "volumes", volumes)
        object.__setattr__(self, "volume_mounts", volume_mounts)
        object.__setattr__(self, "node_selector", node_selector)
        object.__setattr__(self, "tolerations", tolerations)
        object.__setattr__(self, "affinity", affinity)
        object.__setattr__(self, "priority_class_name", priority_class_name)

    def __repr__(self) -> str:
        env_keys = tuple(sorted(self.env)) if self.env else ()
        label_keys = tuple(sorted(self.labels)) if self.labels else ()
        volume_names = tuple(
            volume.get("name")
            for volume in (self.volumes or ())
            if isinstance(volume, Mapping) and isinstance(volume.get("name"), str)
        )
        node_selector_keys = tuple(sorted(self.node_selector)) if self.node_selector else ()
        return (
            f"KubernetesJobConfig(namespace={self.namespace!r}, "
            f"name_prefix={self.name_prefix!r}, image={self.image!r}, "
            f"service_account={self.service_account!r}, env_keys={env_keys!r}, "
            f"label_keys={label_keys!r}, backoff_limit={self.backoff_limit!r}, "
            f"active_deadline_seconds={self.active_deadline_seconds!r}, "
            f"ttl_seconds_after_finished={self.ttl_seconds_after_finished!r}, "
            f"image_pull_policy={self.image_pull_policy!r}, "
            f"restart_policy={self.restart_policy!r}, job_label={self.job_label!r}, "
            f"env_from_secret_count={len(self.env_from_secrets or ())!r}, "
            f"env_from_config_map_count={len(self.env_from_config_maps or ())!r}, "
            f"volume_names={volume_names!r}, "
            f"volume_mount_count={len(self.volume_mounts or ())!r}, "
            f"node_selector_keys={node_selector_keys!r}, "
            f"toleration_count={len(self.tolerations or ())!r}, "
            f"has_affinity={self.affinity is not None!r}, "
            f"priority_class_name={self.priority_class_name!r})"
        )


def _safe_getattr(obj: Any, key: str, default: Any = None) -> Any:
    try:
        return getattr(obj, key, default)
    except Exception:
        return default


def _read(obj: Any, *keys: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for key in keys:
            if key in obj:
                return obj[key]
        return default
    for key in keys:
        try:
            if hasattr(obj, key):
                return getattr(obj, key)
        except Exception:
            continue
    return default


def _to_plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _to_plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain(child) for child in value]
    to_dict = _safe_getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            converted = to_dict()
        except Exception:
            converted = None
        if isinstance(converted, Mapping):
            return {str(key): _to_plain(child) for key, child in converted.items()}
        if isinstance(converted, (list, tuple)):
            return [_to_plain(child) for child in converted]
    attribute_map = _safe_getattr(value, "attribute_map", None)
    if isinstance(attribute_map, Mapping):
        result: dict[str, Any] = {}
        for attr_name in attribute_map:
            child = _safe_getattr(value, str(attr_name), None)
            if child is not None:
                result[str(attr_name)] = _to_plain(child)
        return result
    return {}


def _non_negative_int(value: Any) -> int:
    if not _is_int(value) or value < 0:
        return 0
    return value


def _format_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return str(value)


_CONDITION_KEY_ALIASES = {
    "lastTransitionTime": "last_transition_time",
    "lastProbeTime": "last_probe_time",
}
_CONDITION_ATTR_KEYS = (
    "type",
    "status",
    "reason",
    "message",
    "last_transition_time",
    "last_probe_time",
)


def _normalize_condition(condition: Any) -> dict[str, Any] | None:
    raw: dict[str, Any] = {}
    if isinstance(condition, Mapping):
        raw = {str(key): _to_plain(value) for key, value in condition.items()}
    else:
        attribute_map = _safe_getattr(condition, "attribute_map", None)
        keys: list[str] = (
            [str(key) for key in attribute_map]
            if isinstance(attribute_map, Mapping)
            else list(_CONDITION_ATTR_KEYS)
        )
        for key in keys:
            value = _safe_getattr(condition, key, None)
            if value is not None:
                raw[key] = _to_plain(value)
        for camel, snake in _CONDITION_KEY_ALIASES.items():
            if snake not in raw:
                value = _safe_getattr(condition, camel, None)
                if value is not None:
                    raw[camel] = _to_plain(value)
    if not raw:
        return None
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        normalized[_CONDITION_KEY_ALIASES.get(key, key)] = value
    if "type" in normalized and normalized["type"] is not None:
        normalized["type"] = str(normalized["type"])
    status = normalized.get("status")
    if isinstance(status, bool):
        normalized["status"] = "True" if status else "False"
    elif status is not None:
        normalized["status"] = str(status)
    return normalized


def _condition_is_true(conditions: Sequence[Mapping[str, Any]], type_name: str) -> bool:
    for condition in conditions:
        if str(condition.get("type", "")) != type_name:
            continue
        if str(condition.get("status", "")).strip().lower() == "true":
            return True
    return False


def _find_condition(
    conditions: Sequence[Mapping[str, Any]], *type_names: str
) -> Mapping[str, Any] | None:
    for type_name in type_names:
        for condition in conditions:
            if str(condition.get("type", "")) == type_name:
                return condition
    return None


def _api_error_status(exc: Any) -> int | None:
    for attr in ("status", "status_code", "code"):
        value = _safe_getattr(exc, attr, None)
        if value is None or isinstance(value, bool):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _api_error_reason(exc: Any, secrets: Iterable[str]) -> str | None:
    value = _safe_getattr(exc, "reason", None)
    if value is None or not str(value).strip():
        return None
    return _shorten(redact_text(str(value), secrets), 200)


def _body_to_text(body: Any, secrets: Iterable[str]) -> str:
    if isinstance(body, (bytes, bytearray)):
        body = bytes(body).decode("utf-8", errors="replace")
    if isinstance(body, str):
        text = body.strip()
        if not text:
            return ""
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return redact_text(text, secrets)
    elif isinstance(body, (Mapping, list, tuple)):
        parsed = body
    else:
        return redact_text(str(body), secrets)
    try:
        safe = redact_value(_to_plain(parsed), secrets=secrets)
        return json.dumps(safe, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        return redact_text(str(parsed), secrets)


def _api_error_detail(exc: Any, secrets: Iterable[str]) -> str:
    parts: list[str] = []
    reason = _safe_getattr(exc, "reason", None)
    if reason is not None and str(reason).strip():
        parts.append(_shorten(redact_text(str(reason), secrets), 200))
    body = _safe_getattr(exc, "body", None)
    if body is None:
        body = _safe_getattr(exc, "message", None)
    if body is not None:
        text = _body_to_text(body, secrets)
        if text.strip():
            parts.append(_shorten(text, 400))
    if not parts:
        try:
            raw = str(exc)
        except Exception:
            raw = ""
        if raw.strip():
            parts.append(_shorten(redact_text(raw, secrets), 200))
    return ": ".join(parts)


@dataclass
class KubernetesJob:
    """A normalized Kubernetes Batch v1 Job record."""

    name: str
    namespace: str
    status: str = "Pending"
    active: int = 0
    succeeded: int = 0
    failed: int = 0
    conditions: tuple[dict[str, Any], ...] = ()
    started_at: str | None = None
    completed_at: str | None = None
    reason: str | None = None
    message: str | None = field(default=None, repr=False)
    raw_status: dict[str, Any] = field(default_factory=dict, repr=False)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_api(
        cls, payload: Any, *, namespace: str | None = None
    ) -> KubernetesJob:
        """Build a job record from a dict payload or attribute-style API object."""

        if isinstance(payload, cls):
            return payload
        if payload is None or (
            not isinstance(payload, Mapping) and not hasattr(payload, "metadata")
        ):
            raise KubernetesJobError(
                "Kubernetes job payload must be a mapping or an API object with metadata"
            )
        metadata = _read(payload, "metadata")
        raw_name = _read(metadata, "name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise KubernetesJobError("Kubernetes job payload is missing a valid metadata.name")
        name = raw_name.strip()
        raw_namespace = _read(metadata, "namespace")
        if isinstance(raw_namespace, str) and raw_namespace.strip():
            resolved_namespace = raw_namespace.strip()
        elif namespace:
            resolved_namespace = namespace
        else:
            resolved_namespace = "default"

        status_payload = _read(payload, "status")
        raw_status = _to_plain(status_payload)
        if not isinstance(raw_status, dict):
            raw_status = {}
        raw = _to_plain(payload)
        if not isinstance(raw, dict):
            raw = {}

        active = _non_negative_int(_read(status_payload, "active"))
        succeeded = _non_negative_int(_read(status_payload, "succeeded"))
        failed = _non_negative_int(_read(status_payload, "failed"))

        raw_conditions = _read(status_payload, "conditions")
        conditions_list: list[dict[str, Any]] = []
        if isinstance(raw_conditions, (list, tuple)):
            for condition in raw_conditions:
                normalized = _normalize_condition(condition)
                if normalized is not None:
                    conditions_list.append(normalized)
        conditions = tuple(conditions_list)

        # Job terminal state is defined by the Complete/Failed conditions.
        # The ``failed`` pod count is informational only: a Job with retries
        # enabled (backoffLimit > 0) may still be retrying.
        is_complete = _condition_is_true(conditions, "Complete")
        has_failed_condition = _condition_is_true(conditions, "Failed")
        if is_complete:
            status = "Complete"
        elif has_failed_condition:
            status = "Failed"
        elif active > 0 or succeeded > 0:
            status = "Running"
        else:
            status = "Pending"

        started_at = _format_timestamp(_read(status_payload, "startTime", "start_time"))
        completed_at = _format_timestamp(
            _read(status_payload, "completionTime", "completion_time")
        )
        terminal_condition = _find_condition(conditions, "Complete", "Failed")
        if completed_at is None and terminal_condition is not None:
            completed_at = _format_timestamp(
                terminal_condition.get("last_transition_time")
            )

        reason: str | None = None
        message: str | None = None
        if status == "Complete":
            selected = _find_condition(conditions, "Complete")
        elif status == "Failed":
            selected = _find_condition(conditions, "Failed")
        else:
            selected = None
        if selected is None:
            selected = terminal_condition
        if selected is not None:
            raw_reason = selected.get("reason")
            if raw_reason is not None:
                reason = str(raw_reason)
            raw_message = selected.get("message")
            if raw_message is not None:
                message = str(raw_message)

        return cls(
            name=name,
            namespace=resolved_namespace,
            status=status,
            active=active,
            succeeded=succeeded,
            failed=failed,
            conditions=conditions,
            started_at=started_at,
            completed_at=completed_at,
            reason=reason,
            message=message,
            raw_status=raw_status,
            raw=raw,
        )

    @property
    def is_complete(self) -> bool:
        return _condition_is_true(self.conditions, "Complete")

    @property
    def is_failed(self) -> bool:
        """Whether the Job has a terminal Failed condition.

        A non-zero ``failed`` pod count alone is not terminal because the Job
        controller may still be retrying pods.
        """

        if self.is_complete:
            return False
        return _condition_is_true(self.conditions, "Failed")

    @property
    def active_pods(self) -> int:
        return self.active

    @property
    def succeeded_pods(self) -> int:
        return self.succeeded

    @property
    def failed_pods(self) -> int:
        return self.failed

    def __repr__(self) -> str:
        return (
            f"KubernetesJob(name={self.name!r}, namespace={self.namespace!r}, "
            f"status={self.status!r}, active={self.active!r}, "
            f"succeeded={self.succeeded!r}, failed={self.failed!r})"
        )


def _list_items(response: Any, kind: str) -> list[Any]:
    if response is None:
        return []
    if isinstance(response, (list, tuple)):
        return list(response)
    items = _read(response, "items")
    if items is None:
        return []
    if not isinstance(items, (list, tuple)):
        raise KubernetesJobError(
            f"Unexpected Kubernetes {kind} list response: 'items' must be a list"
        )
    return list(items)


def _timestamp_sort_key(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        return text[:-1] + "+00:00"
    return text


def _pod_name(pod: Any) -> str | None:
    metadata = _read(pod, "metadata")
    raw_name = _read(metadata, "name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    return None


def _select_pod_name(pods: Sequence[Any]) -> str | None:
    best_key: tuple[int, str, str] | None = None
    best_name: str | None = None
    for pod in pods:
        name = _pod_name(pod)
        if name is None:
            continue
        status = _read(pod, "status")
        phase_value = _read(status, "phase")
        phase = "" if phase_value is None else str(phase_value).strip().lower()
        is_active = phase not in ACTIVE_POD_PHASES_EXCLUDED
        metadata = _read(pod, "metadata")
        created = _timestamp_sort_key(
            _read(metadata, "creationTimestamp", "creation_timestamp")
        )
        key = (1 if is_active else 0, created, name)
        if best_key is None or key > best_key:
            best_key = key
            best_name = name
    return best_name


class KubernetesJobBackend:
    """Manage Kubernetes Batch v1 Jobs through injected or lazily created clients.

    When ``batch_api``/``core_api`` are omitted, the optional ``kubernetes``
    package is imported on first use, kubeconfig is loaded from ``kube_config``
    (or the in-cluster service account when ``in_cluster=True``), and owned API
    clients are created. The official Kubernetes Python client has no uniform
    ``close()`` contract on generated API objects; ``close()`` closes only an
    ``ApiClient`` created by this backend and drops owned API references.
    Injected API objects are never closed or replaced.
    """

    def __init__(
        self,
        config: KubernetesJobConfig | None = None,
        *,
        batch_api: Any = None,
        core_api: Any = None,
        kube_config: str | os.PathLike[str] | None = None,
        context: str | None = None,
        in_cluster: bool | None = None,
        client_configuration: Any = None,
        poll_interval: float = 5.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if config is None:
            config = KubernetesJobConfig()
        if not isinstance(config, KubernetesJobConfig):
            raise KubernetesJobConfigError("config must be a KubernetesJobConfig instance")
        if in_cluster is not None and not isinstance(in_cluster, bool):
            raise KubernetesJobConfigError("in_cluster must be a boolean or None")
        if context is not None:
            context = _validate_non_empty_string(context, "context")
        resolved_kube_config: str | None = None
        if kube_config is not None:
            try:
                candidate = os.fspath(kube_config)
            except TypeError as exc:
                raise KubernetesJobConfigError("kube_config must be a path string") from exc
            resolved_kube_config = _validate_non_empty_string(candidate, "kube_config")
        if sleep is not None and not callable(sleep):
            raise KubernetesJobConfigError("sleep must be callable or None")
        poll_interval_value = _validate_positive_float(poll_interval, "poll_interval")

        self.config = config
        self.poll_interval = poll_interval_value
        self._batch_api = batch_api
        self._core_api = core_api
        self._owned_batch = False
        self._owned_core = False
        self._owned_api_client: Any = None
        self._kube_config = resolved_kube_config
        self._context = context
        self._in_cluster = in_cluster
        self._client_configuration = client_configuration
        self._sleep = sleep
        self._secrets: tuple[str, ...] = tuple(
            dict.fromkeys(
                value for value in (config.env or {}).values() if isinstance(value, str) and value
            )
        )

    def __repr__(self) -> str:
        return (
            f"KubernetesJobBackend(namespace={self.config.namespace!r}, "
            f"poll_interval={self.poll_interval!r})"
        )

    def __enter__(self) -> KubernetesJobBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close an owned ``ApiClient`` and drop owned API objects.

        Injected APIs are left untouched. Default generated API clients have no
        documented ``close()`` method, so dropping references is a no-op for
        them.
        """

        api_client = self._owned_api_client
        self._owned_api_client = None
        if api_client is not None:
            close = _safe_getattr(api_client, "close", None)
            if callable(close):
                close()
        if self._owned_batch:
            self._batch_api = None
            self._owned_batch = False
        if self._owned_core:
            self._core_api = None
            self._owned_core = False

    def _initialize_clients(self) -> None:
        k8s = _load_kubernetes()
        client_mod = _read(k8s, "client")
        config_mod = _read(k8s, "config")
        if client_mod is None or config_mod is None:
            raise KubernetesJobConfigError(
                "The Kubernetes package is missing the generated client/config modules"
            )
        cfg = self._client_configuration
        try:
            if self._in_cluster:
                if cfg is None:
                    config_mod.load_incluster_config()
                else:
                    config_mod.load_incluster_config(client_configuration=cfg)
            elif cfg is None or self._kube_config is not None or self._context is not None:
                kwargs: dict[str, Any] = {}
                if self._kube_config is not None:
                    kwargs["config_file"] = self._kube_config
                if self._context is not None:
                    kwargs["context"] = self._context
                if cfg is not None:
                    kwargs["client_configuration"] = cfg
                config_mod.load_kube_config(**kwargs)
        except Exception as exc:
            detail = _shorten(redact_text(str(exc), self._secrets))
            raise KubernetesJobConfigError(
                f"Failed to load Kubernetes configuration: {type(exc).__name__}: {detail}"
            ) from exc

        api_client = None
        if cfg is not None:
            api_client_cls = _read(client_mod, "ApiClient")
            if api_client_cls is not None:
                try:
                    api_client = api_client_cls(configuration=cfg)
                except Exception as exc:
                    detail = _shorten(redact_text(str(exc), self._secrets))
                    raise KubernetesJobConfigError(
                        f"Failed to create Kubernetes API client: "
                        f"{type(exc).__name__}: {detail}"
                    ) from exc
        try:
            new_batch = self._batch_api
            new_core = self._core_api
            owned_batch = self._owned_batch
            owned_core = self._owned_core
            if new_batch is None:
                if api_client is not None:
                    new_batch = client_mod.BatchV1Api(api_client)
                else:
                    new_batch = client_mod.BatchV1Api()
                owned_batch = True
            if new_core is None:
                if api_client is not None:
                    new_core = client_mod.CoreV1Api(api_client)
                else:
                    new_core = client_mod.CoreV1Api()
                owned_core = True
        except Exception as exc:
            if api_client is not None:
                close = _safe_getattr(api_client, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()
            detail = _shorten(redact_text(str(exc), self._secrets))
            raise KubernetesJobConfigError(
                f"Failed to create Kubernetes API clients: {type(exc).__name__}: {detail}"
            ) from exc

        self._batch_api = new_batch
        self._core_api = new_core
        self._owned_batch = owned_batch
        self._owned_core = owned_core
        self._owned_api_client = api_client

    def _ensure_batch_api(self) -> Any:
        if self._batch_api is None:
            self._initialize_clients()
        return self._batch_api

    def _ensure_core_api(self) -> Any:
        if self._core_api is None:
            self._initialize_clients()
        return self._core_api

    def _secrets_for(self, env: Mapping[str, str] | None = None) -> tuple[str, ...]:
        values = list(self._secrets)
        if env:
            values.extend(value for value in env.values() if value)
        return tuple(dict.fromkeys(values))

    def _api_failure(
        self,
        action: str,
        exc: Exception,
        *,
        name: str | None,
        namespace: str,
        secrets: Iterable[str],
        not_found: bool = False,
    ) -> KubernetesJobError:
        status = _api_error_status(exc)
        detail = _api_error_detail(exc, secrets)
        if not_found and status == 404 and name is not None:
            message = f"Kubernetes job {name!r} was not found in namespace {namespace!r}"
            if detail:
                message = f"{message}: {detail}"
            return KubernetesJobNotFoundError(message, status_code=404)
        prefix = "Kubernetes API error"
        if status is not None:
            prefix = f"{prefix} {status}"
        prefix = f"{prefix} during {action}"
        if name is not None:
            prefix = f"{prefix} for job {name!r}"
        prefix = f"{prefix} in namespace {namespace!r}"
        message = f"{prefix}: {detail}" if detail else prefix
        return KubernetesJobError(
            message,
            status_code=status,
            reason=_api_error_reason(exc, secrets),
        )

    def submit_job(
        self,
        name: str,
        command: Sequence[str],
        *,
        image: str | None = None,
        env: Mapping[str, str] | None = None,
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
        active_deadline_seconds: int | None = None,
        ttl_seconds_after_finished: int | None = None,
        service_account: str | None = None,
        backoff_limit: int | None = None,
        env_from_secrets: Sequence[str] | None = None,
        env_from_config_maps: Sequence[str] | None = None,
        volumes: Sequence[Mapping[str, Any]] | None = None,
        volume_mounts: Sequence[Mapping[str, Any]] | None = None,
        node_selector: Mapping[str, str] | None = None,
        tolerations: Sequence[Mapping[str, Any]] | None = None,
        affinity: Mapping[str, Any] | None = None,
        priority_class_name: str | None = None,
    ) -> KubernetesJob:
        """Create a Batch v1 Job and return its normalized record.

        Per-call ``env``, ``labels`` and ``node_selector`` are merged over
        config values (call values win). ``resources``, ``env_from_*``,
        ``volumes``, ``volume_mounts``, ``tolerations``, ``affinity`` and the
        numeric/string job options override the config when provided. The
        manifest is passed to the API as a plain dict matching the Kubernetes
        ``batch/v1`` Job schema.
        """

        target = _validate_dns1123_label(name, "name")
        if isinstance(command, (str, bytes, bytearray)) or not isinstance(command, Sequence):
            raise KubernetesJobConfigError("command must be a non-empty sequence of strings")
        command_list = list(command)
        if not command_list or any(not isinstance(part, str) for part in command_list):
            raise KubernetesJobConfigError("command must be a non-empty sequence of strings")
        if not command_list[0].strip():
            raise KubernetesJobConfigError("command must start with a non-empty executable")

        if image is None:
            resolved_image = self.config.image
            if resolved_image is None:
                raise KubernetesJobConfigError(
                    "image is required: pass image=... or set KubernetesJobConfig.image"
                )
        else:
            resolved_image = _validate_non_empty_string(image, "image")

        call_env = None if env is None else _validate_str_mapping(env, "env")
        call_labels = None if labels is None else _validate_labels(labels)
        call_resources = None if resources is None else _validate_resources(resources)
        call_env_from_secrets = (
            None
            if env_from_secrets is None
            else _validate_env_from_names(env_from_secrets, "env_from_secrets")
        )
        call_env_from_config_maps = (
            None
            if env_from_config_maps is None
            else _validate_env_from_names(env_from_config_maps, "env_from_config_maps")
        )
        call_volumes = None if volumes is None else _validate_volumes(volumes)
        call_volume_mounts = (
            None if volume_mounts is None else _validate_volume_mounts(volume_mounts)
        )
        call_node_selector = (
            None
            if node_selector is None
            else _validate_str_mapping(node_selector, "node_selector")
        )
        call_tolerations = (
            None if tolerations is None else _validate_tolerations(tolerations)
        )
        call_affinity = None if affinity is None else _validate_affinity(affinity)
        if priority_class_name is None:
            resolved_priority_class_name = self.config.priority_class_name
        else:
            resolved_priority_class_name = _validate_non_empty_string(
                priority_class_name, "priority_class_name"
            )

        merged_env: dict[str, str] = dict(self.config.env or {})
        if call_env:
            merged_env.update(call_env)
        merged_labels: dict[str, str] = dict(self.config.labels or {})
        if call_labels:
            merged_labels.update(call_labels)
        if call_resources is not None:
            resolved_resources: dict[str, Any] | None = call_resources
        elif self.config.resources is not None:
            resolved_resources = copy.deepcopy(dict(self.config.resources))
        else:
            resolved_resources = None
        if call_env_from_secrets is not None:
            resolved_env_from_secrets = call_env_from_secrets
        else:
            resolved_env_from_secrets = list(self.config.env_from_secrets or ())
        if call_env_from_config_maps is not None:
            resolved_env_from_config_maps = call_env_from_config_maps
        else:
            resolved_env_from_config_maps = list(self.config.env_from_config_maps or ())
        if call_volumes is not None:
            resolved_volumes: list[dict[str, Any]] | None = call_volumes
        elif self.config.volumes is not None:
            resolved_volumes = copy.deepcopy(
                [dict(volume) for volume in self.config.volumes]
            )
        else:
            resolved_volumes = None
        if call_volume_mounts is not None:
            resolved_volume_mounts: list[dict[str, Any]] | None = call_volume_mounts
        elif self.config.volume_mounts is not None:
            resolved_volume_mounts = copy.deepcopy(
                [dict(mount) for mount in self.config.volume_mounts]
            )
        else:
            resolved_volume_mounts = None
        _validate_mount_references(resolved_volumes, resolved_volume_mounts)
        merged_node_selector: dict[str, str] = dict(self.config.node_selector or {})
        if call_node_selector:
            merged_node_selector.update(call_node_selector)
        if call_tolerations is not None:
            resolved_tolerations: list[dict[str, Any]] | None = call_tolerations
        elif self.config.tolerations is not None:
            resolved_tolerations = copy.deepcopy(
                [dict(toleration) for toleration in self.config.tolerations]
            )
        else:
            resolved_tolerations = None
        if call_affinity is not None:
            resolved_affinity: dict[str, Any] | None = call_affinity
        elif self.config.affinity is not None:
            resolved_affinity = copy.deepcopy(dict(self.config.affinity))
        else:
            resolved_affinity = None

        resolved_backoff = (
            self.config.backoff_limit
            if backoff_limit is None
            else _validate_non_negative_int(backoff_limit, "backoff_limit")
        )
        resolved_deadline = (
            self.config.active_deadline_seconds
            if active_deadline_seconds is None
            else _validate_positive_int(active_deadline_seconds, "active_deadline_seconds")
        )
        resolved_ttl = (
            self.config.ttl_seconds_after_finished
            if ttl_seconds_after_finished is None
            else _validate_non_negative_int(
                ttl_seconds_after_finished, "ttl_seconds_after_finished"
            )
        )
        if service_account is None:
            resolved_service_account = self.config.service_account
        else:
            resolved_service_account = _validate_non_empty_string(
                service_account, "service_account"
            )

        namespace = self.config.namespace
        metadata: dict[str, Any] = {"name": target, "namespace": namespace}
        if merged_labels:
            metadata["labels"] = dict(merged_labels)

        container: dict[str, Any] = {
            "name": CONTAINER_NAME,
            "image": resolved_image,
            "command": command_list,
        }
        if merged_env:
            container["env"] = [
                {"name": key, "value": merged_env[key]} for key in sorted(merged_env)
            ]
        env_from: list[dict[str, Any]] = [
            {"secretRef": {"name": name}} for name in resolved_env_from_secrets
        ]
        env_from.extend(
            {"configMapRef": {"name": name}} for name in resolved_env_from_config_maps
        )
        if env_from:
            container["envFrom"] = env_from
        if resolved_resources:
            container["resources"] = resolved_resources
        if resolved_volume_mounts:
            container["volumeMounts"] = resolved_volume_mounts
        if self.config.image_pull_policy is not None:
            container["imagePullPolicy"] = self.config.image_pull_policy

        pod_spec: dict[str, Any] = {"restartPolicy": self.config.restart_policy}
        if resolved_service_account is not None:
            pod_spec["serviceAccountName"] = resolved_service_account
        if resolved_priority_class_name is not None:
            pod_spec["priorityClassName"] = resolved_priority_class_name
        if merged_node_selector:
            pod_spec["nodeSelector"] = dict(merged_node_selector)
        if resolved_tolerations:
            pod_spec["tolerations"] = resolved_tolerations
        if resolved_affinity:
            pod_spec["affinity"] = resolved_affinity
        if resolved_volumes:
            pod_spec["volumes"] = resolved_volumes
        pod_spec["containers"] = [container]

        spec: dict[str, Any] = {"backoffLimit": resolved_backoff}
        if resolved_deadline is not None:
            spec["activeDeadlineSeconds"] = resolved_deadline
        if resolved_ttl is not None:
            spec["ttlSecondsAfterFinished"] = resolved_ttl
        spec["template"] = {
            "metadata": {"labels": dict(merged_labels)} if merged_labels else {},
            "spec": pod_spec,
        }
        manifest: dict[str, Any] = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": metadata,
            "spec": spec,
        }

        secrets = self._secrets_for(merged_env)
        batch_api = self._ensure_batch_api()
        try:
            response = batch_api.create_namespaced_job(namespace=namespace, body=manifest)
        except Exception as exc:
            raise self._api_failure(
                "create_namespaced_job",
                exc,
                name=target,
                namespace=namespace,
                secrets=secrets,
                not_found=False,
            ) from exc
        if response is None or (isinstance(response, Mapping) and not response):
            return KubernetesJob(name=target, namespace=namespace, status="Pending")
        return KubernetesJob.from_api(response, namespace=namespace)

    def get_job(self, name: str) -> KubernetesJob:
        target = _validate_dns1123_label(name, "name")
        namespace = self.config.namespace
        batch_api = self._ensure_batch_api()
        try:
            response = batch_api.read_namespaced_job(name=target, namespace=namespace)
        except Exception as exc:
            raise self._api_failure(
                "read_namespaced_job",
                exc,
                name=target,
                namespace=namespace,
                secrets=self._secrets,
                not_found=True,
            ) from exc
        return KubernetesJob.from_api(response, namespace=namespace)

    def list_jobs(
        self, label_selector: str | Mapping[str, str] | None = None
    ) -> list[KubernetesJob]:
        selector: str | None
        if label_selector is None:
            selector = None
        elif isinstance(label_selector, Mapping):
            selector = build_label_selector(label_selector)
        elif isinstance(label_selector, str):
            selector = label_selector if label_selector.strip() else None
        else:
            raise KubernetesJobConfigError(
                "label_selector must be a string, mapping or None"
            )
        namespace = self.config.namespace
        batch_api = self._ensure_batch_api()
        kwargs: dict[str, Any] = {"namespace": namespace}
        if selector is not None:
            kwargs["label_selector"] = selector
        try:
            response = batch_api.list_namespaced_job(**kwargs)
        except Exception as exc:
            raise self._api_failure(
                "list_namespaced_job",
                exc,
                name=None,
                namespace=namespace,
                secrets=self._secrets,
            ) from exc
        items = _list_items(response, "job")
        return [KubernetesJob.from_api(item, namespace=namespace) for item in items]

    def wait_for_job(
        self,
        name: str,
        *,
        timeout: float = 300.0,
        poll_interval: float | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> KubernetesJob:
        """Poll until the job completes, fails, or ``timeout`` expires."""

        target = _validate_dns1123_label(name, "name")
        timeout_value = _validate_positive_float(timeout, "timeout")
        raw_interval = self.poll_interval if poll_interval is None else poll_interval
        interval = _validate_positive_float(raw_interval, "poll_interval")
        if sleep is not None and not callable(sleep):
            raise KubernetesJobConfigError("sleep must be callable or None")
        sleep_fn = sleep if sleep is not None else self._sleep
        if sleep_fn is None:
            sleep_fn = time.sleep
        namespace = self.config.namespace
        deadline = time.monotonic() + timeout_value
        while True:
            job = self.get_job(target)
            if job.is_complete:
                return job
            if job.is_failed:
                details = [
                    f"Kubernetes job {job.name!r} in namespace {job.namespace!r} "
                    f"failed with status {job.status!r}"
                ]
                if job.failed:
                    details.append(f"failed pods: {job.failed}")
                if job.reason:
                    redacted_reason = _shorten(
                        redact_text(job.reason, self._secrets), 200
                    )
                    details.append(f"reason={redacted_reason!r}")
                if job.message:
                    redacted_message = _shorten(
                        redact_text(job.message, self._secrets), 300
                    )
                    details.append(f"message={redacted_message!r}")
                raise KubernetesJobFailedError(" ".join(details))
            now = time.monotonic()
            if now >= deadline:
                raise KubernetesJobTimeoutError(
                    f"Timed out after {timeout_value}s waiting for Kubernetes job "
                    f"{target!r} in namespace {namespace!r} "
                    f"(last status: {job.status!r})"
                )
            remaining = deadline - now
            sleep_fn(max(0.0, min(interval, remaining)))

    def logs(
        self,
        name: str,
        *,
        container: str | None = None,
        tail_lines: int | None = None,
        timestamps: bool = False,
    ) -> str:
        """Return logs from the latest active pod of a job (or latest pod)."""

        target = _validate_dns1123_label(name, "name")
        if container is not None:
            container = _validate_non_empty_string(container, "container")
        if tail_lines is not None:
            tail_lines = _validate_positive_int(tail_lines, "tail_lines")
        namespace = self.config.namespace
        selector = f"{self.config.job_label}={target}"
        core_api = self._ensure_core_api()
        try:
            response = core_api.list_namespaced_pod(
                namespace=namespace, label_selector=selector
            )
        except Exception as exc:
            raise self._api_failure(
                "list_namespaced_pod",
                exc,
                name=target,
                namespace=namespace,
                secrets=self._secrets,
                not_found=True,
            ) from exc
        pods = _list_items(response, "pod")
        if not pods:
            raise KubernetesJobNotFoundError(
                f"No pods found for Kubernetes job {target!r} in namespace {namespace!r}",
                status_code=404,
            )
        pod_name = _select_pod_name(pods)
        if pod_name is None:
            raise KubernetesJobNotFoundError(
                f"No named pods found for Kubernetes job {target!r} "
                f"in namespace {namespace!r}",
                status_code=404,
            )
        try:
            result = core_api.read_namespaced_pod_log(
                name=pod_name,
                namespace=namespace,
                container=container,
                tail_lines=tail_lines,
                timestamps=bool(timestamps),
            )
        except Exception as exc:
            raise self._api_failure(
                "read_namespaced_pod_log",
                exc,
                name=target,
                namespace=namespace,
                secrets=self._secrets,
                not_found=True,
            ) from exc
        if result is None:
            return ""
        if isinstance(result, (bytes, bytearray)):
            return bytes(result).decode("utf-8", errors="replace")
        if isinstance(result, str):
            return result
        return str(result)

    def cancel_job(self, name: str, *, propagation_policy: str = "Background") -> None:
        target = _validate_dns1123_label(name, "name")
        if (
            not isinstance(propagation_policy, str)
            or propagation_policy not in ALLOWED_PROPAGATION_POLICIES
        ):
            allowed = ", ".join(sorted(ALLOWED_PROPAGATION_POLICIES))
            raise KubernetesJobConfigError(
                f"propagation_policy must be one of: {allowed}"
            )
        namespace = self.config.namespace
        batch_api = self._ensure_batch_api()
        try:
            batch_api.delete_namespaced_job(
                name=target,
                namespace=namespace,
                propagation_policy=propagation_policy,
            )
        except Exception as exc:
            raise self._api_failure(
                "delete_namespaced_job",
                exc,
                name=target,
                namespace=namespace,
                secrets=self._secrets,
                not_found=True,
            ) from exc
        return None

    def delete_job(self, name: str, *, propagation_policy: str = "Background") -> None:
        """Alias for :meth:`cancel_job`."""

        return self.cancel_job(name, propagation_policy=propagation_policy)


__all__ = [
    "ACTIVE_POD_PHASES_EXCLUDED",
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
