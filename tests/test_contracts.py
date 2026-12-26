"""Shared contracts: errors, type markers, redaction."""

from __future__ import annotations

import pytest

import struaxis
from struaxis.core.errors import (
    AdapterUnavailableError,
    ArtifactCorruptError,
    ArtifactError,
    ArtifactMissingError,
    CancelledError,
    DagValidationError,
    GateRejected,
    LedgerError,
    NodeExecutionError,
    RetryableError,
    StruaxisError,
)
from struaxis.core.types import Artifact, File, JSON, Text, TypeKind, TypeMarker, Value
from struaxis.redaction import REDACTED, redact_text, redact_value


def test_public_package_metadata():
    assert struaxis.__version__ == "0.1.0"
    assert struaxis.File is File
    assert struaxis.JSON is JSON


def test_error_hierarchy():
    assert issubclass(RetryableError, NodeExecutionError)
    assert issubclass(NodeExecutionError, StruaxisError)
    for cls in (
        AdapterUnavailableError,
        ArtifactCorruptError,
        ArtifactError,
        ArtifactMissingError,
        CancelledError,
        DagValidationError,
        GateRejected,
        LedgerError,
    ):
        assert issubclass(cls, StruaxisError), cls
    assert issubclass(ArtifactMissingError, ArtifactError)
    assert issubclass(ArtifactCorruptError, ArtifactError)


def test_type_markers_are_singletons_and_distinct():
    assert File.kind is TypeKind.FILE
    assert JSON.kind is TypeKind.JSON
    assert Value.kind is TypeKind.VALUE
    assert Artifact.kind is TypeKind.ARTIFACT
    assert Text.kind is TypeKind.TEXT
    assert len({File, JSON, Value, Artifact, Text}) == 5
    assert TypeMarker(TypeKind.FILE) == File


def test_redact_text_masks_known_secret_values():
    text = "authorization: Bearer sk-live-123 and key=sk-live-123"
    out = redact_text(text, secrets=["sk-live-123"])
    assert "sk-live-123" not in out
    assert REDACTED in out


def test_redact_value_masks_secret_named_keys_and_nested_values():
    value = {
        "api_key": "abc123",
        "nested": {"Authorization": "Bearer xyz", "safe": "visible"},
        "list": [{"token": "tok"}, "Bearer secret-token"],
        "note": "value=secret-token",
    }
    out = redact_value(value, secrets=["secret-token"])
    assert out["api_key"] == REDACTED
    assert out["nested"]["Authorization"] == REDACTED
    assert out["nested"]["safe"] == "visible"
    assert out["list"][0]["token"] == REDACTED
    assert "secret-token" not in str(out)
    assert "xyz" not in str(out)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@example.com/path?token=abc",
        "postgres://user:pass@db:5432/x",
    ],
)
def test_redact_text_masks_url_credentials(url):
    out = redact_text(url)
    assert "pass" not in out
    assert REDACTED in out
