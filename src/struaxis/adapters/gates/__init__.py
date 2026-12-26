"""Admission gates for validating pipeline payloads and datasets."""

from __future__ import annotations

from struaxis.adapters.gates.base import GateResult
from struaxis.adapters.gates.hash_lock import HashLockGate, load_hash_manifest
from struaxis.adapters.gates.license_registry import LicenseRegistryGate
from struaxis.adapters.gates.overlap import OverlapGate, normalize_text
from struaxis.adapters.gates.schema import SchemaGate, validate_schema

__all__ = [
    "GateResult",
    "HashLockGate",
    "LicenseRegistryGate",
    "OverlapGate",
    "SchemaGate",
    "load_hash_manifest",
    "normalize_text",
    "validate_schema",
]
