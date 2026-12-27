"""Admission gates for validating pipeline payloads and datasets."""

from __future__ import annotations

from struaxis.adapters.gates.base import GateResult
from struaxis.adapters.gates.dedup import DedupGate, NearDuplicateGate
from struaxis.adapters.gates.hash_lock import HashLockGate, load_hash_manifest
from struaxis.adapters.gates.license_registry import LicenseRegistryGate
from struaxis.adapters.gates.overlap import OverlapGate, normalize_text
from struaxis.adapters.gates.pii import PiiFinding, PiiGate, scan_pii
from struaxis.adapters.gates.schema import SchemaGate, validate_schema

__all__ = [
    "DedupGate",
    "GateResult",
    "HashLockGate",
    "LicenseRegistryGate",
    "NearDuplicateGate",
    "OverlapGate",
    "PiiFinding",
    "PiiGate",
    "SchemaGate",
    "load_hash_manifest",
    "normalize_text",
    "scan_pii",
    "validate_schema",
]
