"""Typed exception hierarchy shared by the core and adapters."""

from __future__ import annotations


class StruaxisError(Exception):
    """Base class for all Struaxis errors."""


class DagValidationError(StruaxisError):
    """The pipeline DAG or its bindings are invalid."""


class NodeExecutionError(StruaxisError):
    """A node failed while executing."""


class RetryableError(NodeExecutionError):
    """A transient failure that is safe to retry under the retry policy."""


class NodeTimeoutError(RetryableError):
    """A node attempt exceeded its configured ``timeout_seconds`` budget."""


class CancelledError(StruaxisError):
    """A run or node was cancelled."""


class ArtifactError(StruaxisError):
    """Base class for artifact store failures."""


class ArtifactMissingError(ArtifactError):
    """An artifact blob or referenced file is missing."""


class ArtifactCorruptError(ArtifactError):
    """An artifact exists but its content hash does not match."""


class LedgerError(StruaxisError):
    """The SQLite run ledger failed or is inconsistent."""


class GateRejected(StruaxisError):
    """An admission gate rejected a pipeline payload."""


class AdapterUnavailableError(StruaxisError):
    """An optional adapter dependency or configuration is unavailable."""
