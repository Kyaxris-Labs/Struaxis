"""Struaxis: local-first, adapter-driven DAG runtime.

Core package has zero mandatory third-party dependencies. Optional extras add
HTTP adapters (``struaxis[http]``), Hugging Face Hub support (``struaxis[hf]``),
Kubernetes jobs (``struaxis[k8s]``), OpenTelemetry support (``struaxis[otel]``),
the complete runtime set (``struaxis[all]``) and development tooling
(``struaxis[dev]``).
"""

from __future__ import annotations

from struaxis.artifacts.refs import ArtifactRef
from struaxis.artifacts.store import ArtifactStore
from struaxis.core.context import NodeContext
from struaxis.core.errors import NodeTimeoutError, StruaxisError
from struaxis.core.graph import Graph
from struaxis.core.node import MapNodeSpec, NodeSpec, RetryPolicy, map_node, node
from struaxis.core.pipeline import Pipeline
from struaxis.core.types import JSON, Artifact, File, Text, Value
from struaxis.ledger.store import Ledger
from struaxis.runtime.engine import CancelToken, Engine, RunResult

__all__ = [
    "Artifact",
    "ArtifactRef",
    "ArtifactStore",
    "CancelToken",
    "Engine",
    "File",
    "Graph",
    "JSON",
    "Ledger",
    "MapNodeSpec",
    "NodeContext",
    "NodeSpec",
    "NodeTimeoutError",
    "Pipeline",
    "RetryPolicy",
    "RunResult",
    "StruaxisError",
    "Text",
    "Value",
    "__version__",
    "map_node",
    "node",
]

__version__ = "1.0.0"
