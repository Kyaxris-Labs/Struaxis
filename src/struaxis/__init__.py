"""Struaxis: local-first, adapter-driven DAG runtime.

Core package has zero mandatory third-party dependencies. Optional extras add
HTTP adapters (``struaxis[http]``) and development tooling (``struaxis[dev]``).
"""

from __future__ import annotations

from struaxis.core.errors import StruaxisError
from struaxis.core.types import Artifact, File, JSON, Text, Value

__all__ = ["Artifact", "File", "JSON", "StruaxisError", "Text", "Value", "__version__"]

__version__ = "0.1.0"
