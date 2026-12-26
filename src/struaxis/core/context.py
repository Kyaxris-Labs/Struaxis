"""Execution context passed to node callables."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from struaxis.redaction import redact_text


class RedactingFilter(logging.Filter):
    """Redact known secrets and common credential patterns from log records.

    The filter rewrites ``record.msg`` / ``record.args`` into a single redacted
    message and also scrubs pre-formatted exception and stack text.
    """

    def __init__(self, secrets: Iterable[str] = (), name: str = "") -> None:
        super().__init__(name)
        if isinstance(secrets, str):
            secrets = (secrets,)
        self.secrets: tuple[str, ...] = tuple(str(secret) for secret in secrets if secret)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = redact_text(message, self.secrets)
        record.args = ()
        if record.exc_info and not record.exc_text:
            try:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            except Exception:
                record.exc_text = None
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text, self.secrets)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info, self.secrets)
        return True


def _context_logger(base: logging.Logger, secrets: Iterable[str]) -> logging.Logger:
    """Create a private logger view that filters records before propagation.

    A standalone logger whose parent is ``base`` keeps ``base`` untouched while
    still routing records to its handlers (and up the normal logger hierarchy).
    """

    wrapper = logging.Logger(base.name, level=logging.NOTSET)
    wrapper.parent = base
    wrapper.propagate = True
    wrapper.disabled = base.disabled
    wrapper.addFilter(RedactingFilter(secrets))
    return wrapper


@dataclass
class NodeContext:
    """Everything a node callable needs during one execution attempt.

    All fields have sensible defaults; the runtime normally constructs this via
    keyword arguments with run, attempt, workspace and artifact information.
    """

    run_id: str = ""
    node_run_id: int | None = None
    node_name: str = ""
    attempt: int = 1
    workdir: Path = field(default_factory=lambda: Path("."))
    home: Path = field(default_factory=lambda: Path("."))
    config: Mapping[str, Any] = field(default_factory=dict)
    workspace: Path | None = None
    artifacts: Any = None
    logger: logging.Logger | None = None
    secrets: tuple[str, ...] = ()
    adapters: Mapping[str, Any] = field(default_factory=dict)
    output_names: tuple[str, ...] = ()
    output_paths: dict[str, Path] = field(default_factory=dict)
    reference_outputs: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir) if self.workdir is not None else Path(".")
        self.home = Path(self.home) if self.home is not None else Path(".")
        if self.workspace is not None:
            self.workspace = Path(self.workspace)
        self.config = dict(self.config) if self.config is not None else {}
        if isinstance(self.secrets, str):
            self.secrets = (self.secrets,)
        else:
            self.secrets = tuple(str(secret) for secret in (self.secrets or ()) if secret)
        self.adapters = dict(self.adapters) if self.adapters is not None else {}
        if isinstance(self.output_names, str):
            self.output_names = (self.output_names,)
        else:
            self.output_names = tuple(self.output_names or ())
        self.output_paths = {
            str(name): Path(path) for name, path in (self.output_paths or {}).items()
        }
        self.reference_outputs = set(self.reference_outputs or ())

        base_logger = (
            self.logger
            if isinstance(self.logger, logging.Logger)
            else logging.getLogger("struaxis.node")
        )
        self.logger = _context_logger(base_logger, self.secrets)

    # -- outputs ------------------------------------------------------------

    def _check_output_name(self, name: str) -> None:
        if self.output_names and name not in self.output_names:
            declared = ", ".join(self.output_names)
            raise KeyError(
                f"undeclared output {name!r} for node {self.node_name!r}; declared outputs: {declared}"
            )

    def output_path(self, name: str) -> Path:
        """Return the path where output ``name`` should be written.

        Bound paths are returned as-is; otherwise ``workdir/outputs/<name>`` is
        used. Parent directories are created on demand.
        """

        self._check_output_name(name)
        bound = self.output_paths.get(name)
        path = self.workdir / "outputs" / name if bound is None else Path(bound)
        self.output_paths[name] = path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def bind_output_path(self, name: str, path: Path | str) -> Path:
        """Bind output ``name`` to an explicit filesystem path."""

        self._check_output_name(name)
        resolved = Path(path)
        self.output_paths[name] = resolved
        return resolved

    def mark_reference(self, name: str) -> None:
        """Mark output ``name`` as a reference artifact (hash + path, no CAS copy)."""

        self._check_output_name(name)
        self.reference_outputs.add(name)

    def reference_output(self, name: str) -> Path:
        """Mark output ``name`` as a reference artifact and return its path."""

        self._check_output_name(name)
        self.mark_reference(name)
        return self.output_path(name)

    def is_reference_output(self, name: str) -> bool:
        return name in self.reference_outputs

    # -- adapters -----------------------------------------------------------

    def get_adapter(self, name: str) -> Any:
        """Return a configured adapter or raise a helpful :class:`KeyError`."""

        adapter = self.adapters.get(name) if name in self.adapters else None
        if name not in self.adapters or adapter is None:
            available = ", ".join(sorted(str(item) for item in self.adapters)) or "(none)"
            raise KeyError(
                f"adapter {name!r} is not available for node {self.node_name!r}; "
                f"configured adapters: {available}"
            )
        return adapter

    def require_adapter(self, name: str) -> Any:
        """Alias for :meth:`get_adapter` that always returns a configured adapter."""

        return self.get_adapter(name)

    # -- logging ------------------------------------------------------------

    def log(self, level: int, message: object, *args: Any, **kwargs: Any) -> None:
        """Log through the redacting context logger."""

        if self.logger is not None:
            self.logger.log(level, message, *args, **kwargs)
