"""Executor primitives and the generic SSH remote job runner."""

from __future__ import annotations

from struaxis.adapters.executors.async_pool import (
    AsyncPool,
    ThreadPool,
    run_async_batch,
    run_thread_pool,
)
from struaxis.adapters.executors.ssh import (
    JobBackend,
    LocalSubprocessTransport,
    RemoteJobResult,
    RemoteJobRunner,
    RemoteJobStatus,
    SSHCommandTransport,
    SSHRemoteBackend,
    SSHRemoteError,
)

__all__ = [
    "AsyncPool",
    "JobBackend",
    "LocalSubprocessTransport",
    "RemoteJobResult",
    "RemoteJobRunner",
    "RemoteJobStatus",
    "SSHCommandTransport",
    "SSHRemoteBackend",
    "SSHRemoteError",
    "ThreadPool",
    "run_async_batch",
    "run_thread_pool",
]
