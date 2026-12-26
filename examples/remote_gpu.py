"""Run one detached command on a remote GPU host over SSH.

Required environment:
- ``STRUAXIS_SSH_HOST``: remote hostname/IP
Optional:
- ``STRUAXIS_SSH_USER``, ``STRUAXIS_SSH_PORT``, ``STRUAXIS_SSH_KEY``
- ``STRUAXIS_REMOTE_CMD``: command to run (default: ``nvidia-smi``)

The runner polls status, streams incremental logs, detects missing heartbeats,
cancels on timeout, and cleans up the remote job directory.
"""

from __future__ import annotations

import os

from struaxis.adapters.executors import RemoteJobRunner, SSHRemoteBackend


def main() -> None:
    host = os.environ.get("STRUAXIS_SSH_HOST")
    if not host:
        print("Set STRUAXIS_SSH_HOST (and optionally STRUAXIS_SSH_USER/PORT/KEY) to run this example.")
        return
    user = os.environ.get("STRUAXIS_SSH_USER") or None
    port = int(os.environ.get("STRUAXIS_SSH_PORT", "22"))
    key = os.environ.get("STRUAXIS_SSH_KEY") or None
    command = os.environ.get("STRUAXIS_REMOTE_CMD", "nvidia-smi")
    backend = SSHRemoteBackend(
        host,
        user=user,
        port=port,
        identity_file=key,
    )
    runner = RemoteJobRunner(
        backend,
        poll_interval=2.0,
        timeout=float(os.environ.get("STRUAXIS_REMOTE_TIMEOUT", "120")),
        heartbeat_timeout=float(os.environ.get("STRUAXIS_HEARTBEAT_TIMEOUT", "60")),
    )
    result = runner.run(
        command,
        on_log=lambda chunk: print(chunk, end="", flush=True),
    )
    print(f"\nstate={result.state} exit_code={result.exit_code} timed_out={result.timed_out}")


if __name__ == "__main__":
    main()
