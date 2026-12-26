"""Generic SSH remote job backend and polling runner.

The backend drives detached remote jobs through plain ``ssh`` invocations
(scripts are sent over stdin to ``bash -s``) so it needs no third-party
packages. Tests can inject any object implementing :class:`SSHCommandTransport`
or :class:`JobBackend`.
"""

from __future__ import annotations

import logging
import math
import re
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from struaxis.redaction import redact_text

logger = logging.getLogger(__name__)

__all__ = [
    "JobBackend",
    "LocalSubprocessTransport",
    "RemoteJobResult",
    "RemoteJobRunner",
    "RemoteJobStatus",
    "SSHCommandTransport",
    "SSHRemoteBackend",
    "SSHRemoteError",
]

JOB_STATES = frozenset({"running", "succeeded", "failed", "unknown"})
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
_MAX_ERROR_CHARS = 2000


class SSHRemoteError(RuntimeError):
    """An SSH command failed or returned output that violates the protocol."""


@dataclass
class RemoteJobStatus:
    """Snapshot of a remote job's state."""

    state: str
    exit_code: int | None = None
    heartbeat_at: float | None = None

    def __post_init__(self) -> None:
        if self.state not in JOB_STATES:
            raise ValueError(f"invalid remote job state: {self.state!r}")


@dataclass
class RemoteJobResult:
    """Final outcome of a job supervised by :class:`RemoteJobRunner`."""

    job_id: str
    state: str
    exit_code: int | None
    output: str
    duration_s: float
    timed_out: bool = False
    cancelled: bool = False
    heartbeat_lost: bool = False


@runtime_checkable
class JobBackend(Protocol):
    """Minimal backend contract for detached remote jobs."""

    def start(self, job_id: str, command: str) -> None: ...

    def status(self, job_id: str) -> RemoteJobStatus: ...

    def logs(self, job_id: str, offset: int = 0) -> tuple[str, int]: ...

    def cancel(self, job_id: str) -> None: ...

    def cleanup(self, job_id: str) -> None: ...


@runtime_checkable
class SSHCommandTransport(Protocol):
    """Executes an ``ssh`` argv with a script on stdin."""

    def run(
        self,
        argv: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


class LocalSubprocessTransport:
    """Default transport: run ``argv`` locally via :mod:`subprocess`."""

    def run(
        self,
        argv: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(arg) for arg in argv],
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )


def _validate_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _validate_optional_positive(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _validate_positive(value, name)


def _validate_port(port: object) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be an integer between 1 and 65535, got {port!r}")
    return port


def _validate_host(host: object) -> str:
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a non-empty string")
    cleaned = host.strip()
    if cleaned.startswith("-") or any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned
    ):
        raise ValueError(f"invalid ssh host: {host!r}")
    return cleaned


def _validate_user(user: object) -> str | None:
    if user is None:
        return None
    if not isinstance(user, str) or not user.strip() or user.startswith("-") or "@" in user:
        raise ValueError(f"invalid ssh user: {user!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in user):
        raise ValueError(f"invalid ssh user: {user!r}")
    return user


def _check_job_id(job_id: object) -> str:
    if not isinstance(job_id, str) or job_id in {".", ".."} or _JOB_ID_RE.fullmatch(job_id) is None:
        raise ValueError(f"invalid job_id: {job_id!r}")
    return job_id


def _check_command(command: object) -> str:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    if "\x00" in command:
        raise ValueError("command must not contain NUL bytes")
    return command


_WRAPPER_TEMPLATE = r"""#!/usr/bin/env bash
set -u
JOB_DIR="$1"
PID_FILE="$JOB_DIR/pid"
HEARTBEAT="$JOB_DIR/heartbeat"
EXIT_FILE="$JOB_DIR/exit_code"
LOG_FILE="$JOB_DIR/job.log"

echo "$$" > "$PID_FILE"
date +%s > "$HEARTBEAT"

heartbeat_loop() {
  while :; do
    date +%s > "$HEARTBEAT.tmp" 2>/dev/null || true
    mv -f "$HEARTBEAT.tmp" "$HEARTBEAT" 2>/dev/null || true
    sleep __HEARTBEAT_INTERVAL__
  done
}
heartbeat_loop &
HB_PID=$!

bash "$JOB_DIR/run.sh" >> "$LOG_FILE" 2>&1 < /dev/null &
CHILD_PID=$!

wait "$CHILD_PID"
STATUS=$?
pkill -TERM -P "$HB_PID" 2>/dev/null || true
kill "$HB_PID" 2>/dev/null || true
printf '%s\n' "$STATUS" > "$EXIT_FILE.tmp"
mv -f "$EXIT_FILE.tmp" "$EXIT_FILE"
date +%s > "$HEARTBEAT"
exit "$STATUS"
"""

_START_SCRIPT_TEMPLATE = r"""set -eu
umask 077
JOB_DIR=__JOB_DIR__
mkdir -p -- "$JOB_DIR"
rm -f -- "$JOB_DIR/exit_code" "$JOB_DIR/exit_code.tmp" "$JOB_DIR/cancelled" "$JOB_DIR/pid" "$JOB_DIR/heartbeat" "$JOB_DIR/heartbeat.tmp"
: > "$JOB_DIR/job.log"
printf '%s\n' __COMMAND__ > "$JOB_DIR/run.sh"
cat > "$JOB_DIR/wrapper.sh" <<'STRUAXIS_WRAPPER_EOF'
__WRAPPER__STRUAXIS_WRAPPER_EOF
chmod 700 "$JOB_DIR/run.sh" "$JOB_DIR/wrapper.sh"
nohup setsid bash "$JOB_DIR/wrapper.sh" "$JOB_DIR" >> "$JOB_DIR/job.log" 2>&1 < /dev/null &
i=0
while [ "$i" -lt 50 ]; do
  if [ -s "$JOB_DIR/pid" ]; then
    break
  fi
  sleep 0.1
  i=$((i + 1))
done
if [ ! -s "$JOB_DIR/pid" ]; then
  echo "struaxis: remote job wrapper did not start" >&2
  exit 1
fi
"""

_STATUS_SCRIPT_TEMPLATE = r"""set -u
JOB_DIR=__JOB_DIR__
EXIT_FILE="$JOB_DIR/exit_code"
HEARTBEAT="$JOB_DIR/heartbeat"
PID_FILE="$JOB_DIR/pid"
CANCEL_FILE="$JOB_DIR/cancelled"

hb=""
if [ -r "$HEARTBEAT" ]; then
  raw_hb=$(head -n 1 "$HEARTBEAT" 2>/dev/null || true)
  if [[ "$raw_hb" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    hb="$raw_hb"
  fi
fi
if [ -z "$hb" ]; then
  hb="-"
fi

if [ -f "$EXIT_FILE" ]; then
  code=$(head -n 1 "$EXIT_FILE" 2>/dev/null || true)
  if [[ "$code" =~ ^-?[0-9]+$ ]]; then
    if [ "$code" -eq 0 ]; then
      printf 'succeeded %s %s\n' "$code" "$hb"
    else
      printf 'failed %s %s\n' "$code" "$hb"
    fi
    exit 0
  fi
fi

if [ -f "$CANCEL_FILE" ]; then
  printf 'failed 143 %s\n' "$hb"
  exit 0
fi

alive=0
if [ -f "$PID_FILE" ]; then
  pid=$(head -n 1 "$PID_FILE" 2>/dev/null || true)
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    alive=1
  fi
fi

if [ "$alive" -eq 1 ]; then
  printf 'running - %s\n' "$hb"
else
  printf 'unknown - %s\n' "$hb"
fi
"""

_LOGS_SCRIPT_TEMPLATE = r"""set -u
JOB_DIR=__JOB_DIR__
LOG_FILE="$JOB_DIR/job.log"
OFFSET=__OFFSET__
if [ -f "$LOG_FILE" ]; then
  tail -c +$((OFFSET + 1)) -- "$LOG_FILE"
fi
"""

_CANCEL_SCRIPT_TEMPLATE = r"""set -u
umask 077
JOB_DIR=__JOB_DIR__
PID_FILE="$JOB_DIR/pid"
CANCEL_FILE="$JOB_DIR/cancelled"
EXIT_FILE="$JOB_DIR/exit_code"
mkdir -p -- "$JOB_DIR"
printf 'cancelled\n' > "$CANCEL_FILE"
pid=""
if [ -f "$PID_FILE" ]; then
  pid=$(head -n 1 "$PID_FILE" 2>/dev/null || true)
fi
if [[ "$pid" =~ ^[0-9]+$ ]]; then
  pkill -TERM -P "$pid" 2>/dev/null || true
  kill -TERM -- "-$pid" 2>/dev/null || true
  kill -TERM "$pid" 2>/dev/null || true
  i=0
  while [ "$i" -lt 10 ]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.2
    i=$((i + 1))
  done
  if kill -0 "$pid" 2>/dev/null; then
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL -- "-$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  fi
fi
if [ ! -f "$EXIT_FILE" ]; then
  printf '143\n' > "$EXIT_FILE"
fi
"""

_CLEANUP_SCRIPT_TEMPLATE = r"""set -u
JOB_DIR=__JOB_DIR__
rm -rf -- "$JOB_DIR"
"""


def _render_script(template: str, job_dir_expr: str) -> str:
    return template.replace("__JOB_DIR__", job_dir_expr)


def _parse_status_output(stdout: str) -> RemoteJobStatus:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise SSHRemoteError("ssh status returned no output")
    line = lines[-1]
    parts = line.split()
    if len(parts) < 3:
        raise SSHRemoteError(f"malformed ssh status output: {line!r}")
    state = parts[0]
    if state not in JOB_STATES:
        raise SSHRemoteError(f"unexpected remote job state: {state!r}")

    exit_code: int | None = None
    if parts[1] != "-":
        try:
            exit_code = int(parts[1])
        except ValueError as exc:
            raise SSHRemoteError(f"invalid remote exit code: {parts[1]!r}") from exc

    heartbeat_at: float | None = None
    if parts[2] != "-":
        try:
            heartbeat_at = float(parts[2])
        except ValueError as exc:
            raise SSHRemoteError(f"invalid remote heartbeat: {parts[2]!r}") from exc

    return RemoteJobStatus(state=state, exit_code=exit_code, heartbeat_at=heartbeat_at)


class SSHRemoteBackend:
    """Detached-job backend driven through the local ``ssh`` binary."""

    def __init__(
        self,
        host: str,
        *,
        user: str | None = None,
        port: int = 22,
        remote_dir: str = "~/.struaxis/jobs",
        identity_file: str | None = None,
        ssh_bin: str = "ssh",
        transport: SSHCommandTransport | None = None,
        command_timeout: float | None = 30.0,
        heartbeat_interval: int = 5,
    ) -> None:
        self.host = _validate_host(host)
        self.user = _validate_user(user)
        self.port = _validate_port(port)
        if not isinstance(remote_dir, str) or not remote_dir.strip() or "\x00" in remote_dir:
            raise ValueError("remote_dir must be a non-empty string")
        self.remote_dir = remote_dir
        if identity_file is not None and (
            not isinstance(identity_file, str) or not identity_file or "\x00" in identity_file
        ):
            raise ValueError("identity_file must be a non-empty path")
        self.identity_file = identity_file
        if not isinstance(ssh_bin, str) or not ssh_bin.strip():
            raise ValueError("ssh_bin must be a non-empty string")
        self.ssh_bin = ssh_bin
        self.command_timeout = _validate_optional_positive(command_timeout, "command_timeout")
        if isinstance(heartbeat_interval, bool) or not isinstance(heartbeat_interval, int) or heartbeat_interval < 1:
            raise ValueError(f"heartbeat_interval must be an integer >= 1, got {heartbeat_interval!r}")
        self.heartbeat_interval = heartbeat_interval
        self.transport: SSHCommandTransport = transport if transport is not None else LocalSubprocessTransport()

    def _ssh_argv(self) -> list[str]:
        connect_timeout = (
            30 if self.command_timeout is None else max(1, math.ceil(self.command_timeout))
        )
        argv = [
            self.ssh_bin,
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ConnectTimeout={connect_timeout}",
        ]
        if self.identity_file is not None:
            argv.extend(["-i", self.identity_file])
        if self.port != 22:
            argv.extend(["-p", str(self.port)])
        target = f"{self.user}@{self.host}" if self.user else self.host
        argv.extend([target, "bash", "-s"])
        return argv

    def _job_dir_expr(self, job_id: str) -> str:
        """Build a shell-safe expression that expands ``~`` and quotes every component."""
        base = self.remote_dir
        if base != "/":
            base = base.rstrip("/") or "/"
        if base == "~":
            prefix = '"$HOME"'
            rest = ""
        elif base.startswith("~/"):
            prefix = '"$HOME"'
            rest = base[2:]
        else:
            prefix = shlex.quote(base)
            rest = ""
        expr = prefix
        for part in rest.split("/"):
            if part and part != ".":
                expr += "/" + shlex.quote(part)
        if expr.endswith("/"):
            return expr + shlex.quote(job_id)
        return expr + "/" + shlex.quote(job_id)

    def _run_script(self, script: str, *, action: str) -> subprocess.CompletedProcess[str]:
        completed = self.transport.run(
            self._ssh_argv(),
            input_text=script,
            timeout=self.command_timeout,
        )
        if completed.returncode != 0:
            stderr = redact_text((completed.stderr or "").strip())
            if len(stderr) > _MAX_ERROR_CHARS:
                stderr = stderr[:_MAX_ERROR_CHARS] + "..."
            detail = f": {stderr}" if stderr else ""
            raise SSHRemoteError(
                f"ssh remote {action} failed with exit code {completed.returncode}{detail}"
            )
        return completed

    def start(self, job_id: str, command: str) -> None:
        job_id = _check_job_id(job_id)
        command = _check_command(command)
        wrapper = _WRAPPER_TEMPLATE.replace("__HEARTBEAT_INTERVAL__", str(self.heartbeat_interval))
        script = _render_script(_START_SCRIPT_TEMPLATE, self._job_dir_expr(job_id))
        script = script.replace("__COMMAND__", shlex.quote(command))
        script = script.replace("__WRAPPER__", wrapper)
        self._run_script(script, action="start")

    def status(self, job_id: str) -> RemoteJobStatus:
        job_id = _check_job_id(job_id)
        script = _render_script(_STATUS_SCRIPT_TEMPLATE, self._job_dir_expr(job_id))
        completed = self._run_script(script, action="status")
        return _parse_status_output(completed.stdout or "")

    def logs(self, job_id: str, offset: int = 0) -> tuple[str, int]:
        job_id = _check_job_id(job_id)
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset must be an integer >= 0, got {offset!r}")
        script = _render_script(_LOGS_SCRIPT_TEMPLATE, self._job_dir_expr(job_id))
        script = script.replace("__OFFSET__", str(offset))
        completed = self._run_script(script, action="logs")
        chunk = completed.stdout or ""
        return chunk, offset + len(chunk.encode("utf-8"))

    def cancel(self, job_id: str) -> None:
        job_id = _check_job_id(job_id)
        script = _render_script(_CANCEL_SCRIPT_TEMPLATE, self._job_dir_expr(job_id))
        self._run_script(script, action="cancel")

    def cleanup(self, job_id: str) -> None:
        job_id = _check_job_id(job_id)
        script = _render_script(_CLEANUP_SCRIPT_TEMPLATE, self._job_dir_expr(job_id))
        self._run_script(script, action="cleanup")


class RemoteJobRunner:
    """Poll a :class:`JobBackend` until a job finishes, times out, or is cancelled.

    Outcome states in :class:`RemoteJobResult`:

    - ``succeeded``: backend reported success (missing exit code defaults to 0).
    - ``failed``: backend reported failure, or the heartbeat was lost
      (``heartbeat_lost=True``, exit code is ``None``).
    - ``unknown``: backend could not report a state for the job.
    - ``cancelled``: overall timeout elapsed (``timed_out=True``) or
      ``should_cancel`` returned true (``cancelled=True``).

    Heartbeat timestamps come from the remote clock, so only changes in the
    reported value reset the timeout; elapsed heartbeat time is measured with
    ``wall_clock``. Overall timeout and duration are measured with ``clock``.
    """

    def __init__(
        self,
        backend: JobBackend,
        *,
        poll_interval: float = 5.0,
        timeout: float | None = None,
        heartbeat_timeout: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.backend = backend
        self.poll_interval = _validate_positive(poll_interval, "poll_interval")
        self.timeout = _validate_optional_positive(timeout, "timeout")
        self.heartbeat_timeout = _validate_optional_positive(heartbeat_timeout, "heartbeat_timeout")
        self.clock = clock
        self.wall_clock = wall_clock
        self.sleep = sleep

    def run(
        self,
        command: str,
        *,
        job_id: str | None = None,
        timeout: float | None = None,
        poll_interval: float | None = None,
        heartbeat_timeout: float | None = None,
        on_log: Callable[[str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        cleanup: bool = True,
    ) -> RemoteJobResult:
        """Start ``command`` remotely and poll it until terminal.

        Per-call ``timeout``, ``poll_interval`` and ``heartbeat_timeout`` override
        the runner defaults when not ``None`` and must be positive. Non-empty
        log chunks are streamed to ``on_log`` and accumulated in ``output``.
        Cleanup runs in ``finally`` when requested; a cleanup error is only
        raised if no earlier backend error is already propagating.
        """
        command = _check_command(command)
        effective_timeout = (
            self.timeout if timeout is None else _validate_positive(timeout, "timeout")
        )
        effective_poll = (
            self.poll_interval
            if poll_interval is None
            else _validate_positive(poll_interval, "poll_interval")
        )
        effective_heartbeat = (
            self.heartbeat_timeout
            if heartbeat_timeout is None
            else _validate_positive(heartbeat_timeout, "heartbeat_timeout")
        )
        if job_id is None:
            job_id = uuid.uuid4().hex
        elif not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")

        started = self.clock()
        offset = 0
        output_parts: list[str] = []
        state: str | None = None
        exit_code: int | None = None
        timed_out = False
        cancelled = False
        heartbeat_lost = False

        def drain_logs() -> None:
            nonlocal offset
            chunk, new_offset = self.backend.logs(job_id, offset)
            offset = new_offset
            if chunk:
                output_parts.append(chunk)
                if on_log is not None:
                    on_log(chunk)

        primary_exc: BaseException | None = None
        try:
            self.backend.start(job_id, command)
            last_heartbeat_seen = self.wall_clock()
            last_heartbeat_value: float | None = None
            deadline = started + effective_timeout if effective_timeout is not None else None

            while True:
                drain_logs()

                if should_cancel is not None and should_cancel():
                    cancelled = True
                    state = "cancelled"
                    self.backend.cancel(job_id)
                    break

                status = self.backend.status(job_id)
                heartbeat_at = status.heartbeat_at
                if heartbeat_at is not None and heartbeat_at != last_heartbeat_value:
                    last_heartbeat_value = heartbeat_at
                    last_heartbeat_seen = self.wall_clock()

                if status.state == "succeeded":
                    state = "succeeded"
                    exit_code = 0 if status.exit_code is None else status.exit_code
                    break
                if status.state == "failed":
                    state = "failed"
                    exit_code = status.exit_code
                    break
                if status.state == "unknown":
                    state = "unknown"
                    exit_code = status.exit_code
                    break
                if status.state != "running":
                    state = "unknown"
                    exit_code = status.exit_code
                    break

                if (
                    effective_heartbeat is not None
                    and (self.wall_clock() - last_heartbeat_seen) > effective_heartbeat
                ):
                    heartbeat_lost = True
                    state = "failed"
                    self.backend.cancel(job_id)
                    break

                now = self.clock()
                if deadline is not None and now >= deadline:
                    timed_out = True
                    state = "cancelled"
                    self.backend.cancel(job_id)
                    break

                wait = effective_poll
                if deadline is not None:
                    wait = min(wait, deadline - now)
                if wait > 0:
                    self.sleep(wait)

            drain_logs()
            duration_s = max(0.0, self.clock() - started)
            return RemoteJobResult(
                job_id=job_id,
                state=state if state is not None else "unknown",
                exit_code=exit_code,
                output="".join(output_parts),
                duration_s=duration_s,
                timed_out=timed_out,
                cancelled=cancelled,
                heartbeat_lost=heartbeat_lost,
            )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            if cleanup:
                try:
                    self.backend.cleanup(job_id)
                except Exception:
                    if primary_exc is None:
                        raise
                    logger.warning("remote job cleanup failed for %s", job_id, exc_info=True)
