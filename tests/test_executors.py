"""Tests for bounded executor pools and the generic SSH remote job runner."""

from __future__ import annotations

import asyncio
import re
import shlex
import subprocess
import sys
import threading
from collections.abc import Sequence
from typing import Any

import pytest

from struaxis.adapters.executors import (
    AsyncPool,
    JobBackend,
    LocalSubprocessTransport,
    RemoteJobResult,
    RemoteJobRunner,
    RemoteJobStatus,
    SSHCommandTransport,
    SSHRemoteBackend,
    SSHRemoteError,
    ThreadPool,
    run_async_batch,
    run_thread_pool,
)

# ---------------------------------------------------------------------------
# ThreadPool / run_thread_pool
# ---------------------------------------------------------------------------


def test_thread_pool_preserves_order_and_bounds_workers():
    lock = threading.Lock()
    active = 0
    peak = 0
    barrier = threading.Barrier(2, timeout=2)

    def work(x: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait()
        with lock:
            active -= 1
        return x * 2

    with ThreadPool(max_workers=2) as pool:
        assert pool.map(work, range(6)) == [0, 2, 4, 6, 8, 10]
    assert peak == 2


def test_thread_pool_propagates_exceptions_and_remains_usable():
    def work(x: int) -> int:
        if x == 2:
            raise ValueError(f"bad {x}")
        return x

    pool = ThreadPool(max_workers=2)
    try:
        with pytest.raises(ValueError, match="bad 2"):
            pool.map(work, [0, 1, 2, 3])
        assert pool.map(lambda x: x + 1, [1, 2]) == [2, 3]
    finally:
        pool.shutdown()


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_thread_pool_validates_max_workers(value):
    with pytest.raises(ValueError):
        ThreadPool(max_workers=value)


def test_run_thread_pool_convenience_and_validation():
    assert run_thread_pool(lambda x: x * 3, [1, 2, 3], max_workers=2) == [3, 6, 9]
    assert run_thread_pool(lambda x: x, []) == []
    with pytest.raises(ValueError):
        run_thread_pool(lambda x: x, [], max_workers=0)


# ---------------------------------------------------------------------------
# AsyncPool / run_async_batch
# ---------------------------------------------------------------------------


def test_async_pool_preserves_order_and_bounds_concurrency():
    async def scenario():
        active = 0
        peak = 0
        lock = asyncio.Lock()

        async def work(x: int) -> int:
            nonlocal active, peak
            async with lock:
                active += 1
                peak = max(peak, active)
            await asyncio.sleep(0.01)
            async with lock:
                active -= 1
            return x * 10

        results = await AsyncPool(concurrency=3).map(work, range(10))
        assert results == [x * 10 for x in range(10)]
        assert peak == 3

    asyncio.run(scenario())


def test_async_pool_supports_sync_and_awaitable_returning_callables():
    async def async_double(x: int) -> int:
        await asyncio.sleep(0)
        return x * 2

    def sync_returns_coroutine(x: int) -> Any:
        return async_double(x)

    async def scenario():
        pool = AsyncPool(concurrency=2)
        assert await pool.map(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
        assert await pool.map(sync_returns_coroutine, [1, 2, 3]) == [2, 4, 6]
        assert await pool.map(async_double, [4, 5]) == [8, 10]
        assert await pool.map(async_double, []) == []
        # A pool is reusable across map calls.
        assert await pool.map(lambda x: -x, [1, 2]) == [-1, -2]
        assert await AsyncPool(4).map(lambda x: x * x, []) == []

    asyncio.run(scenario())


def test_async_pool_return_exceptions_true_keeps_positions():
    async def work(x: int) -> int:
        if x == 2:
            raise RuntimeError("boom-2")
        await asyncio.sleep(0.001)
        return x

    async def scenario():
        results = await AsyncPool(concurrency=2).map(work, [0, 1, 2, 3], return_exceptions=True)
        assert results[0] == 0
        assert results[1] == 1
        assert isinstance(results[2], RuntimeError)
        assert str(results[2]) == "boom-2"
        assert results[3] == 3

    asyncio.run(scenario())


def test_async_pool_raises_and_cancels_pending_tasks_cleanly():
    async def scenario():
        started: list[int] = []
        cancelled: list[int] = []

        async def work(x: int) -> int:
            started.append(x)
            if x == 1:
                while len(started) < 3:
                    await asyncio.sleep(0)
                raise ValueError("boom")
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.append(x)
                raise
            return x

        with pytest.raises(ValueError, match="boom"):
            await AsyncPool(concurrency=3).map(work, [0, 1, 2, 3])

        assert sorted(started) == [0, 1, 2]
        assert sorted(cancelled) == [0, 2]
        current = asyncio.current_task()
        lingering = [task for task in asyncio.all_tasks() if task is not current and not task.done()]
        assert lingering == []

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_async_pool_validates_concurrency(value):
    with pytest.raises(ValueError):
        AsyncPool(concurrency=value)


def test_run_async_batch_convenience_and_validation():
    async def async_double(x: int) -> int:
        await asyncio.sleep(0)
        return x * 2

    async def async_fail(x: int) -> int:
        if x == 2:
            raise LookupError("missing")
        return x

    async def scenario():
        assert await run_async_batch(async_double, [1, 2, 3], concurrency=2) == [2, 4, 6]
        results = await run_async_batch(async_fail, [1, 2, 3], concurrency=2, return_exceptions=True)
        assert results[0] == 1
        assert isinstance(results[1], LookupError)
        assert results[2] == 3
        with pytest.raises(ValueError):
            await run_async_batch(async_double, [1], concurrency=0)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# SSH transport and backend scripts
# ---------------------------------------------------------------------------


class RecordingTransport:
    def __init__(self, responses: Sequence[subprocess.CompletedProcess[str] | BaseException] = ()) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append({"argv": list(argv), "input_text": input_text, "timeout": timeout})
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response
        return subprocess.CompletedProcess(list(argv), 0, stdout="", stderr="")


def _completed(
    stdout: str = "",
    *,
    returncode: int = 0,
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


def test_ssh_start_builds_argv_and_safe_script():
    transport = RecordingTransport()
    backend = SSHRemoteBackend(
        "gpu.example.com",
        user="alice",
        port=2222,
        remote_dir="/srv/struaxis jobs",
        identity_file="/keys/id_ed25519",
        transport=transport,
        command_timeout=12.0,
        heartbeat_interval=7,
    )
    command = "echo 'hi' && echo $HOME; python train.py --flag \"x y\""
    backend.start("job-1", command)

    assert len(transport.calls) == 1
    call = transport.calls[0]
    argv = call["argv"]
    assert argv[0] == "ssh"
    assert "BatchMode=yes" in argv
    assert "StrictHostKeyChecking=accept-new" in argv
    assert "ConnectTimeout=12" in argv
    assert "-p" in argv
    assert argv[argv.index("-p") : argv.index("-p") + 2] == ["-p", "2222"]
    assert argv[argv.index("-i") : argv.index("-i") + 2] == ["-i", "/keys/id_ed25519"]
    assert "alice@gpu.example.com" in argv
    assert argv[-2:] == ["bash", "-s"]
    assert call["timeout"] == 12.0

    script = call["input_text"]
    assert script is not None
    assert "job-1" in script
    assert shlex.quote(command) in script
    assert shlex.quote("/srv/struaxis jobs") in script
    assert "heartbeat" in script
    assert "exit_code" in script
    assert "job.log" in script
    assert "nohup setsid bash" in script
    assert "sleep 7" in script
    assert "mkdir -p" in script
    assert "run.sh" in script
    assert "wrapper.sh" in script


def test_ssh_default_argv_and_tilde_remote_dir():
    transport = RecordingTransport()
    backend = SSHRemoteBackend("gpu1", transport=transport)
    assert isinstance(backend.transport, RecordingTransport)
    backend.start("abc123", "echo ok")

    call = transport.calls[0]
    argv = call["argv"]
    assert argv[0] == "ssh"
    assert "-p" not in argv
    assert "-i" not in argv
    assert "gpu1" in argv
    assert argv[-2:] == ["bash", "-s"]
    assert call["timeout"] == 30.0

    script = call["input_text"]
    assert script is not None
    assert '"$HOME"/.struaxis/jobs/abc123' in script
    assert "'~" not in script
    assert "sleep 5" in script


def test_ssh_backend_uses_local_subprocess_transport_by_default():
    backend = SSHRemoteBackend("gpu1")
    assert isinstance(backend.transport, LocalSubprocessTransport)
    assert isinstance(backend, JobBackend)
    assert isinstance(LocalSubprocessTransport(), SSHCommandTransport)


def test_local_subprocess_transport_runs_with_stdin_and_captures_output():
    transport = LocalSubprocessTransport()
    proc = transport.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write(sys.stdin.read().upper()); sys.stderr.write('note')",
        ],
        input_text="hello",
        timeout=10.0,
    )
    assert proc.returncode == 0
    assert proc.stdout == "HELLO"
    assert proc.stderr == "note"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": ""},
        {"host": "   "},
        {"host": "host", "port": 0},
        {"host": "host", "port": 65536},
        {"host": "host", "port": True},
        {"host": "host", "remote_dir": ""},
        {"host": "host", "heartbeat_interval": 0},
        {"host": "host", "command_timeout": 0},
        {"host": "host", "user": " "},
    ],
)
def test_ssh_backend_validates_configuration(kwargs):
    with pytest.raises(ValueError):
        SSHRemoteBackend(transport=RecordingTransport(), **kwargs)


@pytest.mark.parametrize(
    "bad_id",
    ["", ".", "..", "a/b", "a\\b", "../escape", "a b", "job;rm -rf /", "$(id)", "a\nb", "a`b`"],
)
def test_ssh_backend_rejects_invalid_job_ids_before_transport(bad_id):
    transport = RecordingTransport()
    backend = SSHRemoteBackend("host", transport=transport)
    calls = (
        lambda: backend.start(bad_id, "echo hi"),
        lambda: backend.status(bad_id),
        lambda: backend.logs(bad_id, 0),
        lambda: backend.cancel(bad_id),
        lambda: backend.cleanup(bad_id),
    )
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert transport.calls == []


def test_ssh_backend_accepts_safe_job_id_characters():
    transport = RecordingTransport()
    backend = SSHRemoteBackend("host", transport=transport)
    backend.start("Job_1.2-a", "echo ok")
    assert len(transport.calls) == 1
    assert "Job_1.2-a" in (transport.calls[0]["input_text"] or "")


def test_ssh_backend_validates_command_and_log_offset():
    transport = RecordingTransport()
    backend = SSHRemoteBackend("host", transport=transport)
    with pytest.raises(ValueError):
        backend.start("job-1", "   ")
    with pytest.raises(ValueError):
        backend.start("job-1", "echo hi\x00")
    with pytest.raises(ValueError):
        backend.logs("job-1", -1)
    with pytest.raises(ValueError):
        backend.logs("job-1", True)
    assert transport.calls == []


def test_remote_job_dataclasses_and_status_validation():
    status = RemoteJobStatus("running")
    assert status.exit_code is None
    assert status.heartbeat_at is None
    assert RemoteJobStatus("succeeded", exit_code=0, heartbeat_at=1.5) == RemoteJobStatus("succeeded", 0, 1.5)
    with pytest.raises(ValueError):
        RemoteJobStatus("cancelled")
    with pytest.raises(ValueError):
        RemoteJobStatus("bogus")

    result = RemoteJobResult(job_id="j", state="succeeded", exit_code=0, output="ok", duration_s=1.25)
    assert result.timed_out is False
    assert result.cancelled is False
    assert result.heartbeat_lost is False


def test_ssh_status_parses_states_exit_code_and_heartbeat():
    transport = RecordingTransport(
        [
            _completed("running - 1700000000.5\n"),
            _completed("succeeded 0 1700000001\n"),
            _completed("failed 3 1700000002\n"),
            _completed("unknown - -\n"),
        ]
    )
    backend = SSHRemoteBackend("host", transport=transport)
    assert backend.status("job-1") == RemoteJobStatus("running", None, 1700000000.5)
    assert backend.status("job-1") == RemoteJobStatus("succeeded", 0, 1700000001.0)
    assert backend.status("job-1") == RemoteJobStatus("failed", 3, 1700000002.0)
    assert backend.status("job-1") == RemoteJobStatus("unknown", None, None)

    script = transport.calls[0]["input_text"]
    assert script is not None
    assert "job-1" in script
    assert "exit_code" in script
    assert "heartbeat" in script
    assert "kill -0" in script


@pytest.mark.parametrize(
    "stdout",
    ["", "\n", "bogus 0 100\n", "succeeded abc 100\n", "succeeded 0 not-a-time\n"],
)
def test_ssh_status_rejects_malformed_output(stdout):
    transport = RecordingTransport([_completed(stdout)])
    backend = SSHRemoteBackend("host", transport=transport)
    with pytest.raises(SSHRemoteError):
        backend.status("job-1")


def test_ssh_nonzero_exit_raises_redacted_error():
    transport = RecordingTransport(
        [_completed("", returncode=255, stderr="Permission denied token=supersecret\n")]
    )
    backend = SSHRemoteBackend("host", transport=transport)
    with pytest.raises(SSHRemoteError) as excinfo:
        backend.status("job-1")
    message = str(excinfo.value)
    assert "Permission denied" in message
    assert "supersecret" not in message
    assert "[REDACTED]" in message


def test_ssh_logs_tail_script_and_byte_offsets():
    transport = RecordingTransport(
        [
            _completed("  hello\n"),
            _completed("café"),
            _completed(""),
        ]
    )
    backend = SSHRemoteBackend("host", transport=transport)
    chunk1, offset1 = backend.logs("job-1", 0)
    assert chunk1 == "  hello\n"
    assert offset1 == len(b"  hello\n")
    chunk2, offset2 = backend.logs("job-1", offset1)
    assert chunk2 == "café"
    assert offset2 == offset1 + len("café".encode())
    chunk3, offset3 = backend.logs("job-1", offset2)
    assert chunk3 == ""
    assert offset3 == offset2

    first_script = transport.calls[0]["input_text"]
    second_script = transport.calls[1]["input_text"]
    assert first_script is not None
    assert second_script is not None
    assert "OFFSET=0" in first_script
    assert "tail -c +" in first_script
    assert "OFFSET + 1" in first_script
    assert "job.log" in first_script
    assert f"OFFSET={offset1}" in second_script


def test_ssh_cancel_and_cleanup_scripts():
    transport = RecordingTransport()
    backend = SSHRemoteBackend("host", remote_dir="/tmp/jobs", transport=transport)
    backend.cancel("job-1")
    backend.cleanup("job-1")
    cancel_script = transport.calls[0]["input_text"]
    cleanup_script = transport.calls[1]["input_text"]
    assert cancel_script is not None
    assert cleanup_script is not None
    assert "job-1" in cancel_script
    assert "cancelled" in cancel_script
    assert "pkill -TERM -P" in cancel_script
    assert "kill -TERM" in cancel_script
    assert "kill -KILL" in cancel_script
    assert "143" in cancel_script
    assert "exit_code" in cancel_script
    assert 'rm -rf -- "$JOB_DIR"' in cleanup_script
    assert "/tmp/jobs/job-1" in cleanup_script


def test_ssh_quotes_untrusted_remote_dir():
    transport = RecordingTransport()
    remote_dir = "/tmp/jobs; touch /tmp/pwned"
    backend = SSHRemoteBackend("host", remote_dir=remote_dir, transport=transport)
    backend.cleanup("job-1")
    script = transport.calls[0]["input_text"]
    assert script is not None
    assert shlex.quote(remote_dir) in script
    assert f"JOB_DIR={remote_dir}" not in script
    assert "JOB_DIR=" + shlex.quote(remote_dir) in script


# ---------------------------------------------------------------------------
# RemoteJobRunner
# ---------------------------------------------------------------------------


class FakeBackend:
    def __init__(
        self,
        *,
        statuses: Sequence[RemoteJobStatus] = (),
        log_chunks: Sequence[str] = (),
    ) -> None:
        self._statuses = list(statuses)
        self._log_chunks = list(log_chunks)
        self._last_status = RemoteJobStatus("running")
        self.started: list[tuple[str, str]] = []
        self.status_calls: list[str] = []
        self.log_calls: list[tuple[str, int]] = []
        self.cancelled: list[str] = []
        self.cleaned: list[str] = []
        self.cleanup_attempts: list[str] = []
        self.errors: dict[str, BaseException] = {}

    def start(self, job_id: str, command: str) -> None:
        if "start" in self.errors:
            raise self.errors["start"]
        self.started.append((job_id, command))

    def status(self, job_id: str) -> RemoteJobStatus:
        if "status" in self.errors:
            raise self.errors["status"]
        self.status_calls.append(job_id)
        if self._statuses:
            self._last_status = self._statuses.pop(0)
        return self._last_status

    def logs(self, job_id: str, offset: int = 0) -> tuple[str, int]:
        if "logs" in self.errors:
            raise self.errors["logs"]
        self.log_calls.append((job_id, offset))
        if self._log_chunks:
            chunk = self._log_chunks.pop(0)
            return chunk, offset + len(chunk.encode("utf-8"))
        return "", offset

    def cancel(self, job_id: str) -> None:
        if "cancel" in self.errors:
            raise self.errors["cancel"]
        self.cancelled.append(job_id)

    def cleanup(self, job_id: str) -> None:
        self.cleanup_attempts.append(job_id)
        if "cleanup" in self.errors:
            raise self.errors["cleanup"]
        self.cleaned.append(job_id)


class FakeClock:
    def __init__(self, start: float = 1000.0, wall_start: float = 1_700_000_000.0) -> None:
        self.now = start
        self.wall = wall_start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def wall_time(self) -> float:
        return self.wall

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        self.wall += seconds

    def runner(self, backend: FakeBackend, **kwargs: Any) -> RemoteJobRunner:
        return RemoteJobRunner(
            backend,
            clock=self.monotonic,
            wall_clock=self.wall_time,
            sleep=self.sleep,
            **kwargs,
        )


def test_runner_success_streams_logs_and_cleans_up():
    backend = FakeBackend(
        statuses=[
            RemoteJobStatus("running", heartbeat_at=1_700_000_005.0),
            RemoteJobStatus("succeeded", exit_code=0, heartbeat_at=1_700_000_010.0),
        ],
        log_chunks=["a", "b", "c"],
    )
    clock = FakeClock()
    streamed: list[str] = []
    runner = clock.runner(backend, poll_interval=5.0)
    result = runner.run("python train.py", job_id="job-ok", on_log=streamed.append)

    assert result == RemoteJobResult(
        job_id="job-ok",
        state="succeeded",
        exit_code=0,
        output="abc",
        duration_s=5.0,
        timed_out=False,
        cancelled=False,
        heartbeat_lost=False,
    )
    assert streamed == ["a", "b", "c"]
    assert backend.started == [("job-ok", "python train.py")]
    assert backend.log_calls == [("job-ok", 0), ("job-ok", 1), ("job-ok", 2)]
    assert backend.status_calls == ["job-ok", "job-ok"]
    assert backend.cancelled == []
    assert backend.cleaned == ["job-ok"]
    assert backend.cleanup_attempts == ["job-ok"]
    assert clock.sleeps == [5.0]


def test_runner_succeeded_defaults_missing_exit_code_to_zero():
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded")])
    result = FakeClock().runner(backend).run("job", job_id="j")
    assert result.state == "succeeded"
    assert result.exit_code == 0


def test_runner_failure_reports_exit_code():
    backend = FakeBackend(
        statuses=[RemoteJobStatus("failed", exit_code=137, heartbeat_at=1_700_000_000.0)],
        log_chunks=["partial\n"],
    )
    clock = FakeClock()
    result = clock.runner(backend).run("false", job_id="job-fail")

    assert result.state == "failed"
    assert result.exit_code == 137
    assert result.output == "partial\n"
    assert result.timed_out is False
    assert result.cancelled is False
    assert result.heartbeat_lost is False
    assert result.duration_s == 0.0
    assert backend.cancelled == []
    assert backend.cleaned == ["job-fail"]


def test_runner_unknown_state_returns_unknown():
    backend = FakeBackend(statuses=[RemoteJobStatus("unknown")])
    clock = FakeClock()
    result = clock.runner(backend).run("cmd", job_id="job-unknown")

    assert result.state == "unknown"
    assert result.exit_code is None
    assert result.timed_out is False
    assert result.cancelled is False
    assert result.heartbeat_lost is False
    assert backend.cancelled == []
    assert backend.cleaned == ["job-unknown"]


def test_runner_timeout_cancels_job_and_caps_sleeps():
    backend = FakeBackend(log_chunks=["partial"])
    clock = FakeClock()
    runner = clock.runner(backend, poll_interval=5.0, timeout=12.0)
    result = runner.run("sleep 100", job_id="job-timeout")

    assert result.state == "cancelled"
    assert result.timed_out is True
    assert result.cancelled is False
    assert result.heartbeat_lost is False
    assert result.exit_code is None
    assert result.output == "partial"
    assert result.duration_s == 12.0
    assert clock.sleeps == [5.0, 5.0, 2.0]
    assert backend.cancelled == ["job-timeout"]
    assert backend.cleaned == ["job-timeout"]
    assert len(backend.status_calls) == 4


def test_runner_per_run_overrides_poll_interval_and_timeout():
    backend = FakeBackend()
    clock = FakeClock()
    runner = clock.runner(backend, poll_interval=5.0, timeout=100.0)
    result = runner.run("cmd", job_id="job-override", poll_interval=1.0, timeout=3.0)

    assert result.timed_out is True
    assert result.state == "cancelled"
    assert clock.sleeps == [1.0, 1.0, 1.0]
    assert backend.cancelled == ["job-override"]
    assert backend.cleaned == ["job-override"]


def test_runner_should_cancel_cancels_job():
    backend = FakeBackend()
    clock = FakeClock()
    calls = {"n": 0}

    def should_cancel() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    result = clock.runner(backend, poll_interval=5.0).run(
        "cmd", job_id="job-cancel", should_cancel=should_cancel
    )

    assert result.state == "cancelled"
    assert result.cancelled is True
    assert result.timed_out is False
    assert result.heartbeat_lost is False
    assert result.exit_code is None
    assert result.duration_s == 5.0
    assert clock.sleeps == [5.0]
    assert len(backend.status_calls) == 1
    assert backend.cancelled == ["job-cancel"]
    assert backend.cleaned == ["job-cancel"]


def test_runner_heartbeat_loss_cancels_and_fails():
    backend = FakeBackend(statuses=[RemoteJobStatus("running", heartbeat_at=1_700_000_000.0)])
    clock = FakeClock()
    runner = clock.runner(backend, poll_interval=5.0, heartbeat_timeout=15.0)
    result = runner.run("long-job", job_id="job-hb")

    assert result.state == "failed"
    assert result.heartbeat_lost is True
    assert result.cancelled is False
    assert result.timed_out is False
    assert result.exit_code is None
    assert clock.sleeps == [5.0, 5.0, 5.0, 5.0]
    assert result.duration_s == 20.0
    assert backend.cancelled == ["job-hb"]
    assert backend.cleaned == ["job-hb"]


def test_runner_heartbeat_refresh_prevents_false_loss():
    backend = FakeBackend(
        statuses=[
            RemoteJobStatus("running", heartbeat_at=100.0),
            RemoteJobStatus("running", heartbeat_at=100.0),
            RemoteJobStatus("running", heartbeat_at=105.0),
            RemoteJobStatus("running", heartbeat_at=105.0),
            RemoteJobStatus("succeeded", exit_code=0, heartbeat_at=110.0),
        ]
    )
    clock = FakeClock(wall_start=100.0)
    result = clock.runner(backend, poll_interval=5.0, heartbeat_timeout=12.0).run(
        "job", job_id="job-refresh"
    )

    assert result.state == "succeeded"
    assert result.heartbeat_lost is False
    assert result.duration_s == 20.0
    assert backend.cancelled == []
    assert backend.cleaned == ["job-refresh"]


def test_runner_heartbeat_timeout_applies_without_any_heartbeat():
    backend = FakeBackend()
    clock = FakeClock()
    result = clock.runner(backend, poll_interval=5.0, heartbeat_timeout=12.0).run(
        "job", job_id="job-nohb"
    )

    assert result.state == "failed"
    assert result.heartbeat_lost is True
    assert clock.sleeps == [5.0, 5.0, 5.0]
    assert backend.cancelled == ["job-nohb"]
    assert backend.cleaned == ["job-nohb"]


@pytest.mark.parametrize("method", ["start", "logs", "status"])
def test_runner_cleans_up_on_backend_error(method):
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded", exit_code=0)])
    backend.errors[method] = RuntimeError(f"{method} exploded")
    clock = FakeClock()

    with pytest.raises(RuntimeError, match=f"{method} exploded"):
        clock.runner(backend).run("cmd", job_id="job-err")

    assert backend.cleanup_attempts == ["job-err"]
    assert backend.cleaned == ["job-err"]


def test_runner_preserves_primary_error_when_cleanup_also_fails():
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded", exit_code=0)])
    backend.errors["status"] = RuntimeError("primary failure")
    backend.errors["cleanup"] = RuntimeError("cleanup failure")
    clock = FakeClock()

    with pytest.raises(RuntimeError, match="primary failure"):
        clock.runner(backend).run("cmd", job_id="job-err")

    assert backend.cleanup_attempts == ["job-err"]
    assert backend.cleaned == []


def test_runner_cleanup_error_propagates_after_success():
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded", exit_code=0)])
    backend.errors["cleanup"] = RuntimeError("cleanup failure")
    clock = FakeClock()

    with pytest.raises(RuntimeError, match="cleanup failure"):
        clock.runner(backend).run("cmd", job_id="job-cleanup")

    assert backend.cleanup_attempts == ["job-cleanup"]


def test_runner_can_skip_cleanup():
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded", exit_code=0)])
    clock = FakeClock()
    result = clock.runner(backend).run("cmd", job_id="job-keep", cleanup=False)

    assert result.state == "succeeded"
    assert backend.cleanup_attempts == []
    assert backend.cleaned == []


def test_runner_generates_uuid_job_id_and_supports_job_backend_protocol():
    backend = FakeBackend(statuses=[RemoteJobStatus("succeeded", exit_code=0)])
    assert isinstance(backend, JobBackend)
    clock = FakeClock()
    result = clock.runner(backend).run("cmd")

    assert re.fullmatch(r"[0-9a-f]{32}", result.job_id)
    assert backend.started == [(result.job_id, "cmd")]
    assert backend.cleaned == [result.job_id]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"poll_interval": 0.0},
        {"poll_interval": -1.0},
        {"poll_interval": True},
        {"timeout": 0.0},
        {"timeout": -5.0},
        {"heartbeat_timeout": 0.0},
        {"heartbeat_timeout": -1.0},
    ],
)
def test_remote_job_runner_validates_constructor_options(kwargs):
    with pytest.raises(ValueError):
        RemoteJobRunner(FakeBackend(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0.0},
        {"poll_interval": 0.0},
        {"heartbeat_timeout": -1.0},
        {"poll_interval": float("nan")},
    ],
)
def test_remote_job_runner_validates_run_options_before_start(kwargs):
    backend = FakeBackend()
    clock = FakeClock()
    runner = clock.runner(backend)

    with pytest.raises(ValueError):
        runner.run("cmd", job_id="job-invalid", **kwargs)

    assert backend.started == []
    assert backend.cleanup_attempts == []


def test_remote_job_runner_rejects_empty_command_before_start():
    backend = FakeBackend()
    runner = FakeClock().runner(backend)

    with pytest.raises(ValueError):
        runner.run("   ", job_id="job-empty")

    assert backend.started == []
    assert backend.cleanup_attempts == []
