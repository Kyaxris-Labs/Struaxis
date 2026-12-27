"""Dependency-free observability facade, JSONL sink and optional OpenTelemetry bridge."""

from __future__ import annotations

import builtins
import copy
import json
import sys
import threading
from enum import IntEnum
from pathlib import Path

import pytest

from struaxis.adapters.observability import (
    EventRecord,
    JsonlSink,
    MemorySink,
    MetricRecord,
    ObservabilityAdapter,
    ObservabilityConfigError,
    ObservabilityError,
    OpenTelemetryObserver,
    Sink,
    SpanHandle,
    SpanRecord,
)
from struaxis.adapters.observability import otel as otel_module
from struaxis.core.errors import AdapterUnavailableError, StruaxisError
from struaxis.redaction import REDACTED

# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


class _BadRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr failed token=supersecret")


class _FlakySink:
    def __init__(self, *, fail_flush: bool = True, fail_close: bool = True) -> None:
        self.fail_flush = fail_flush
        self.fail_close = fail_close
        self.closed = 0
        self.flush_calls = 0
        self.emit_calls = 0

    def emit(self, record: object) -> None:
        self.emit_calls += 1
        raise RuntimeError("sink failure password=supersecret")

    def flush(self) -> None:
        self.flush_calls += 1
        if self.fail_flush:
            raise OSError("flush failure token=supersecret")

    def close(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise OSError("close failure token=supersecret")


class _FakeSpan:
    def __init__(self, name: str, attributes: dict | None) -> None:
        self.name = name
        self.start_attributes = dict(attributes or {})
        self.attributes: dict = {}
        self.events: list[tuple[str, dict]] = []
        self.exceptions: list[BaseException] = []
        self.status = None
        self.ended = 0

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        self.events.append((name, dict(attributes or {})))

    def record_exception(self, exception: BaseException) -> None:
        self.exceptions.append(exception)

    def set_status(self, status: object) -> None:
        self.status = status

    def end(self) -> None:
        self.ended += 1


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_span(self, name: str, attributes: dict | None = None) -> _FakeSpan:
        span = _FakeSpan(name, attributes)
        self.spans.append(span)
        return span


class _FakeInstrument:
    def __init__(self, kind: str, name: str, unit: str) -> None:
        self.kind = kind
        self.name = name
        self.unit = unit
        self.calls: list[tuple[float, dict]] = []

    def add(self, amount: float, attributes: dict | None = None) -> None:
        self.calls.append((float(amount), dict(attributes or {})))

    def record(self, amount: float, attributes: dict | None = None) -> None:
        self.calls.append((float(amount), dict(attributes or {})))


class _FakeMeter:
    def __init__(self) -> None:
        self.counters: dict[str, _FakeInstrument] = {}
        self.histograms: dict[str, _FakeInstrument] = {}
        self.counter_creates = 0
        self.histogram_creates = 0

    def create_counter(self, name: str, unit: str = "", description: str = "") -> _FakeInstrument:
        self.counter_creates += 1
        instrument = _FakeInstrument("counter", name, unit)
        self.counters[name] = instrument
        return instrument

    def create_histogram(self, name: str, unit: str = "", description: str = "") -> _FakeInstrument:
        self.histogram_creates += 1
        instrument = _FakeInstrument("histogram", name, unit)
        self.histograms[name] = instrument
        return instrument


def _status_name(status: object) -> str:
    code = getattr(status, "status_code", None)
    name = getattr(code, "name", None)
    if isinstance(name, str):
        return name
    return {0: "UNSET", 1: "OK", 2: "ERROR"}.get(code, str(code))


# ---------------------------------------------------------------------------
# Records and sinks
# ---------------------------------------------------------------------------


def test_observability_error_hierarchy_and_public_exports():
    assert issubclass(ObservabilityError, StruaxisError)
    assert issubclass(ObservabilityConfigError, ObservabilityError)
    assert issubclass(ObservabilityConfigError, ValueError)
    assert Sink is not None
    for symbol in (
        EventRecord,
        JsonlSink,
        MemorySink,
        MetricRecord,
        ObservabilityAdapter,
        ObservabilityError,
        ObservabilityConfigError,
        OpenTelemetryObserver,
        SpanHandle,
        SpanRecord,
    ):
        assert symbol is not None


def test_record_repr_is_safe_and_never_contains_attribute_values_or_errors():
    secret = "sk-very-secret-value"
    nested = {"api_key": secret, "token": "tok-secret", "note": f"Bearer {secret}"}
    metric = MetricRecord("latency", 1.5, unit="ms", attributes=nested)
    event = EventRecord("run.started", attributes=nested)
    span = SpanRecord(
        "step",
        attributes=nested,
        status="error",
        duration_ms=2.0,
        error=f"failed password={secret}",
    )
    handle = SpanHandle(name="step", attributes={"api_key": secret})

    for value in (metric, event, span, handle):
        rendered = repr(value)
        assert secret not in rendered
        assert "tok-secret" not in rendered
        assert "password=" not in rendered
        assert "api_key" not in rendered
    assert "latency" in repr(metric)
    assert "run.started" in repr(event)
    assert "step" in repr(span)
    assert "step" in repr(handle)
    assert metric.name == "latency"
    assert metric.value == 1.5
    assert metric.unit == "ms"
    assert event.attributes == nested
    assert span.status == "error"


def test_memory_sink_collects_copies_and_close_is_idempotent():
    sink = MemorySink()
    event = EventRecord("e", {"k": 1})
    sink.emit(event)
    records = sink.records
    assert records == [event]
    records.append(EventRecord("other", {}))
    assert len(sink.records) == 1
    sink.flush()
    sink.close()
    sink.close()
    assert sink.closed is True
    with pytest.raises(ObservabilityError):
        sink.emit(event)


def test_jsonl_sink_appends_redacted_records_and_creates_parent_dirs(tmp_path):
    path = tmp_path / "nested" / "dir" / "events.jsonl"
    sink = JsonlSink(path, sensitive_keys=("email",))
    assert sink.path == path

    record_attrs = {
        "api_key": "sk-direct-secret",
        "email": "person@example.com",
        "nested": {"Authorization": "Bearer bearer-secret", "safe": "visible"},
        "note": "token=inline-secret",
        "items": [{"password": "pw-secret"}, "value=ok"],
    }
    original_attrs = copy.deepcopy(record_attrs)
    sink.emit(EventRecord("checkpoint", record_attrs))
    sink.emit(
        MetricRecord(
            "latency",
            12.5,
            unit="ms",
            attributes={"email": "metric@example.com", "custom": "visible"},
        )
    )
    sink.emit(
        SpanRecord(
            "operation",
            attributes={"token": "span-secret"},
            status="error",
            duration_ms=3.5,
            error="failed password=error-secret",
        )
    )
    sink.flush()

    assert record_attrs == original_attrs
    raw = path.read_text(encoding="utf-8")
    assert "sk-direct-secret" not in raw
    assert "person@example.com" not in raw
    assert "bearer-secret" not in raw
    assert "inline-secret" not in raw
    assert "pw-secret" not in raw
    assert "metric@example.com" not in raw
    assert "span-secret" not in raw
    assert "error-secret" not in raw
    assert REDACTED in raw

    lines = [json.loads(line) for line in raw.splitlines()]
    assert len(lines) == 3
    assert all("timestamp" in line and line["timestamp"].endswith("Z") for line in lines)

    event_line = lines[0]
    assert event_line["type"] == "event"
    assert event_line["name"] == "checkpoint"
    assert event_line["attributes"]["api_key"] == REDACTED
    assert event_line["attributes"]["email"] == REDACTED
    assert event_line["attributes"]["nested"]["Authorization"] == REDACTED
    assert event_line["attributes"]["nested"]["safe"] == "visible"
    assert event_line["attributes"]["items"][0]["password"] == REDACTED
    assert REDACTED in event_line["attributes"]["note"]

    metric_line = lines[1]
    assert metric_line["type"] == "metric"
    assert metric_line["name"] == "latency"
    assert metric_line["value"] == 12.5
    assert metric_line["unit"] == "ms"

    span_line = lines[2]
    assert span_line["type"] == "span"
    assert span_line["name"] == "operation"
    assert span_line["status"] == "error"
    assert span_line["duration_ms"] == 3.5
    assert "error-secret" not in span_line["error"]
    assert REDACTED in span_line["error"]

    # Appends across sink instances.
    second = JsonlSink(path)
    second.emit(EventRecord("second", {"ok": True}))
    lines_after = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines_after) == 4
    assert lines_after[-1]["name"] == "second"

    sink.close()
    sink.close()
    with pytest.raises(ObservabilityError):
        sink.emit(EventRecord("closed", {}))


def test_jsonl_sink_sensitive_keys_redacts_custom_attribute_keys(tmp_path):
    path = tmp_path / "out.jsonl"
    sink = JsonlSink(path, sensitive_keys=("customer_id", "internal-note"))
    sink.emit(
        EventRecord(
            "evt",
            {
                "customer_id": "cust-123",
                "nested": {"internal-note": "private", "keep": "ok"},
                "internal_note_list": ["safe", {"internal-note": "hidden"}],
            },
        )
    )
    raw = path.read_text(encoding="utf-8")
    assert "cust-123" not in raw
    assert "private" not in raw
    assert "hidden" not in raw
    payload = json.loads(raw)
    assert payload["attributes"]["customer_id"] == REDACTED
    assert payload["attributes"]["nested"]["internal-note"] == REDACTED
    assert payload["attributes"]["nested"]["keep"] == "ok"
    assert payload["attributes"]["internal_note_list"][0] == "safe"
    assert payload["attributes"]["internal_note_list"][1]["internal-note"] == REDACTED
    sink.close()


def test_jsonl_sink_validates_path_and_wraps_errors_without_secret_leaks(tmp_path, monkeypatch):
    with pytest.raises(ObservabilityConfigError):
        JsonlSink("")
    with pytest.raises(ObservabilityConfigError):
        JsonlSink("   ")
    with pytest.raises(ObservabilityConfigError):
        JsonlSink(tmp_path)
    with pytest.raises(ObservabilityConfigError):
        JsonlSink(tmp_path / "x.jsonl", sensitive_keys=("",))

    sink = JsonlSink(tmp_path / "errors" / "events.jsonl")

    def _explode(self, *args, **kwargs):
        raise OSError("open failed token=supersecret")

    monkeypatch.setattr(Path, "open", _explode)
    with pytest.raises(ObservabilityError) as excinfo:
        sink.emit(EventRecord("evt", {"safe": "value"}))
    message = str(excinfo.value)
    assert "supersecret" not in message
    assert "OSError" in message

    monkeypatch.undo()
    with pytest.raises(ObservabilityError):
        JsonlSink(tmp_path / "errors" / "events.jsonl").emit("not-a-record")  # type: ignore[arg-type]


def test_jsonl_sink_is_thread_safe(tmp_path):
    path = tmp_path / "threaded.jsonl"
    sink = JsonlSink(path)
    failures: list[BaseException] = []

    def _worker(worker_id: int) -> None:
        try:
            for index in range(10):
                sink.emit(EventRecord(f"w{worker_id}-{index}", {"worker": worker_id}))
        except BaseException as exc:  # pragma: no cover - assertion helper
            failures.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 40
    assert {line["name"] for line in lines} == {
        f"w{worker_id}-{index}" for worker_id in range(4) for index in range(10)
    }
    sink.close()


# ---------------------------------------------------------------------------
# ObservabilityAdapter
# ---------------------------------------------------------------------------


def test_adapter_emits_redacted_records_to_all_sinks_without_mutating_input():
    first = MemorySink()
    second = MemorySink()
    adapter = ObservabilityAdapter(
        [first, second],
        service_name="demo-service",
        sensitive_keys=("email",),
    )
    assert adapter.service_name == "demo-service"

    attrs = {
        "api_key": "sk-super-secret",
        "email": "person@example.com",
        "nested": {"Authorization": "Bearer bearer-secret", "safe": "ok"},
        "items": [{"password": "pw-secret"}, "token=inline-secret"],
        "object": _BadRepr(),
        "nan": float("nan"),
        "values": {2, 1},
    }
    event = adapter.emit_event("run.started", attrs)

    assert isinstance(event, EventRecord)
    assert event.name == "run.started"
    for key in ("api_key", "email", "object", "nan", "values"):
        assert key in attrs
    assert attrs["api_key"] == "sk-super-secret"
    assert "person@example.com" in str(attrs["email"])
    assert attrs["object"].__class__ is _BadRepr

    assert event.attributes["api_key"] == REDACTED
    assert event.attributes["email"] == REDACTED
    assert event.attributes["nested"] == {
        "Authorization": REDACTED,
        "safe": "ok",
    }
    assert event.attributes["items"][0]["password"] == REDACTED
    assert "inline-secret" not in event.attributes["items"][1]
    assert "token" not in event.attributes["object"]
    assert "supersecret" not in str(event.attributes["object"])
    assert event.attributes["nan"] == "nan"
    assert event.attributes["values"] == [1, 2]
    assert attrs["api_key"] != event.attributes["api_key"]
    assert attrs["nested"] == {"Authorization": "Bearer bearer-secret", "safe": "ok"}
    assert attrs["values"] == {1, 2}
    assert attrs["nan"] != attrs["nan"]

    for sink in (first, second):
        assert sink.records == [event]
        # Records are JSON serializable after sanitization.
        json.dumps(
            {
                "name": event.name,
                "attributes": event.attributes,
            },
            allow_nan=False,
        )

    metric = adapter.record_metric(
        "jobs.count",
        3,
        unit="jobs",
        attributes={"note": "token=metric-secret", "safe": 1},
    )
    assert isinstance(metric, MetricRecord)
    assert metric.value == 3.0
    assert metric.unit == "jobs"
    assert metric.attributes == {"note": "token=[REDACTED]", "safe": 1}
    assert first.records[-1] == metric
    assert second.records[-1] == metric


def test_adapter_metric_validation_rejects_bad_values_without_leaking_secrets():
    sink = MemorySink()
    adapter = ObservabilityAdapter(sink)

    for bad_value in ("1.0", True, False, float("nan"), float("inf"), float("-inf"), None, [1]):
        with pytest.raises(ObservabilityConfigError):
            adapter.record_metric("metric", bad_value)  # type: ignore[arg-type]
    for bad_name in ("", "   ", None, 123):
        with pytest.raises(ObservabilityConfigError):
            adapter.record_metric(bad_name, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        adapter.record_metric("metric", 1.0, unit=123)  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        adapter.record_metric("metric", 1.0, attributes=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        adapter.emit_event("", {"k": "v"})
    with pytest.raises(ObservabilityConfigError):
        adapter.emit_event("evt", "not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        adapter.start_span("   ", {"k": "v"})

    with pytest.raises(ObservabilityConfigError) as excinfo:
        adapter.record_metric("metric", "token=supersecret")  # type: ignore[arg-type]
    assert "supersecret" not in str(excinfo.value)
    assert sink.records == []
    assert adapter.error_count == 0


def test_adapter_span_lifecycle_context_manager_and_idempotent_finish():
    sink = MemorySink()
    adapter = ObservabilityAdapter(sink, sensitive_keys=("email",))

    handle = adapter.start_span("work", {"api_key": "sk-start", "email": "a@b.com"})
    assert isinstance(handle, SpanHandle)
    assert handle.name == "work"
    assert handle.ended is False
    assert "sk-start" not in repr(handle)
    assert handle.attributes["api_key"] == REDACTED
    assert handle.attributes["email"] == REDACTED

    record = adapter.finish_span(
        handle,
        attributes={"result": "done", "email": "b@c.com"},
    )
    assert isinstance(record, SpanRecord)
    assert record.name == "work"
    assert record.status == "ok"
    assert record.attributes == {
        "api_key": REDACTED,
        "email": REDACTED,
        "result": "done",
    }
    assert record.duration_ms >= 0.0
    assert record.error is None
    assert handle.ended is True
    assert len(sink.records) == 1
    assert sink.records[0] == record

    # Second finish is an idempotent no-op.
    assert adapter.finish_span(handle, status="error", error="ignored") is None
    assert len(sink.records) == 1
    with pytest.raises(ObservabilityConfigError):
        adapter.finish_span("not-a-handle")  # type: ignore[arg-type]

    with adapter.span("context-ok", {"api_key": "sk-ctx"}) as ctx_handle:
        assert isinstance(ctx_handle, SpanHandle)
        assert ctx_handle.ended is False
        adapter.emit_event("inside", {"email": "inside@example.com"})
    assert ctx_handle.ended is True
    span_record = sink.records[-1]
    assert span_record.name == "context-ok"
    assert span_record.status == "ok"
    assert span_record.attributes["api_key"] == REDACTED
    event_record = sink.records[-2]
    assert event_record.attributes["email"] == REDACTED

    # An explicit error records status error and redacts the message.
    error_handle = adapter.start_span("failing")
    error_record = adapter.finish_span(
        error_handle,
        error=ValueError("failed token=span-secret"),
    )
    assert error_record.status == "error"
    assert error_record.error is not None
    assert "ValueError" in error_record.error
    assert "span-secret" not in error_record.error
    assert REDACTED in error_record.error

    # A manual finish inside a context manager does not duplicate the span.
    with adapter.span("manual") as manual_handle:
        adapter.finish_span(manual_handle)
    manual_records = [r for r in sink.records if isinstance(r, SpanRecord) and r.name == "manual"]
    assert len(manual_records) == 1


def test_adapter_span_context_manager_records_exception_and_reraises():
    sink = MemorySink()
    adapter = ObservabilityAdapter(sink)
    original = RuntimeError("boom password=context-secret")

    with pytest.raises(RuntimeError) as excinfo, adapter.span(
        "explode", {"api_key": "sk-hidden"}
    ) as handle:
        raise original

    assert excinfo.value is original
    assert handle.ended is True
    assert len(sink.records) == 1
    record = sink.records[0]
    assert isinstance(record, SpanRecord)
    assert record.status == "error"
    assert record.error is not None
    assert "RuntimeError" in record.error
    assert "context-secret" not in record.error
    assert REDACTED in record.error
    assert record.attributes["api_key"] == REDACTED


def test_adapter_fail_open_swallows_sink_failures_and_continues(caplog):
    flaky = _FlakySink()
    healthy = MemorySink()
    seen: list[tuple[str, str]] = []
    adapter = ObservabilityAdapter(
        [flaky, healthy],
        fail_open=True,
        on_error=lambda operation, exc: seen.append((operation, type(exc).__name__)),
    )

    adapter.emit_event("event", {"k": "v"})
    adapter.record_metric("metric", 1.0)
    handle = adapter.start_span("span")
    adapter.finish_span(handle)
    adapter.flush()
    adapter.close()
    adapter.close()

    assert isinstance(healthy.records[0], EventRecord)
    assert isinstance(healthy.records[1], MetricRecord)
    assert isinstance(healthy.records[2], SpanRecord)
    assert healthy.closed is True
    assert len(seen) == 5
    assert seen[0] == ("emit", "RuntimeError")
    assert seen[1] == ("emit", "RuntimeError")
    assert seen[2] == ("emit", "RuntimeError")
    assert seen[3] == ("flush", "OSError")
    assert seen[4] == ("close", "OSError")
    # close failure swallowed; a second close is a no-op.
    assert flaky.closed == 1
    assert adapter.error_count == 5
    assert adapter.errors == 5
    assert not caplog.records or "supersecret" not in caplog.text

    # A failing on_error callback is itself swallowed.
    callback_adapter = ObservabilityAdapter(
        [_FlakySink()],
        fail_open=True,
        on_error=lambda operation, exc: (_ for _ in ()).throw(RuntimeError("callback failed")),
    )
    callback_adapter.emit_event("event")


def test_adapter_fail_closed_raises_sanitized_observability_error():
    flaky = _FlakySink()
    adapter = ObservabilityAdapter([flaky], fail_open=False)
    with pytest.raises(ObservabilityError) as excinfo:
        adapter.emit_event("event", {"k": "v"})
    message = str(excinfo.value)
    assert "supersecret" not in message
    assert "emit" in message
    assert "RuntimeError" in message
    assert adapter.error_count == 1

    with pytest.raises(ObservabilityError) as flush_exc:
        adapter.flush()
    assert "supersecret" not in str(flush_exc.value)
    assert adapter.error_count == 2

    with pytest.raises(ObservabilityError) as close_exc:
        adapter.close()
    assert "token" not in str(close_exc.value)
    assert adapter.error_count == 3


def test_adapter_constructor_validation_context_manager_and_close():
    sink = MemorySink()
    single = ObservabilityAdapter(sink)
    with single as active:
        assert active is single
        active.emit_event("evt", {"safe": 1})
    assert single.closed is True
    assert sink.closed is True
    with pytest.raises(ObservabilityError):
        single.emit_event("after-close")

    for bad_sinks in ([object()], [object(), sink]):
        with pytest.raises(ObservabilityConfigError):
            ObservabilityAdapter(bad_sinks)  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, service_name="")
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, fail_open="yes")  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, sensitive_keys=("",))
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, sensitive_keys=123)  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, secrets=("",))
    with pytest.raises(ObservabilityConfigError):
        ObservabilityAdapter(sink, on_error="nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Optional OpenTelemetry bridge (fakes; no opentelemetry dependency required)
# ---------------------------------------------------------------------------


def test_otel_observer_spans_attributes_events_status_and_redaction():
    tracer = _FakeTracer()
    meter = _FakeMeter()
    observer = OpenTelemetryObserver(
        service_name="demo",
        tracer=tracer,
        meter=meter,
        sensitive_keys=("email",),
    )
    observer.emit_event("outside.event", {"api_key": "sk-outside"})

    handle = observer.start_span(
        "work",
        {"api_key": "sk-start", "nested": {"token": "tok-start"}, "email": "a@b.com"},
    )
    assert isinstance(handle, SpanHandle)
    span = tracer.spans[0]
    assert span.name == "outside.event"
    assert span.ended == 1
    assert span.events == [("outside.event", {"api_key": REDACTED})]
    assert "sk-outside" not in repr(span.start_attributes)

    # The manually started span is the active span for emit_event.
    work_span = tracer.spans[-1]
    assert work_span.name == "work"
    assert work_span.start_attributes == {
        "api_key": REDACTED,
        "nested": {"token": REDACTED},
        "email": REDACTED,
    }
    observer.emit_event("inside.event", {"email": "inside@b.com", "safe": 1})
    assert work_span.events[-1] == ("inside.event", {"email": REDACTED, "safe": 1})

    record = observer.finish_span(
        handle,
        attributes={"result": "ok", "email": "finish@b.com"},
    )
    assert isinstance(record, SpanRecord)
    assert record.status == "ok"
    assert record.duration_ms >= 0.0
    assert work_span.ended == 1
    assert _status_name(work_span.status) == "OK"
    assert work_span.attributes["result"] == "ok"
    assert work_span.attributes["email"] == REDACTED

    # Idempotent finish does not end or set status again.
    status_before = work_span.status
    assert observer.finish_span(handle, status="error") is None
    assert work_span.ended == 1
    assert work_span.status is status_before

    with observer.span("ctx", {"api_key": "sk-ctx"}) as ctx_handle:
        observer.emit_event("ctx.event", {"email": "ctx@b.com"})
    ctx_span = tracer.spans[-1]
    assert ctx_span.name == "ctx"
    assert ctx_span.ended == 1
    assert _status_name(ctx_span.status) == "OK"
    assert ctx_span.events == [("ctx.event", {"email": REDACTED})]
    assert ctx_handle.ended is True
    assert observer.error_count == 0


def test_otel_observer_records_sanitized_exception_and_reraises():
    tracer = _FakeTracer()
    observer = OpenTelemetryObserver(tracer=tracer, meter=_FakeMeter())
    original = RuntimeError("boom token=otel-secret")

    with pytest.raises(RuntimeError) as excinfo, observer.span(
        "explode", {"api_key": "sk-otel"}
    ):
        raise original

    assert excinfo.value is original
    span = tracer.spans[-1]
    assert span.ended == 1
    assert _status_name(span.status) == "ERROR"
    assert span.status.description is not None
    assert "otel-secret" not in span.status.description
    assert REDACTED in span.status.description
    assert len(span.exceptions) == 1
    recorded = span.exceptions[0]
    assert isinstance(recorded, BaseException)
    assert "otel-secret" not in str(recorded)
    assert REDACTED in str(recorded)
    assert "sk-otel" not in repr(span.start_attributes)

    # finish_span with an error string also records an exception and error status.
    handle = observer.start_span("manual-error")
    record = observer.finish_span(handle, status="ok", error="failed token=manual-secret")
    error_span = tracer.spans[-1]
    assert record.status == "error"
    assert _status_name(error_span.status) == "ERROR"
    assert error_span.exceptions
    assert "manual-secret" not in str(error_span.exceptions[0])
    assert error_span.ended == 1


def test_otel_observer_metrics_counter_histogram_caching_and_redaction():
    tracer = _FakeTracer()
    meter = _FakeMeter()
    observer = OpenTelemetryObserver(
        tracer=tracer,
        meter=meter,
        sensitive_keys=("email",),
    )

    observer.record_metric("jobs", 3, attributes={"api_key": "sk-metric", "safe": 1})
    observer.record_metric("jobs", 5.0)
    assert meter.counter_creates == 1
    assert "jobs" in meter.counters
    counter = meter.counters["jobs"]
    assert counter.calls == [
        (3.0, {"api_key": REDACTED, "safe": 1}),
        (5.0, {}),
    ]

    observer.record_metric(
        "latency",
        12.5,
        unit="ms",
        attributes={"email": "metric@example.com", "safe": "yes"},
    )
    observer.record_metric("latency", 7.5, unit="ms")
    assert meter.histogram_creates == 1
    histogram = meter.histograms["latency"]
    assert histogram.unit == "ms"
    assert histogram.calls == [
        (12.5, {"email": REDACTED, "safe": "yes"}),
        (7.5, {}),
    ]
    assert "metric@example.com" not in repr(histogram.calls)

    observer.record_metric("loss", 0.25)
    assert "loss" in meter.histograms
    observer.record_metric("delta", -2)
    assert "delta" in meter.histograms

    with pytest.raises(ObservabilityConfigError):
        observer.record_metric("bad", float("nan"))
    with pytest.raises(ObservabilityConfigError):
        observer.record_metric("", 1.0)
    with pytest.raises(ObservabilityConfigError):
        observer.record_metric("bad", "token=supersecret")  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        observer.record_metric("bad", 1.0, attributes="bad")  # type: ignore[arg-type]
    assert observer.error_count == 0


def test_otel_observer_missing_dependency_and_fail_open_behavior(monkeypatch):
    real_import = builtins.__import__

    def _blocking_import(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ImportError("blocked optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocking_import)
    with pytest.raises(AdapterUnavailableError) as excinfo:
        OpenTelemetryObserver()
    message = str(excinfo.value)
    assert "opentelemetry" in message.lower()
    assert "struaxis[otel]" in message
    monkeypatch.undo()

    class _BrokenTracer:
        def start_span(self, name, attributes=None):
            raise RuntimeError("span failure token=broken-tracer")

    class _BrokenMeter:
        def create_counter(self, name, unit="", description=""):
            raise RuntimeError("metric failure token=broken-meter")

        def create_histogram(self, name, unit="", description=""):
            raise RuntimeError("metric failure token=broken-meter")

    observer = OpenTelemetryObserver(
        tracer=_BrokenTracer(),
        meter=_BrokenMeter(),
        fail_open=True,
    )
    handle = observer.start_span("work")
    assert isinstance(handle, SpanHandle)
    assert observer.error_count == 1
    assert observer.finish_span(handle) is not None
    assert observer.error_count == 1
    observer.record_metric("jobs", 1)
    assert observer.error_count == 2
    observer.record_metric("latency", 1.5, unit="ms")
    assert observer.error_count == 3
    observer.flush()
    observer.close()
    observer.close()
    assert observer.closed is True

    strict = OpenTelemetryObserver(
        tracer=_BrokenTracer(),
        meter=_BrokenMeter(),
        fail_open=False,
    )
    with pytest.raises(ObservabilityError) as span_exc:
        strict.start_span("work")
    assert "broken-tracer" not in str(span_exc.value)
    assert "RuntimeError" in str(span_exc.value)
    with pytest.raises(ObservabilityError) as metric_exc:
        strict.record_metric("jobs", 1)
    assert "broken-meter" not in str(metric_exc.value)
    assert "RuntimeError" in str(metric_exc.value)


def test_otel_observer_uses_injected_clients_without_importing_opentelemetry(monkeypatch):
    class _FakeStatusCode(IntEnum):
        UNSET = 0
        OK = 1
        ERROR = 2

    class _FakeStatus:
        def __init__(self, status_code, description=None):
            self.status_code = status_code
            self.description = description

    class _FakeTraceModule:
        Status = _FakeStatus
        StatusCode = _FakeStatusCode

    monkeypatch.setitem(sys.modules, "opentelemetry.trace", _FakeTraceModule)
    real_import = builtins.__import__

    def _forbid_otel_import(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise AssertionError("opentelemetry must not be imported")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_otel_import)
    tracer = _FakeTracer()
    meter = _FakeMeter()
    observer = OpenTelemetryObserver(tracer=tracer, meter=meter)
    with observer.span("work"):
        pass
    assert isinstance(tracer.spans[-1].status, _FakeStatus)
    assert tracer.spans[-1].status.status_code is _FakeStatusCode.OK
    handle = observer.start_span("fails")
    observer.finish_span(handle, error=ValueError("boom"))
    assert isinstance(tracer.spans[-1].status, _FakeStatus)
    assert tracer.spans[-1].status.status_code is _FakeStatusCode.ERROR
    observer.record_metric("jobs", 1)
    assert meter.counter_creates == 1


def test_otel_observer_validation_and_status_helpers():
    tracer = _FakeTracer()
    meter = _FakeMeter()
    with pytest.raises(ObservabilityConfigError):
        OpenTelemetryObserver(service_name="", tracer=tracer, meter=meter)
    with pytest.raises(ObservabilityConfigError):
        OpenTelemetryObserver(tracer=tracer, meter=meter, fail_open="yes")  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        OpenTelemetryObserver(tracer=object(), meter=meter)  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        OpenTelemetryObserver(tracer=tracer, meter=object())  # type: ignore[arg-type]

    observer = OpenTelemetryObserver(tracer=tracer, meter=meter)
    assert observer.service_name == "struaxis"
    handle = observer.start_span("span", {"k": "v"})
    record = observer.finish_span(handle, status="unset")
    assert record.status == "unset"
    assert _status_name(tracer.spans[-1].status) == "UNSET"
    with pytest.raises(ObservabilityConfigError):
        observer.finish_span("bad-handle")  # type: ignore[arg-type]
    with pytest.raises(ObservabilityConfigError):
        observer.finish_span(observer.start_span("x"), status="")  # type: ignore[arg-type]
    # The span is still open after rejecting invalid status.
    assert tracer.spans[-1].ended == 0
    assert otel_module.OpenTelemetryObserver is OpenTelemetryObserver
