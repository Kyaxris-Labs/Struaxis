"""Provider-agnostic batch executor carrying ledger, run and node context."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from struaxis.adapters.batch.base import (
    BatchConfigError,
    BatchError,
    BatchJob,
    BatchProvider,
    BatchRequest,
    BatchResult,
)


class BatchExecutor:
    """Unify submit/attach/wait/results/cancel over a :class:`BatchProvider`.

    The executor applies optional ``ledger``, ``run_id`` and ``node_name``
    context to the wrapped provider so lifecycle events and aggregate usage are
    recorded consistently. It remembers the most recent batch ID, allowing
    follow-up calls to omit it, and can resume from a batch ID stored in a
    ledger event.
    """

    def __init__(
        self,
        provider: BatchProvider,
        *,
        ledger: Any = None,
        run_id: str | None = None,
        node_name: str | None = None,
    ) -> None:
        if not isinstance(provider, BatchProvider):
            raise ValueError("provider must be a BatchProvider instance")
        if ledger is not None:
            provider.ledger = ledger
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id.strip():
                raise BatchConfigError("run_id must be a non-empty string or None")
            provider.run_id = run_id.strip()
        if node_name is not None:
            if not isinstance(node_name, str) or not node_name.strip():
                raise BatchConfigError("node_name must be a non-empty string or None")
            provider.node_name = node_name.strip()
        self.provider = provider
        self.ledger = getattr(provider, "ledger", None)
        self.run_id = getattr(provider, "run_id", None)
        self.node_name = getattr(provider, "node_name", None)
        self._batch_id: str | None = provider.attached_batch_id

    def __repr__(self) -> str:
        return (
            f"BatchExecutor(provider={self.provider.provider_name!r}, "
            f"run_id={self.run_id!r}, node_name={self.node_name!r}, "
            f"batch_id={self._batch_id!r})"
        )

    def __enter__(self) -> BatchExecutor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the wrapped provider's HTTP client when it is owned."""

        self.provider.close()

    @property
    def batch_id(self) -> str | None:
        """The most recently submitted, attached or resumed batch ID."""

        return self._batch_id

    def _resolve_batch_id(self, batch_id: str | None) -> str | None:
        if batch_id is not None:
            return batch_id
        if self._batch_id is not None:
            return self._batch_id
        return self.provider.attached_batch_id

    def submit(
        self, requests: Iterable[BatchRequest] | BatchRequest, **options: Any
    ) -> BatchJob:
        """Submit requests through the wrapped provider and remember the batch ID."""

        payload: Iterable[BatchRequest] = (
            [requests] if isinstance(requests, BatchRequest) else requests
        )
        job = self.provider.submit(payload, **options)
        self._batch_id = job.batch_id
        return job

    def attach(self, batch_id: str) -> BatchJob:
        """Attach to an existing provider batch ID without resubmitting."""

        job = self.provider.attach(batch_id)
        self._batch_id = job.batch_id
        return job

    def retrieve(self, batch_id: str | None = None) -> BatchJob:
        """Fetch current batch state (alias for :meth:`get`)."""

        return self.get(batch_id)

    def get(self, batch_id: str | None = None) -> BatchJob:
        """Fetch the current batch job status."""

        job = self.provider.get(self._resolve_batch_id(batch_id))
        self._batch_id = job.batch_id
        return job

    def wait(
        self,
        batch_id: str | None = None,
        *,
        timeout: float = 300.0,
        poll_interval: float = 5.0,
        sleep: Any = None,
        monotonic: Any = None,
    ) -> BatchJob:
        """Wait for the batch to reach a terminal state."""

        job = self.provider.wait(
            self._resolve_batch_id(batch_id),
            timeout=timeout,
            poll_interval=poll_interval,
            sleep=sleep,
            monotonic=monotonic,
        )
        self._batch_id = job.batch_id
        return job

    def results(self, batch_id: str | None = None) -> list[BatchResult]:
        """Fetch normalized results for a completed batch."""

        return self.provider.results(self._resolve_batch_id(batch_id))

    def cancel(self, batch_id: str | None = None) -> BatchJob:
        """Request cancellation for the batch."""

        job = self.provider.cancel(self._resolve_batch_id(batch_id))
        self._batch_id = job.batch_id
        return job

    def _list_events(self) -> list[dict[str, Any]]:
        if self.ledger is None or self.run_id is None:
            return []
        list_events = getattr(self.ledger, "list_events", None)
        if not callable(list_events):
            return []
        try:
            raw_events = list_events(self.run_id, limit=None)
        except TypeError:
            raw_events = list_events(self.run_id)
        if not isinstance(raw_events, Iterable):
            return []
        events: list[dict[str, Any]] = []
        for event in raw_events:
            if isinstance(event, Mapping):
                events.append(dict(event))
        return events

    def resume(
        self, batch_id: str | None = None, *, event_type: str | None = None
    ) -> BatchJob:
        """Attach to ``batch_id`` or resume the latest stored ledger event.

        When ``batch_id`` is omitted, the most recent ``batch_submitted`` or
        ``batch_attached`` event for this provider in the configured run is
        used. Pass ``event_type`` to search only a specific event type.
        """

        if batch_id is not None:
            return self.attach(batch_id)
        if self.ledger is None or self.run_id is None:
            if self._batch_id is not None:
                return self.attach(self._batch_id)
            raise BatchError(
                "resuming from a stored batch event requires ledger and run_id; "
                "pass batch_id explicitly"
            )
        wanted = (event_type,) if event_type is not None else ("batch_submitted", "batch_attached")
        for event in reversed(self._list_events()):
            if event.get("event_type") not in wanted:
                continue
            data = event.get("data")
            if not isinstance(data, Mapping):
                continue
            if data.get("provider") not in (None, self.provider.provider_name):
                continue
            stored_id = data.get("batch_id")
            if isinstance(stored_id, str) and stored_id.strip():
                return self.attach(stored_id.strip())
        if self._batch_id is not None:
            return self.attach(self._batch_id)
        raise BatchError(
            f"no stored batch event found for provider {self.provider.provider_name!r} "
            f"in run {self.run_id!r}"
        )

    def resume_from_event(self, *, event_type: str | None = None) -> BatchJob:
        """Resume from the latest stored ledger batch event."""

        return self.resume(None, event_type=event_type)


__all__ = ["BatchExecutor"]
