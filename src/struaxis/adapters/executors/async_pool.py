"""Bounded concurrency primitives for thread and async workloads."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypeVar, overload

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["AsyncPool", "ThreadPool", "run_async_batch", "run_thread_pool"]


def _validate_worker_count(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


class ThreadPool:
    """Bounded thread pool whose :meth:`map` preserves input order."""

    def __init__(self, max_workers: int | None = None) -> None:
        if max_workers is not None:
            max_workers = _validate_worker_count(max_workers, name="max_workers")
        self.max_workers = max_workers
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        """Apply ``fn`` to every item, returning results in input order."""
        return list(self._executor.map(fn, items))

    def shutdown(self, wait: bool = True) -> None:
        """Release the underlying executor."""
        self._executor.shutdown(wait=wait)

    close = shutdown

    def __enter__(self) -> ThreadPool:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown()


async def _invoke(fn: Callable[[T], Any], item: T) -> Any:
    if inspect.iscoroutinefunction(fn):
        result = fn(item)
    else:
        # Run sync callables off the event loop so they also gain concurrency.
        result = await asyncio.to_thread(fn, item)
    if inspect.isawaitable(result):
        return await result
    return result


class AsyncPool:
    """Bounded asyncio concurrency pool for sync or async callables."""

    def __init__(self, concurrency: int = 8) -> None:
        self.concurrency = _validate_worker_count(concurrency, name="concurrency")

    @overload
    async def map(
        self,
        fn: Callable[[T], R | Awaitable[R]],
        items: Iterable[T],
        *,
        return_exceptions: Literal[False] = False,
    ) -> list[R]: ...

    @overload
    async def map(
        self,
        fn: Callable[[T], R | Awaitable[R]],
        items: Iterable[T],
        *,
        return_exceptions: Literal[True],
    ) -> list[R | BaseException]: ...

    @overload
    async def map(
        self,
        fn: Callable[[T], R | Awaitable[R]],
        items: Iterable[T],
        *,
        return_exceptions: bool,
    ) -> list[Any]: ...

    async def map(
        self,
        fn: Callable[[T], Any],
        items: Iterable[T],
        *,
        return_exceptions: bool = False,
    ) -> list[Any]:
        """Apply ``fn`` to every item with at most ``concurrency`` in flight.

        Results preserve input order. ``fn`` may be sync or async (including a
        sync callable that returns an awaitable). With ``return_exceptions=True``
        exceptions are returned in their item positions. Otherwise the first
        exception is raised after cancelling and awaiting pending tasks.
        """
        item_list = list(items)
        if not item_list:
            return []

        semaphore = asyncio.Semaphore(self.concurrency)
        aborted = False

        async def run_one(item: T) -> Any:
            nonlocal aborted
            async with semaphore:
                if aborted:
                    # A sibling failed while this task waited for a slot; never
                    # start new work after the first failure.
                    raise asyncio.CancelledError
                try:
                    return await _invoke(fn, item)
                except BaseException:
                    if not return_exceptions:
                        aborted = True
                    raise

        tasks = [asyncio.create_task(run_one(item)) for item in item_list]
        try:
            if return_exceptions:
                return list(await asyncio.gather(*tasks, return_exceptions=True))

            _done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            for task in tasks:
                if task in pending:
                    continue
                if task.cancelled():
                    raise asyncio.CancelledError()
                exc = task.exception()
                if exc is not None:
                    raise exc
            return [task.result() for task in tasks]
        except BaseException:
            unfinished = [task for task in tasks if not task.done()]
            for task in unfinished:
                task.cancel()
            if unfinished:
                await asyncio.gather(*unfinished, return_exceptions=True)
            raise


def run_thread_pool(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int | None = None,
) -> list[R]:
    """Convenience wrapper running :meth:`ThreadPool.map` in a scoped pool."""
    with ThreadPool(max_workers=max_workers) as pool:
        return pool.map(fn, items)


async def run_async_batch(
    fn: Callable[[T], Any],
    items: Iterable[T],
    *,
    concurrency: int = 8,
    return_exceptions: bool = False,
) -> list[Any]:
    """Convenience wrapper running :meth:`AsyncPool.map` with a fresh pool."""
    pool = AsyncPool(concurrency)
    return await pool.map(fn, items, return_exceptions=return_exceptions)
