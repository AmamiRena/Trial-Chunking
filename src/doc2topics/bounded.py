"""A fixed number of requests at a time: the ceiling on both memory and load on an online service."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from typing import TypeVar

Item = TypeVar("Item")
Result = TypeVar("Result")


def run_bounded(work: Callable[[Item], Result], items: Iterable[Item], limit: int) -> Iterator[tuple[Item, Result]]:
    """Yield ``(item, work(item))`` as calls finish, with at most ``limit`` of them running.

    Items are only taken from ``items`` when a slot is free, so a generator that loads pages or
    pictures never has more than ``limit`` of them in memory. After an error nothing new starts, but
    calls already running are still finished and yielded (they may have been billed) before it is raised.
    """
    source = iter(items)
    running: dict[Future, Item] = {}
    error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=max(1, limit)) as pool:
        while True:
            while error is None and len(running) < max(1, limit):
                try:
                    item = next(source)
                except StopIteration:
                    break
                except Exception as e:
                    error = e
                    break
                running[pool.submit(copy_context().run, work, item)] = item  # the context routes log messages
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                item = running.pop(future)
                if problem := future.exception():
                    error = error or problem
                else:
                    yield item, future.result()
    if error is not None:
        raise error
