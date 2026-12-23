"""Logs of conversions that may run side by side: each message goes to the log of the run it belongs to.

While a log is open, the loggers below report INFO, whatever the program around them is set to. A logger's
level is shared by the whole process, so the first log opened saves it and the last one closed puts it back.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count

# Which part of which run the current code is: () outside any run, (run,), (run, stage), ... Threads of
# bounded.run_bounded inherit it, the ones docling starts by itself don't.
_scope: ContextVar[tuple[int, ...]] = ContextVar("log_scope", default=())
_ids = count(1)


class _SharedLogger:
    """Lowered to INFO for as long as somebody records it."""

    def __init__(self, name: str):
        self.logger, self.users, self.original = logging.getLogger(name), 0, logging.NOTSET

    def attach(self, handler: logging.Handler) -> None:
        if self.users == 0:
            self.original = self.logger.level
            if self.logger.getEffectiveLevel() > logging.INFO:
                self.logger.setLevel(logging.INFO)
        self.users += 1
        self.logger.addHandler(handler)

    def detach(self, handler: logging.Handler) -> None:
        self.logger.removeHandler(handler)
        self.users -= 1
        if self.users == 0:
            self.logger.setLevel(self.original)


_lock = threading.Lock()  # guards the two below; held while a log is opened or closed, never during the work
_loggers = [_SharedLogger(name) for name in ("doc2topics", "docling")]
_running: Counter[int] = Counter()  # run -> its open scopes


@contextmanager
def log_scope(handler: logging.Handler | None = None) -> Iterator[None]:
    """One run, or a part of the run that is already going on.

    ``handler`` gets everything reported inside, by nested parts too, and is closed at the end.
    """
    scope = (*_scope.get(), next(_ids))
    if handler is not None:
        handler.addFilter(lambda _: _belongs_to(scope))
    with _lock:
        _running[scope[0]] += 1
        for shared in _loggers if handler is not None else ():
            shared.attach(handler)
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)
        with _lock:
            for shared in _loggers if handler is not None else ():
                shared.detach(handler)
            _running[scope[0]] -= 1
            if not _running[scope[0]]:
                del _running[scope[0]]
        if handler is not None:
            handler.close()


def _belongs_to(scope: tuple[int, ...]) -> bool:
    """Whether the message being logged right now comes from inside ``scope``."""
    here = _scope.get()
    if here:
        return here[: len(scope)] == scope
    # A thread that doesn't say which run it works for. With several going on, a guess could put the message
    # into the wrong log, so it only reaches the log of the process.
    return len(_running) == 1
