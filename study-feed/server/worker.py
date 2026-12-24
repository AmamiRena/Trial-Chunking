"""Does the long work of the app, one job after the other. `study-feed start` runs it, and it ends with the app."""

from __future__ import annotations

import os
import signal
import sqlite3
import sys
import threading
from contextlib import closing
from pathlib import Path

from app import jobs


def main(data: Path) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is meant for the app
    end = threading.Event()

    def wait_for_the_end_of_the_app() -> None:
        while os.read(0, 1):  # nothing ever comes; it ends when the app is closed, or killed
            pass
        end.set()

    threading.Thread(target=wait_for_the_end_of_the_app, daemon=True).start()
    with closing(sqlite3.connect(data / "worker.lock", timeout=1)) as lock:
        while not _alone(lock):  # the worker of an app that was killed may still have to finish something
            if end.is_set():
                return
        jobs.recover(data)
        while not end.wait(0.5):
            while not end.is_set() and jobs.work(data, end):
                pass


def _alone(lock: sqlite3.Connection) -> bool:
    """The system frees this lock when its owner ends, whatever the reason."""
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:
        return False
    return True


if __name__ == "__main__":
    main(Path(sys.argv[1]))
