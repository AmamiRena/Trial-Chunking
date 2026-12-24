"""The worker with made-up work. The tests run it in place of `worker.py`, in a process of its own."""

import os
import sys
import time
from pathlib import Path

import worker
from app import jobs


def count(work, report):
    """Writes one sign after the other, so that a second run can see how far the first one came."""
    file = Path(work["file"])
    file.with_suffix(".pid").write_text(str(os.getpid()))
    while (done := file.stat().st_size if file.exists() else 0) < work["to"]:
        report(f"{done} of {work['to']}")
        with file.open("a") as signs:
            signs.write("x")
        time.sleep(0.02)
    return f"Counted to {work['to']}"


if __name__ == "__main__":
    jobs.KINDS |= {"goes on": jobs.Kind(count, goes_on=True), "starts over": jobs.Kind(count, goes_on=False)}
    worker.main(Path(sys.argv[1]))
