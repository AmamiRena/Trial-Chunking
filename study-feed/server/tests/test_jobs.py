"""Long work: its states, and what happens to it when the app or the worker is killed."""

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx2
import pytest

from app import jobs
from app.store.db import open_db

# the app as `study-feed start` runs it, but with a worker that knows made-up work
APP = """
import sys
from pathlib import Path
from app import cli
cli.WORKER = Path(sys.argv[3])
cli.start(Path(sys.argv[1]), int(sys.argv[2]), browser=False)
"""


def wait_until(condition, seconds=20):
    end = time.monotonic() + seconds
    while not (found := condition()):
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.05)
    return found


@pytest.fixture
def kinds(monkeypatch):
    monkeypatch.setattr(jobs, "KINDS", {})
    return jobs.KINDS


@pytest.fixture
def db(data):
    with open_db(data) as db:
        yield db


def add(db, kind, **work):
    return jobs.add(db, kind, work, "2026-12-24T12:00:00+00:00").id


def work(data, closing=False):
    event = threading.Event()
    if closing:
        event.set()
    return jobs.work(data, event)


# in this process


def test_jobs_are_done_one_after_the_other(data, db, kinds, server):
    seen = []

    def run(work, report):
        report("half of it")
        seen.append((work["name"], [server.get(f"/v1/jobs/{i}").json()["state"] for i in (1, 2)]))
        return "All of it"

    kinds["read"] = jobs.Kind(run, goes_on=True)
    first, second = add(db, "read", name="a"), add(db, "read", name="b")
    assert [work(data) for _ in range(3)] == [True, True, False]
    assert seen == [("a", ["running", "waiting"]), ("b", ["done", "running"])]
    job = server.get(f"/v1/jobs/{second}").json()
    assert (job["state"], job["message"]) == ("done", "All of it") and job["started_at"] and job["ended_at"]
    assert "input" not in job
    assert server.get("/v1/jobs/99").status_code == 404
    assert jobs.job(db, first).state == "done"


def test_a_job_that_fails_says_why_and_the_next_one_goes_on(data, db, kinds):
    def run(work, report):
        if work["bad"]:
            raise ValueError("page 7 can't be read")
        return "fine"

    kinds["read"] = jobs.Kind(run, goes_on=True)
    bad, good, unknown = add(db, "read", bad=True), add(db, "read", bad=False), add(db, "from a later version")
    while work(data):
        pass
    assert [(jobs.job(db, i).state, jobs.job(db, i).message) for i in (bad, good)] == [
        ("failed", "page 7 can't be read"),
        ("done", "fine"),
    ]
    assert jobs.job(db, unknown).state == "failed"


def test_cancelling(data, db, kinds, server):
    def run(work, report):
        server.post(f"/v1/jobs/{running}/cancel")
        report("goes on until here")
        pytest.fail("should have stopped")

    kinds["read"] = jobs.Kind(run, goes_on=True)
    running, waiting = add(db, "read"), add(db, "read")
    assert server.post(f"/v1/jobs/{waiting}/cancel").json()["state"] == "cancelled"
    assert work(data)
    assert not work(data)
    assert jobs.job(db, running).state == "cancelled"
    assert server.post(f"/v1/jobs/{running}/cancel").json()["state"] == "cancelled"  # twice changes nothing


@pytest.mark.parametrize("goes_on", [True, False])
def test_closing_the_app_interrupts_a_job(data, db, kinds, goes_on):
    kinds["read"] = jobs.Kind(lambda work, report: report("3 of 9"), goes_on=goes_on)
    job = add(db, "read")
    work(data, closing=True)
    job = jobs.job(db, job)
    if goes_on:
        assert (job.state, job.ended_at) == ("waiting", None)
    else:
        assert (job.state, job.message) == ("failed", "Interrupted, because the app was closed")


# in processes of their own, killed at a bad moment


@pytest.fixture
def running_app(data):
    """Starts the app on its data, and kills it without warning at the end."""

    @contextmanager
    def start(port):
        command = [sys.executable, "-c", APP, data, str(port), Path(__file__).with_name("slow_worker.py")]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            try:
                assert "Study Feed is open" in process.stdout.readline()
                with httpx2.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as client:
                    yield client
            finally:
                process.kill()

    return start


def is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("kind", ["goes on", "starts over"])
def test_after_the_app_was_killed_everything_is_there(running_app, port, db, tmp_path, kind):
    signs = tmp_path / "signs"
    with running_app(port) as client:
        file = client.post("/v1/materials", content=b"%PDF-1.7", headers={"X-File-Name": "book.pdf"}).json()["file"]
        goal = {"id": "g-1", "kind": "exam", "choice": "soa-p", "materials": [file["id"]]}
        page = client.post("/v1/goals", json=goal).json()
        job = add(db, kind, file=str(signs), to=100)
        wait_until(lambda: signs.exists() and signs.stat().st_size >= 5)
    before = signs.stat().st_size
    worker = int(signs.with_suffix(".pid").read_text())
    wait_until(lambda: not is_running(worker))  # it ends without the app

    with running_app(port) as client:
        assert client.get("/v1/goals/g-1").json() == page
        if kind == "goes on":
            wait_until(lambda: client.get(f"/v1/jobs/{job}").json()["state"] == "done")
            assert (before < 100, signs.stat().st_size) == (True, 100)  # not from the beginning
        else:
            wait_until(lambda: client.get(f"/v1/jobs/{job}").json()["state"] == "failed")
            assert client.get(f"/v1/jobs/{job}").json()["message"] == "Interrupted, because the app was closed"


def test_a_worker_that_crashes_is_started_again(running_app, port, db, tmp_path):
    signs = tmp_path / "signs"
    with running_app(port) as client:
        job = add(db, "goes on", file=str(signs), to=60)
        wait_until(lambda: signs.exists() and signs.stat().st_size >= 5)
        os.kill(int(signs.with_suffix(".pid").read_text()), signal.SIGKILL)
        wait_until(lambda: client.get(f"/v1/jobs/{job}").json()["state"] == "done")
    assert signs.stat().st_size == 60
