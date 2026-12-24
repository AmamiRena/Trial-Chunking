"""The command `study-feed`."""

from __future__ import annotations

import argparse
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import uvicorn

from .domain.profiles import BrokenProfile, load_profiles
from .main import create_app
from .store.db import NewerData
from .store.folder import prepare

FOLDER = Path(__file__).parents[2]
SCREENS = FOLDER / "web/dist"
WORKER = FOLDER / "server/worker.py"
DATA = FOLDER.parent / "study-data"


def start(data: Path, port: int, browser: bool) -> None:
    """Runs until Ctrl+C. Only this computer can reach the app."""
    if not (SCREENS / "index.html").is_file():
        sys.exit(f"The screens are missing. Run this first: '{FOLDER / 'setup.sh'}'")
    try:
        exams = load_profiles(FOLDER / "profiles")
    except BrokenProfile as e:
        sys.exit(f"Can't start, as the facts about an exam are wrong. {e}")
    url = f"http://127.0.0.1:{port}"
    try:
        listener = socket.create_server(("127.0.0.1", port))
    except OSError as e:
        sys.exit(f"Can't use port {port}: {os.strerror(e.errno)}. If Study Feed is open already, go to {url}")
    data = data.expanduser().absolute()
    try:
        prepare(data)  # only now: if the app is open already, its data is left alone
    except NewerData as e:
        sys.exit(str(e))
    except (OSError, sqlite3.Error) as e:
        sys.exit(f"Can't use your data in '{data}': {e}. Copies of the database are in the folder backups.")
    with worker(data):
        print(f"Study Feed is open at {url}. Press Ctrl+C here to stop it.", flush=True)
        if browser:
            webbrowser.open(url)  # waits at the port until the server answers
        try:
            uvicorn.Server(uvicorn.Config(create_app(data, exams, SCREENS), log_level="warning")).run([listener])
        except KeyboardInterrupt:  # Ctrl+C, after everything was closed
            pass


@contextmanager
def worker(data: Path) -> Iterator[None]:
    """Runs worker.py beside the app, and again if it should crash."""

    def run() -> subprocess.Popen:
        # The app holds the other end of this pipe. When the app ends, even if it's killed, the worker notices.
        return subprocess.Popen([sys.executable, WORKER, data], stdin=subprocess.PIPE)

    process, closing = run(), threading.Event()

    def watch() -> None:
        nonlocal process
        while process.wait() is not None and not closing.wait(1):
            process = run()

    threading.Thread(target=watch, daemon=True).start()
    try:
        yield
    finally:
        closing.set()
        process.stdin.close()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()  # its job is marked as interrupted at the next start


def main() -> None:
    parser = argparse.ArgumentParser(prog="study-feed", description="Study for an exam, with a book or for a topic.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("start", help="start the app and open it in the browser")
    command.add_argument("--data", type=Path, default=DATA, help="the folder with your data (default: %(default)s)")
    command.add_argument("--port", type=int, default=8770, help="where the app listens (default: %(default)s)")
    command.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = parser.parse_args()
    start(args.data, args.port, browser=not args.no_browser)


if __name__ == "__main__":
    main()
