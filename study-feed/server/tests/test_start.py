import json
import signal
import socket
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

import pytest

from app import cli

COMMAND = Path(sys.executable).with_name("study-feed")  # as you type it


def test_the_command_starts_the_app_and_ends_cleanly(port, prepared, tmp_path):
    data = tmp_path / "my data"
    command = [COMMAND, "start", "--no-browser", "--port", str(port), "--data", data]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as running:
        try:
            assert f"http://127.0.0.1:{port}" in running.stdout.readline(), running.stderr.read()
            with urlopen(f"http://127.0.0.1:{port}/", timeout=20) as page:
                assert "<title>Study Feed</title>" in page.read().decode()
                assert page.headers["Cache-Control"] == "no-cache"
            with urlopen(f"http://127.0.0.1:{port}/v1/profiles", timeout=20) as answer:
                assert [p["id"] for p in json.load(answer)] == list(prepared)

            second = subprocess.run(command, capture_output=True, text=True, timeout=60)
            assert second.returncode == 1 and f"Can't use port {port}" in second.stderr
            assert "Traceback" not in second.stderr
            assert not (data / "backups").exists()  # the second one left the data alone
        finally:
            running.send_signal(signal.SIGINT)  # Ctrl+C
        assert (running.wait(timeout=20), running.stderr.read()) == (0, "")


def test_the_browser_opens_and_only_this_computer_is_served(port, monkeypatch):
    opened, addresses = [], []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    monkeypatch.setattr(cli.uvicorn.Server, "run", lambda _, sockets: addresses.append(sockets[0].getsockname()))
    monkeypatch.setattr(sys, "argv", ["study-feed", "start", "--port", str(port)])
    cli.main()
    assert opened == [f"http://127.0.0.1:{port}"]
    assert addresses == [("127.0.0.1", port)]


def test_what_is_missing_or_wrong_is_said(tmp_path, monkeypatch, port):
    data = tmp_path / "my data"
    monkeypatch.setattr(cli, "SCREENS", tmp_path)
    with pytest.raises(SystemExit, match="setup.sh"):
        cli.start(data, port, browser=False)
    (tmp_path / "index.html").touch()

    data.mkdir()
    (data / "study.db").write_text("This is no database, but long enough to look at. " * 9)
    with pytest.raises(SystemExit, match="Can't use your data in '.*my data': file is not a database.*backups"):
        cli.start(data, port, browser=False)
    (data / "study.db").unlink()
    with closing(sqlite3.connect(data / "study.db")) as db:
        db.execute("PRAGMA user_version = 999")
    with pytest.raises(SystemExit, match="Update the app first"):
        cli.start(data, port, browser=False)

    monkeypatch.setattr(cli, "FOLDER", tmp_path)
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles/soa-p.json").write_text("{}")
    with pytest.raises(SystemExit, match="soa-p.json: .*name: is missing"):
        cli.start(data, port, browser=False)


def same(answer, file):
    """The answer has all facts of the file. It may also name fields that the file leaves out."""
    if isinstance(file, dict):
        return all(same(answer[key], value) for key, value in file.items())
    if isinstance(file, list):
        return len(answer) == len(file) and all(map(same, answer, file))
    return answer == file


def test_facts_reach_the_screens_as_they_are_in_the_files(server):
    for answer in server.get("/v1/profiles").json():
        file = json.loads((cli.FOLDER / f"profiles/{answer['id']}.json").read_text(encoding="utf-8"))
        assert same(answer, file), answer["id"]


def test_the_app_reaches_nothing_else():
    """The guard in conftest.py works."""
    with pytest.raises(pytest.fail.Exception, match="example.org"):
        socket.create_connection(("example.org", 80))
    with pytest.raises(pytest.fail.Exception, match="192.0.2.1"):
        socket.socket().connect(("192.0.2.1", 80))
