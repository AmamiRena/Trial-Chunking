import json
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import cli
from app.domain.profiles import load_profiles
from app.main import create_app
from app.store.folder import prepare

APP = Path(__file__).parents[2]  # the folder study-feed
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def nothing_goes_out(monkeypatch):
    """A test fails if the app asks for an address on the internet, or connects to it."""

    def guarded(ask, host_of):
        def checked(*args, **kwargs):
            if (host := host_of(*args)) not in ("127.0.0.1", "::1", "localhost", None):
                pytest.fail(f"The app tried to reach {host}")
            return ask(*args, **kwargs)

        return checked

    def host_of_address(_, address):
        return address[0] if isinstance(address, tuple) else None  # a local socket has a path instead

    monkeypatch.setattr(socket, "getaddrinfo", guarded(socket.getaddrinfo, lambda host, *_: host))
    monkeypatch.setattr(socket.socket, "connect", guarded(socket.socket.connect, host_of_address))


@pytest.fixture(autouse=True)
def not_your_data(monkeypatch, tmp_path):
    """No test touches your own folder study-data, even if it forgets to name another one."""
    monkeypatch.setattr(cli, "DATA", tmp_path / "study-data")


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setenv("STUDY_FEED_TODAY", "2026-12-24")


@pytest.fixture(scope="session")
def prepared():
    """The exams that come with the app."""
    return load_profiles(APP / "profiles")


@pytest.fixture
def choices():
    """What somebody may choose on the first screen, with made-up files and one made-up exam."""
    return json.loads((FIXTURES / "start-choices.json").read_text(encoding="utf-8"))


@pytest.fixture
def data(tmp_path):
    """The folder with somebody's data, as the app prepares it when it starts."""
    folder = tmp_path / "my data"
    prepare(folder)
    return folder


@pytest.fixture
def port():
    with socket.create_server(("127.0.0.1", 0)) as free:
        return free.getsockname()[1]


@pytest.fixture
def server(data, prepared, tmp_path):
    """The app without a browser."""
    (tmp_path / "index.html").write_text("<title>Study Feed</title>")
    return TestClient(create_app(data, prepared, tmp_path), base_url="http://127.0.0.1:8770")
