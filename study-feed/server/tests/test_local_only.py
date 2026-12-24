"""Other websites and other devices can't use the app."""

import pytest

GOAL = {"id": "g-1", "kind": "exam", "choice": "soa-p"}
MINE = "127.0.0.1:8770"


@pytest.mark.parametrize("host", ["evil.example:8770", "127.0.0.1.evil.example", "192.168.1.20:8770", "localhost.evil", ""])
@pytest.mark.parametrize("path", ["/", "/v1/goals"])
def test_a_foreign_host_is_refused(server, host, path):
    """A website can give its own name the address of this computer. Then its pages would count as the app's."""
    answer = server.get(path, headers={"Host": host})
    assert (answer.status_code, answer.json()) == (403, {"message": "Open the app through 127.0.0.1 or localhost."})


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://127.0.0.1:9999", "https://127.0.0.1:8770"])
def test_a_command_from_another_website_is_refused(server, origin):
    sent = {"Host": MINE, "Origin": origin}
    assert server.post("/v1/goals", json=GOAL, headers=sent).status_code == 403
    assert server.post("/v1/materials", content=b"%PDF-1.7", headers=sent | {"X-File-Name": "x.pdf"}).status_code == 403
    assert server.get("/v1/goals").json() == []


@pytest.mark.parametrize("host", [MINE, "localhost:8770"])
def test_the_apps_own_pages_are_served(server, host):
    assert server.get("/", headers={"Host": host}).status_code == 200
    answer = server.post("/v1/goals", json=GOAL, headers={"Host": host, "Origin": f"http://{host}"})
    assert answer.status_code == 201


def test_the_pages_load_and_send_nothing_elsewhere(server):
    for path in ("/", "/v1/goals", "/v1/goals/g-9", "/nothing-here"):
        headers = server.get(path).headers
        assert "default-src 'self'" in headers["Content-Security-Policy"], path
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"], path
        assert (headers["Referrer-Policy"], headers["Cache-Control"]) == ("no-referrer", "no-cache"), path
