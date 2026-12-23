import hashlib
import io
import json
import shutil
import time
import zipfile

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
OVERRIDES = json.dumps({"embeddings": {"provider": "none"}, "vlm": {"provider": "none"}, "chunking": {"max_tokens": 200, "min_tokens": 40}})


@pytest.fixture
def client(tmp_path, monkeypatch):
    from doc2topics import api

    monkeypatch.setattr(api, "JOBS_DIR", tmp_path)
    return TestClient(api.app)


def upload(fixtures_dir):
    return {"file": ("book.epub", (fixtures_dir / "sample.epub").read_bytes(), "application/epub+zip")}


def test_convert_sync_returns_markdown(client, fixtures_dir):
    r = client.post("/convert", files=upload(fixtures_dir), data={"config": OVERRIDES})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["topics"]) > 1 and body["topics"][0]["markdown"].startswith("---")
    first = body["topics"][0]["file"]
    assert client.get(f"/jobs/{body['job_id']}/topics/{first}").text == body["topics"][0]["markdown"]


def test_background_job_and_zip(client, fixtures_dir, tmp_path):
    job = client.post("/jobs", files=upload(fixtures_dir), data={"config": OVERRIDES}).json()
    for _ in range(100):
        status = client.get(f"/jobs/{job['job_id']}").json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "done", status
    for _ in range(2):  # made for the first request, kept for the next
        r = client.get(f"/jobs/{job['job_id']}/download")
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            found = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
        assert found.pop("manifest.json") and found == {f["path"]: f["sha256"] for f in status["manifest"]["files"]}
    assert sorted(p.name for p in (tmp_path / job["job_id"]).iterdir()) == ["out", "source.epub", "topics.zip"]
    picture = next(f["path"] for f in status["manifest"]["files"] if f["path"].startswith("assets/"))
    assert client.get(f"/jobs/{job['job_id']}/{picture}").status_code == 200
    for path in ("topics/graph.json", "topics/none.md", "assets/none.png", "topics/%2e%2e%2fsource.epub"):
        assert client.get(f"/jobs/{job['job_id']}/{path}").status_code == 404


def test_rejects_unsupported_type(client):
    r = client.post("/convert", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
