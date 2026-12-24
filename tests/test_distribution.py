"""The package as others get it: built, and used away from the source folder. Finds files that were left out of it."""

import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).parents[1]
STATIC = ROOT / "src/doc2topics/web/static"


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """A folder that holds nothing but the content of the wheel."""
    pytest.importorskip("hatchling", reason='needs hatchling: pip install -e ".[dev]"')
    from hatchling.builders.wheel import WheelBuilder

    folder = tmp_path_factory.mktemp("wheel")
    (wheel,) = WheelBuilder(str(ROOT)).build(directory=str(folder), versions=["standard"])
    with zipfile.ZipFile(wheel) as z:
        z.extractall(folder / "site")
    return folder / "site"


def run(package, folder, *command):
    env = {k: v for k, v in os.environ.items() if k != "DOC2TOPICS_CONFIG" and not k.endswith("_API_KEY")}
    done = subprocess.run(
        [sys.executable, *command], cwd=folder, env=env | {"PYTHONPATH": str(package)}, capture_output=True, encoding="utf-8", timeout=120
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_only_the_package_is_in_the_wheel(package):
    info = next(package.glob("*.dist-info"))
    assert {p.name for p in package.iterdir()} == {"doc2topics", info.name}  # no tests, no benchmarks
    assert "doc2topics = doc2topics.cli:app" in (info / "entry_points.txt").read_text()
    source = {p.relative_to(ROOT / "src") for p in (ROOT / "src").rglob("*") if p.is_file()}
    source = {p for p in source if "__pycache__" not in p.parts and p.name != ".DS_Store"}  # macOS adds the latter
    assert {p.relative_to(package) for p in (package / "doc2topics").rglob("*") if p.is_file()} == source


def test_only_the_converter_is_in_the_source_archive(tmp_path):
    """Study Feed and its plans are in the same folder, and none of that may get into it."""
    pytest.importorskip("hatchling", reason='needs hatchling: pip install -e ".[dev]"')
    from hatchling.builders.sdist import SdistBuilder

    (archive,) = SdistBuilder(str(ROOT)).build(directory=str(tmp_path), versions=["standard"])
    with tarfile.open(archive) as tar:
        files = {PurePosixPath(*PurePosixPath(name).parts[1:]) for name in tar.getnames()}
    assert {file.parts[0] for file in files} == {
        ".gitignore", "PKG-INFO", "README.md", "RELEASING.md", "benchmarks", "config.example.yaml",
        "config.local.example.yaml", "constraints-macos-intel.txt", "pyproject.toml", "src", "tests",
    }  # fmt: skip
    assert {PurePosixPath("src/doc2topics/cli.py"), PurePosixPath("tests/test_api.py")} <= files


def test_the_command_line_works_without_the_source_folder(package, tmp_path):
    assert run(package, tmp_path, "-c", "import doc2topics; print(doc2topics.__file__)").startswith(str(package))
    (tmp_path / "sample.md").write_text("## Duration\nBody without a blank line.\n")
    for command in (["convert", "sample.md", "-o", "out"], ["relate", "out"], ["stages", "out"]):
        run(package, tmp_path, "-m", "doc2topics.cli", *command)
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    (topic,) = manifest["topics"]
    assert topic["title"] == "Duration"
    assert (tmp_path / "out" / topic["file"]).read_text().endswith("# Duration\n\nBody without a blank line.\n")


SERVE = """
import json, sys
from fastapi.testclient import TestClient
from doc2topics.api import app
with TestClient(app, base_url="http://localhost") as client:
    answers = {url: client.get(url) for url in json.loads(sys.argv[1])}
print(json.dumps({url: [a.status_code, a.text] for url, a in answers.items()}))
"""


def test_the_web_app_has_all_its_files(package, tmp_path):
    pytest.importorskip("fastapi")
    files = {f"/static/{p.name}": p.read_text(encoding="utf-8") for p in STATIC.iterdir()}
    answers = json.loads(run(package, tmp_path, "-c", SERVE, json.dumps(["/", "/api/settings", *files])))
    assert {url: status for url, (status, _) in answers.items()} == dict.fromkeys(answers, 200)
    assert answers["/"][1] == files["/static/index.html"]  # the reader
    assert "chunking.max_tokens" in answers["/api/settings"][1]  # what the settings page shows
    assert {url: answers[url][1] for url in files} == files
