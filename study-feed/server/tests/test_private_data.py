"""Your data must never get into git, whose copy is on GitHub."""

import shutil
import subprocess

import pytest
from conftest import APP

REPOSITORY = APP.parent
YOURS = ["study.db", ".env", "materials/m-1/My book.pdf", "converted/m-1/1/manifest.json", "backups/study-1.db"]


def git(folder, *command):
    return subprocess.run(["git", *command], cwd=folder, capture_output=True, text=True, timeout=60)


def test_git_shows_nothing_of_your_data(tmp_path):
    git(tmp_path, "init")
    shutil.copy(REPOSITORY / ".gitignore", tmp_path)
    for name in YOURS:
        file = tmp_path / "study-data" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("private")
    assert git(tmp_path, "status", "--porcelain", "--untracked-files=all").stdout == "?? .gitignore\n"


def test_nothing_of_your_data_is_in_this_repository():
    if git(REPOSITORY, "rev-parse").returncode:
        pytest.skip("not a git repository")
    assert git(REPOSITORY, "ls-files", "study-data").stdout == ""
    paths = [f"study-data/{name}" for name in YOURS]
    assert git(REPOSITORY, "check-ignore", *paths).stdout.splitlines() == paths
