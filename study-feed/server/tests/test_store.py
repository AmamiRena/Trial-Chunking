"""The database: its versions and copies."""

import datetime as dt
import shutil
import sqlite3
from contextlib import closing

import pytest

from app.store import db as database
from app.store.backup import back_up
from app.store.db import NAME, NewerData, changing, migrate, open_db, trying
from app.store.folder import prepare


def add_job(db, kind="read"):
    db.execute("INSERT INTO job (kind, input, created_at) VALUES (?, '{}', '2026-12-24')", (kind,))


def kinds(file):
    with closing(sqlite3.connect(file)) as db:
        return [kind for (kind,) in db.execute("SELECT kind FROM job ORDER BY id")]


@pytest.fixture
def migrations(tmp_path, monkeypatch):
    """The real migrations in a folder of their own, to which a test can add some."""
    folder = shutil.copytree(database.MIGRATIONS, tmp_path / "migrations")
    monkeypatch.setattr(database, "MIGRATIONS", folder)
    return folder


def test_a_change_is_stored_as_a_whole_or_not_at_all(data):
    with open_db(data) as db:
        with pytest.raises(sqlite3.IntegrityError), changing(db):
            add_job(db)
            add_job(db, None)
        with trying(db):
            add_job(db)
        assert kinds(data / NAME) == []


def test_a_new_version_brings_the_data_along_and_keeps_a_copy_from_before(data, migrations):
    with open_db(data) as db:
        add_job(db)
    (migrations / "0003_colour.sql").write_text("ALTER TABLE job ADD COLUMN colour TEXT;\n")
    prepare(data)
    with open_db(data) as db:
        assert [tuple(row) for row in db.execute("SELECT kind, colour FROM job")] == [("read", None)]
    (copy,) = (data / "backups").iterdir()
    assert kinds(copy) == ["read"]
    with closing(sqlite3.connect(copy)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)


def test_a_migration_that_fails_changes_nothing(data, migrations):
    (migrations / "0003_broken.sql").write_text("CREATE TABLE extra (id);\nCREATE TABLE job (id);\n")
    with pytest.raises(sqlite3.OperationalError, match="job already exists"):
        migrate(data)
    with open_db(data) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'extra'").fetchall()


def test_data_of_a_newer_version_is_left_alone(data, migrations):
    (migrations / "0002_jobs.sql").unlink()
    with pytest.raises(NewerData, match="newer version"):
        prepare(data)


def test_the_last_14_copies_are_kept(data):
    start = dt.datetime(2026, 12, 24, 23, 59, 50)
    for second in range(20):
        with open_db(data) as db:
            add_job(db, f"job {second}")
        back_up(data, start + dt.timedelta(seconds=second))
    copies = sorted((data / "backups").iterdir())
    assert [len(kinds(copy)) for copy in copies] == list(range(7, 21))
    assert copies[-1].name == "study-2026-12-25-000009.db"
