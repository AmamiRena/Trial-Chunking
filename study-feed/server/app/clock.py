"""The date and the time."""

from __future__ import annotations

import datetime as dt
import os


def today() -> dt.date:
    """The date on this computer. Tests set another one."""
    fixed = os.environ.get("STUDY_FEED_TODAY")
    return dt.date.fromisoformat(fixed) if fixed else dt.date.today()


def now() -> str:
    """For the database: always UTC."""
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
