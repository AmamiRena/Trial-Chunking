"""The files you add."""

from __future__ import annotations

from pathlib import PurePath
from typing import Literal

from pydantic import field_validator

from .records import Id, Record, Text

UPLOADS = {".pdf": "PDF", ".html": "HTML", ".htm": "HTML", ".epub": "EPUB"}
Holds = Literal["reading", "questions", "solutions", "syllabus"]


class Material(Record):
    """Stored once, even if an exam, a book and a topic all use it."""

    id: Id
    file: Text
    holds: Holds

    @field_validator("file")
    @classmethod
    def _can_be_read(cls, file: str) -> str:
        if PurePath(file).suffix.lower() not in UPLOADS:
            raise ValueError("should be a PDF, HTML or EPUB file")
        return file

    @property
    def format(self) -> str:
        return UPLOADS[PurePath(self.file).suffix.lower()]


class StoredMaterial(Material):
    sha256: str
    size: int
    added_at: str
