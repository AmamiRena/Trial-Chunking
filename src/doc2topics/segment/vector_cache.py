"""Vectors of texts that were embedded once: ``.cache/vectors-<provider>-<model>.sqlite``, a file for each model.

A vector is found again by the exact text it was made from. So it doesn't matter which stage asks for it, or how the
document was split at the time. Each batch is stored in one step: a run that is interrupted has lost only the last one.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

import numpy as np

from ..evidence import digest
from .windows import unit_rows

log = logging.getLogger(__name__)

# What a stored vector is: of length 1, and made as for a text that is searched (some models have another way for the
# question). For a text that is too long for the model, it is the average of its pieces. Raised when that changes.
SCHEMA = 1


class VectorCache:
    """``path``: None keeps the vectors in memory only. ``model``: provider and name."""

    def __init__(self, path: Path | None, *model: str):
        self._path, self._model = path, model
        self._known: dict[str, np.ndarray] = {}
        self._earlier: dict[str, np.ndarray] | None = None
        if path and path.exists():
            try:
                with closing(self._open()) as db:
                    db.execute("SELECT count(*) FROM vectors").fetchone()
            except sqlite3.DatabaseError as e:
                aside = path.with_name(path.name + ".damaged")
                path.replace(aside)
                log.warning("%s can't be read (%s), so its texts are embedded again. It is kept as %s", path.name, e, aside.name)

    def _open(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._path)
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS about (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        return db

    def _key(self, text: str) -> str:
        return digest(SCHEMA, *self._model, text)

    def get(self, texts: Iterable[str]) -> dict[str, np.ndarray]:
        """Those that are known."""
        texts = list(texts)
        keys = {self._key(t): t for t in texts if t not in self._known}
        if keys and self._path and self._path.exists():
            with closing(self._open()) as db:
                for some in (list(keys)[i : i + 500] for i in range(0, len(keys), 500)):
                    found = db.execute(f"SELECT key, vector FROM vectors WHERE key IN ({', '.join('?' * len(some))})", some)
                    self._known.update((keys[key], np.frombuffer(data, dtype=np.float32)) for key, data in found)
        earlier = {t: v for t in keys.values() if t not in self._known and (v := self._from_earlier_version(t)) is not None}
        if earlier:
            self.put(earlier)
        return {t: self._known[t] for t in texts if t in self._known}

    def put(self, vectors: dict[str, np.ndarray]) -> None:
        self._known.update(vectors)
        if self._path:
            with closing(self._open()) as db, db:  # all of them or none
                rows = ((self._key(t), v.astype(np.float32).tobytes()) for t, v in vectors.items())
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)

    @property
    def dimension(self) -> int | None:
        if self._known:
            return len(next(iter(self._known.values())))
        if self._path and self._path.exists():
            with closing(self._open()) as db:
                row = db.execute("SELECT length(vector) FROM vectors LIMIT 1").fetchone()
            return row[0] // 4 if row else None
        return None

    def keep_only(self, revision: str | None) -> bool:
        """Drop the vectors if they are known to be from another revision of the model, as they can't be compared with
        its own; returns whether that was so."""
        if not (revision and self._path):
            return False
        with closing(self._open()) as db, db:
            noted = db.execute("SELECT value FROM about WHERE name = 'revision'").fetchone()
            db.execute("INSERT OR REPLACE INTO about VALUES ('revision', ?)", (revision,))
            if not noted or noted[0] == revision:
                return False
            db.execute("DELETE FROM vectors")
        self._known, self._earlier = {}, {}
        log.info("The model has changed since the stored vectors were made, so they aren't used any more")
        return True

    def _from_earlier_version(self, text: str) -> np.ndarray | None:
        """One file held the vectors of the last run, under other names: ``vectors-<provider>-<model>.npz``."""
        if self._earlier is None:
            self._earlier = {}
            file = self._path.with_suffix(".npz") if self._path else None
            if file and file.exists():
                try:
                    with np.load(file, allow_pickle=False) as data:
                        keys, vectors = data["keys"].tolist(), unit_rows(data["vectors"].astype(np.float32))
                    if np.isfinite(vectors).all() and self.dimension in (None, vectors.shape[1]):
                        self._earlier = dict(zip(keys, vectors, strict=True))
                except Exception as e:
                    log.warning("Ignoring %s, which can't be read: %s", file.name, e)
        return self._earlier.get(hashlib.sha1(text.encode()).hexdigest())
