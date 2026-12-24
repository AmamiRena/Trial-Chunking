-- Long work, done one after the other by worker.py.
CREATE TABLE job (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    input TEXT NOT NULL CHECK (json_valid(input)),
    state TEXT NOT NULL DEFAULT 'waiting'
        CHECK (state IN ('waiting', 'running', 'done', 'failed', 'cancelled')),
    message TEXT,  -- how far it is, what came out, or why it failed
    cancel INTEGER NOT NULL DEFAULT 0 CHECK (cancel IN (0, 1)),  -- you want it to stop
    created_at TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT
) STRICT;
