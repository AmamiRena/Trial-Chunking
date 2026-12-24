-- A goal as app/domain/goals.py describes it. Which files it uses is in goal_material.
CREATE TABLE goal (
    id TEXT PRIMARY KEY,
    record TEXT NOT NULL CHECK (json_valid(record)),
    revision INTEGER NOT NULL DEFAULT 1,  -- one higher after each change, so that an outdated window is noticed
    created_at TEXT NOT NULL,
    archived_at TEXT
) STRICT;

-- The exams you added with the form. The prepared ones are files in profiles/.
CREATE TABLE profile (
    id TEXT PRIMARY KEY,
    record TEXT NOT NULL CHECK (json_valid(record))
) STRICT;

-- Your files. Each is stored once, in materials/<id>/.
CREATE TABLE material (
    id TEXT PRIMARY KEY,
    file TEXT NOT NULL,
    holds TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    added_at TEXT NOT NULL
) STRICT;

CREATE TABLE goal_material (
    goal_id TEXT NOT NULL REFERENCES goal (id) ON DELETE CASCADE,
    material_id TEXT NOT NULL REFERENCES material (id),
    position INTEGER NOT NULL,
    PRIMARY KEY (goal_id, material_id)
) STRICT;
