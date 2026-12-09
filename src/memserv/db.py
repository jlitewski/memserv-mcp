"""SQLite connection factory and migration runner."""

from __future__ import annotations

import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
SCHEMA_VERSION_KEY = "schema_version"


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with the pragmas memserv depends on.

    ``isolation_level=None`` puts transactions under explicit control, so
    writers can use ``BEGIN IMMEDIATE`` without sqlite3 silently wrapping
    statements in a deferred transaction.
    """
    path = str(db_path)
    if path != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        str(Path(path).expanduser()) if path != ":memory:" else path,
        timeout=5.0,
        isolation_level=None,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _ensure_meta(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )


def schema_version(conn: sqlite3.Connection) -> int:
    _ensure_meta(conn)
    row = conn.execute(
        "SELECT value FROM meta WHERE key = ?", (SCHEMA_VERSION_KEY,)
    ).fetchone()
    return int(row["value"]) if row else 0


def _migration_files() -> list[tuple[int, Path]]:
    files: list[tuple[int, Path]] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        prefix = path.name.split("_", 1)[0]
        if not prefix.isdigit():
            raise ValueError(f"migration filename has no numeric prefix: {path.name}")
        files.append((int(prefix), path))
    return files


def latest_version() -> int:
    """Highest migration version available to this build."""
    return max((version for version, _ in _migration_files()), default=0)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations in order; returns the resulting version."""
    current = schema_version(conn)
    for version, path in _migration_files():
        if version <= current:
            continue
        sql = path.read_text(encoding="utf-8")
        # executescript() commits any open transaction first, so the BEGIN/COMMIT
        # is embedded to keep schema + version update atomic.
        script = (
            f"BEGIN IMMEDIATE;\n{sql}\n"
            "INSERT INTO meta(key, value) VALUES('schema_version', "
            f"'{int(version)}') "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value;\nCOMMIT;"
        )
        try:
            conn.executescript(script)
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        current = version
    return current
