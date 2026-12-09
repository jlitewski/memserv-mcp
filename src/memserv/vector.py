"""sqlite-vec storage helpers.

The extension and the vec0 table are both lazy: the default install never
loads either. All functions assume the extension is already loaded on the
connection.
"""

from __future__ import annotations

import sqlite3
from typing import Sequence

VECTOR_TABLE = "memory_vecs"


class VectorError(RuntimeError):
    pass


def load_extension(conn: sqlite3.Connection) -> None:
    try:
        import sqlite_vec
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise VectorError(
            "sqlite-vec is required for vector search; install "
            "memserv-mcp[embeddings-local] or memserv-mcp[embeddings-openai]"
        ) from exc
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


def serialize(vector: Sequence[float]) -> bytes:
    try:
        from sqlite_vec import serialize_float32
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise VectorError("sqlite-vec is not installed") from exc
    return serialize_float32([float(value) for value in vector])


def table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (VECTOR_TABLE,),
    ).fetchone()
    return row is not None


def ensure_schema(conn: sqlite3.Connection, dim: int) -> None:
    if dim <= 0:
        raise VectorError(f"invalid embedding dimension {dim}")
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS memory_vecs USING vec0("
        "memory_id INTEGER PRIMARY KEY, "
        "namespace_id INTEGER PARTITION KEY, "
        f"embedding float[{int(dim)}] distance_metric=cosine)"
    )


def drop_schema(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS memory_vecs")


def upsert(
    conn: sqlite3.Connection,
    memory_id: int,
    namespace_id: int,
    embedding: Sequence[float],
) -> None:
    # vec0 rejects INSERT OR REPLACE; delete then insert is the safe refresh.
    delete(conn, memory_id)
    conn.execute(
        "INSERT INTO memory_vecs(memory_id, namespace_id, embedding) VALUES(?,?,?)",
        (int(memory_id), int(namespace_id), serialize(embedding)),
    )


def delete(conn: sqlite3.Connection, memory_id: int) -> None:
    conn.execute("DELETE FROM memory_vecs WHERE memory_id = ?", (int(memory_id),))


def delete_many(conn: sqlite3.Connection, memory_ids: Sequence[int]) -> None:
    if not memory_ids:
        return
    placeholders = ",".join("?" for _ in memory_ids)
    conn.execute(
        f"DELETE FROM memory_vecs WHERE memory_id IN ({placeholders})",
        [int(memory_id) for memory_id in memory_ids],
    )


def knn(
    conn: sqlite3.Connection,
    embedding: Sequence[float],
    namespace_id: int,
    k: int,
) -> list[tuple[int, float | None]]:
    rows = conn.execute(
        "SELECT memory_id, distance FROM memory_vecs "
        "WHERE embedding MATCH ? AND k = ? AND namespace_id = ? "
        "ORDER BY distance",
        (serialize(embedding), int(k), int(namespace_id)),
    )
    return [(int(row[0]), row[1]) for row in rows]


def count(conn: sqlite3.Connection) -> int:
    if not table_exists(conn):
        return 0
    return int(conn.execute("SELECT COUNT(*) FROM memory_vecs").fetchone()[0])


def purge_missing(conn: sqlite3.Connection) -> int:
    if not table_exists(conn):
        return 0
    cursor = conn.execute(
        "DELETE FROM memory_vecs WHERE memory_id NOT IN ("
        "SELECT id FROM memories WHERE deleted_at IS NULL)"
    )
    return max(0, cursor.rowcount)
