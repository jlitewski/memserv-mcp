from __future__ import annotations

import pytest

pytest.importorskip("sqlite_vec")

from memserv import db, vector


def make_conn():
    conn = db.connect(":memory:")
    vector.load_extension(conn)
    conn.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY, deleted_at TEXT)")
    return conn


def test_vec_schema_roundtrip() -> None:
    conn = make_conn()
    try:
        vector.ensure_schema(conn, 4)
        vector.upsert(conn, 1, 10, [1.0, 0.0, 0.0, 0.0])
        vector.upsert(conn, 2, 10, [0.0, 1.0, 0.0, 0.0])
        vector.upsert(conn, 3, 20, [1.0, 0.0, 0.0, 0.0])

        hits = vector.knn(conn, [1.0, 0.0, 0.0, 0.0], 10, 5)
        assert [memory_id for memory_id, _ in hits] == [1, 2]
        assert hits[0][1] == pytest.approx(0.0)

        partition = vector.knn(conn, [1.0, 0.0, 0.0, 0.0], 20, 5)
        assert [memory_id for memory_id, _ in partition] == [3]

        assert vector.count(conn) == 3
        vector.upsert(conn, 1, 10, [0.0, 0.0, 1.0, 0.0])
        assert vector.count(conn) == 3
        refreshed = vector.knn(conn, [0.0, 0.0, 1.0, 0.0], 10, 5)
        assert refreshed[0][0] == 1

        vector.delete(conn, 2)
        assert vector.count(conn) == 2
    finally:
        conn.close()


def test_purge_missing_vectors() -> None:
    conn = make_conn()
    try:
        vector.ensure_schema(conn, 2)
        conn.execute("INSERT INTO memories(id, deleted_at) VALUES (1, NULL)")
        conn.execute("INSERT INTO memories(id, deleted_at) VALUES (2, 'now')")
        vector.upsert(conn, 1, 1, [1.0, 0.0])
        vector.upsert(conn, 2, 1, [0.0, 1.0])
        vector.upsert(conn, 3, 1, [0.5, 0.5])

        removed = vector.purge_missing(conn)
        assert removed == 2
        assert [mid for mid, _ in vector.knn(conn, [1.0, 0.0], 1, 5)] == [1]
    finally:
        conn.close()
