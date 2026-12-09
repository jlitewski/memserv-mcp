"""Lexical retrieval over the FTS5 index.

Queries are rebuilt into quoted terms so punctuation and FTS operators in agent
input can never produce a syntax error. Terms are Unicode-aware: accented Latin
text is passed through (unicode61 folds diacritics), and CJK runs get a prefix
operator because unicode61 keeps a CJK run as a single token.
"""

from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime, timezone

from . import vector

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_CJK_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)


def build_fts_query(query: str) -> str:
    """Turn arbitrary text into a safe FTS5 MATCH expression (OR of terms)."""
    tokens = [
        token
        for token in _TOKEN_RE.findall(query)
        if any(character.isalnum() for character in token)
    ]
    if not tokens:
        raise ValueError(
            "query contains no searchable terms; use timeline or prime for listings"
        )
    terms: list[str] = []
    for token in tokens:
        quoted = '"{}"'.format(token.replace('"', '""'))
        if _CJK_RE.search(token):
            # unicode61 indexes a contiguous CJK run as one token; prefix
            # matching finds "日本語のメモです" from "日本語".
            quoted += "*"
        terms.append(quoted)
    return " OR ".join(terms)


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))


def lexical_search(
    conn: sqlite3.Connection,
    query: str,
    namespace_ids: list[int],
    *,
    now: str,
    kinds: list[str] | None = None,
    tags: list[str] | None = None,
    retention: str = "durable",
    limit: int = 10,
) -> list[sqlite3.Row]:
    """Return live memory rows ranked by bm25 (best first)."""
    if not namespace_ids:
        return []
    match = build_fts_query(query)

    clauses = [
        "memories_fts MATCH ?",
        "m.deleted_at IS NULL",
        "(m.expires_at IS NULL OR m.expires_at > ?)",
        f"m.namespace_id IN ({_placeholders(len(namespace_ids))})",
    ]
    params: list[object] = [match, now, *namespace_ids]

    if retention != "any":
        clauses.append("m.retention = ?")
        params.append(retention)

    if kinds:
        clauses.append(f"m.kind IN ({_placeholders(len(kinds))})")
        params.extend(kinds)

    if tags:
        clauses.append(
            "m.id IN ("
            "SELECT mt.memory_id FROM memory_tags mt "
            "JOIN tags t ON t.id = mt.tag_id "
            f"WHERE t.name IN ({_placeholders(len(tags))}))"
        )
        params.extend(tags)

    params.append(limit)
    sql = (
        "SELECT m.*, n.name AS namespace_name, bm25(memories_fts) AS rank "
        "FROM memories_fts "
        "JOIN memories m ON m.id = memories_fts.rowid "
        "JOIN namespaces n ON n.id = m.namespace_id "
        "WHERE " + " AND ".join(clauses) + " "
        "ORDER BY rank ASC, m.created_at DESC "
        "LIMIT ?"
    )
    return list(conn.execute(sql, params))


def vector_search(
    conn: sqlite3.Connection,
    query_vector: list[float],
    namespace_ids: list[int],
    *,
    now: str,
    kinds: list[str] | None = None,
    tags: list[str] | None = None,
    retention: str = "durable",
    limit: int = 10,
) -> list[sqlite3.Row]:
    """KNN per partition, merged by cosine distance, then filtered."""
    if not namespace_ids:
        return []
    k = max(limit * 3, limit)
    distances: dict[int, float] = {}
    for namespace_id in namespace_ids:
        for memory_id, distance in vector.knn(
            conn, query_vector, namespace_id, k
        ):
            if distance is None or not math.isfinite(float(distance)):
                continue
            current = distances.get(memory_id)
            if current is None or float(distance) < current:
                distances[memory_id] = float(distance)
    if not distances:
        return []

    ids = list(distances)
    clauses = [
        f"m.id IN ({_placeholders(len(ids))})",
        "m.deleted_at IS NULL",
        "m.embedding_state = 'ok'",
        "(m.expires_at IS NULL OR m.expires_at > ?)",
        f"m.namespace_id IN ({_placeholders(len(namespace_ids))})",
    ]
    params: list[object] = [*ids, now, *namespace_ids]
    if retention != "any":
        clauses.append("m.retention = ?")
        params.append(retention)
    if kinds:
        clauses.append(f"m.kind IN ({_placeholders(len(kinds))})")
        params.extend(kinds)
    if tags:
        clauses.append(
            "m.id IN ("
            "SELECT mt.memory_id FROM memory_tags mt "
            "JOIN tags t ON t.id = mt.tag_id "
            f"WHERE t.name IN ({_placeholders(len(tags))}))"
        )
        params.extend(tags)

    rows = list(
        conn.execute(
            "SELECT m.*, n.name AS namespace_name FROM memories m "
            "JOIN namespaces n ON n.id = m.namespace_id "
            "WHERE " + " AND ".join(clauses),
            params,
        )
    )
    by_id = {int(row["id"]): row for row in rows}
    ordered = [
        by_id[memory_id]
        for memory_id in sorted(distances, key=lambda mid: distances[mid])
        if memory_id in by_id
    ]
    return ordered[:limit]


def rrf_fuse(
    lexical_rows: list[sqlite3.Row],
    vector_rows: list[sqlite3.Row],
) -> list[tuple[sqlite3.Row, float]]:
    """Reciprocal Rank Fusion with an importance/recency boost and trust penalty."""
    if not lexical_rows and not vector_rows:
        return []

    scores: dict[int, float] = {}
    rows: dict[int, sqlite3.Row] = {}
    for rank, row in enumerate(lexical_rows, start=1):
        memory_id = int(row["id"])
        rows[memory_id] = row
        scores[memory_id] = scores.get(memory_id, 0.0) + 1.0 / (60 + rank)
    for rank, row in enumerate(vector_rows, start=1):
        memory_id = int(row["id"])
        rows[memory_id] = row
        scores[memory_id] = scores.get(memory_id, 0.0) + 1.0 / (60 + rank)

    now = datetime.now(timezone.utc)
    for memory_id, score in list(scores.items()):
        row = rows[memory_id]
        try:
            created = datetime.fromisoformat(
                str(row["created_at"]).replace("Z", "+00:00")
            )
            age_days = max(0.0, (now - created).total_seconds() / 86400.0)
        except ValueError:
            age_days = 0.0
        boost = 1.0 + 0.15 * float(row["importance"]) * math.exp(-age_days / 30.0)
        penalty = 0.8 if row["flagged"] or row["trust"] == "external" else 1.0
        access_boost = 1.0 + min(int(row["access_count"]), 10) * 0.001
        scores[memory_id] = score * boost * penalty * access_boost

    ordered = sorted(scores, key=lambda memory_id: scores[memory_id], reverse=True)
    return [(rows[memory_id], scores[memory_id]) for memory_id in ordered]

