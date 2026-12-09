"""Lexical retrieval over the FTS5 index.

Vector/hybrid fusion arrives with the embeddings milestone; v0.1.0 is
lexical-only. Queries are rebuilt into quoted terms so punctuation and FTS
operators in agent input can never produce a syntax error.
"""

from __future__ import annotations

import re
import sqlite3

_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")


def build_fts_query(query: str) -> str:
    """Turn arbitrary text into a safe FTS5 MATCH expression (OR of terms)."""
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        raise ValueError(
            "query contains no searchable terms; use timeline or prime for listings"
        )
    return " OR ".join('"{}"'.format(token.replace('"', '""')) for token in tokens)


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
