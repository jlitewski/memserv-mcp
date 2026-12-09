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


def query_tokens(query: str) -> list[str]:
    """Return the searchable tokens used for a query."""
    return [
        token
        for token in _TOKEN_RE.findall(query)
        if any(character.isalnum() for character in token)
    ]


def build_fts_query(query: str, match: str = "any") -> str:
    """Turn arbitrary text into a safe FTS5 MATCH expression.

    ``match="any"`` joins terms with OR (the forgiving default); ``match="all"``
    requires every term, which removes one-common-word noise from multi-word
    queries.
    """
    if match not in ("any", "all"):
        raise ValueError("match must be any or all")
    tokens = query_tokens(query)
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
    return (" AND " if match == "all" else " OR ").join(terms)


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))


def _base_filters(
    namespace_ids: list[int],
    *,
    now: str,
    kinds: list[str] | None,
    tags: list[str] | None,
    retention: str,
    as_of: str | None = None,
) -> tuple[list[str], list[object]]:
    if as_of is None:
        clauses = [
            "m.deleted_at IS NULL",
            "(m.expires_at IS NULL OR m.expires_at > ?)",
            f"m.namespace_id IN ({_placeholders(len(namespace_ids))})",
        ]
        params: list[object] = [now, *namespace_ids]
    else:
        # Reconstruct visibility at an instant: created by then, not deleted by
        # then, and not expired by then. Tombstones keep the rows for this.
        clauses = [
            "m.created_at <= ?",
            "(m.deleted_at IS NULL OR m.deleted_at > ?)",
            "(m.expires_at IS NULL OR m.expires_at > ?)",
            f"m.namespace_id IN ({_placeholders(len(namespace_ids))})",
        ]
        params = [as_of, as_of, as_of, *namespace_ids]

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
    return clauses, params


def _cjk_tokens(query: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(query)
        if _CJK_RE.search(token) and any(character.isalnum() for character in token)
    ]


def _like_pattern(token: str) -> str:
    escaped = (
        token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


def _cjk_infix_search(
    conn: sqlite3.Connection,
    tokens: list[str],
    clauses: list[str],
    params: list[object],
    exclude_ids: list[int],
    limit: int,
    match: str = "any",
) -> list[sqlite3.Row]:
    """Bounded substring fallback for CJK, which unicode61 indexes as one token."""
    if limit < 1 or not tokens:
        return []
    matches = []
    like_params: list[object] = []
    for token in tokens:
        pattern = _like_pattern(token)
        matches.append(
            "(m.content LIKE ? ESCAPE '\\' OR m.summary LIKE ? ESCAPE '\\')"
        )
        like_params.extend([pattern, pattern])

    combination = " AND " if match == "all" else " OR "
    where = [*clauses, "(" + combination.join(matches) + ")"]
    query_params: list[object] = [*params, *like_params]
    if exclude_ids:
        where.append(f"m.id NOT IN ({_placeholders(len(exclude_ids))})")
        query_params.extend(exclude_ids)
    query_params.append(limit)
    sql = (
        "SELECT m.*, n.name AS namespace_name FROM memories m "
        "JOIN namespaces n ON n.id = m.namespace_id "
        "WHERE " + " AND ".join(where) + " "
        "ORDER BY m.importance DESC, m.created_at DESC, m.id DESC LIMIT ?"
    )
    return list(conn.execute(sql, query_params))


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
    match: str = "any",
) -> list[sqlite3.Row]:
    """Return live memory rows ranked by bm25 (best first)."""
    if not namespace_ids:
        return []
    match_expression = build_fts_query(query, match)

    clauses, params = _base_filters(
        namespace_ids,
        now=now,
        kinds=kinds,
        tags=tags,
        retention=retention,
    )
    sql = (
        "SELECT m.*, n.name AS namespace_name, bm25(memories_fts) AS rank "
        "FROM memories_fts "
        "JOIN memories m ON m.id = memories_fts.rowid "
        "JOIN namespaces n ON n.id = m.namespace_id "
        "WHERE " + " AND ".join(["memories_fts MATCH ?", *clauses]) + " "
        "ORDER BY rank ASC, m.created_at DESC, m.id DESC "
        "LIMIT ?"
    )
    rows = list(conn.execute(sql, [match_expression, *params, limit]))

    # CJK has no word boundaries, so unicode61 stores a whole run as one token.
    # Fill the remaining result budget with a bounded substring scan.
    cjk = _cjk_tokens(query)
    if cjk and len(rows) < limit:
        rows.extend(
            _cjk_infix_search(
                conn,
                cjk,
                clauses,
                params,
                [int(row["id"]) for row in rows],
                limit - len(rows),
                match,
            )
        )
    return rows


def lexical_count(
    conn: sqlite3.Connection,
    query: str,
    namespace_ids: list[int],
    *,
    now: str,
    kinds: list[str] | None = None,
    tags: list[str] | None = None,
    retention: str = "durable",
    match: str = "any",
) -> int:
    """Count all live rows matching a lexical query (before paging)."""
    if not namespace_ids:
        return 0
    match_expression = build_fts_query(query, match)
    clauses, params = _base_filters(
        namespace_ids,
        now=now,
        kinds=kinds,
        tags=tags,
        retention=retention,
    )
    fts_sql = (
        "SELECT m.id FROM memories_fts "
        "JOIN memories m ON m.id = memories_fts.rowid "
        "WHERE " + " AND ".join(["memories_fts MATCH ?", *clauses])
    )
    cjk = _cjk_tokens(query)
    if not cjk:
        row = conn.execute(
            f"SELECT COUNT(*) FROM ({fts_sql})", [match_expression, *params]
        ).fetchone()
        return int(row[0])

    matches = []
    like_params: list[object] = []
    for token in cjk:
        pattern = _like_pattern(token)
        matches.append(
            "(m.content LIKE ? ESCAPE '\\' OR m.summary LIKE ? ESCAPE '\\')"
        )
        like_params.extend([pattern, pattern])
    combination = " AND " if match == "all" else " OR "
    infix_sql = (
        "SELECT m.id FROM memories m WHERE "
        + " AND ".join([*clauses, "(" + combination.join(matches) + ")"])
    )
    row = conn.execute(
        f"SELECT COUNT(*) FROM ({fts_sql} UNION {infix_sql})",
        [match_expression, *params, *params, *like_params],
    ).fetchone()
    return int(row[0])


def row_contains_all(row: sqlite3.Row, tokens: list[str]) -> bool:
    """Whether a row's content or summary contains every query token."""
    haystack = f"{row['content']}\n{row['summary'] or ''}".casefold()
    return all(token.casefold() in haystack for token in tokens)


def _term_filter(tokens: list[str], match: str) -> tuple[str, list[object]]:
    if match not in ("any", "all"):
        raise ValueError("match must be any or all")
    matches = []
    params: list[object] = []
    for token in tokens:
        pattern = _like_pattern(token)
        matches.append(
            "(m.content LIKE ? ESCAPE '\\' OR m.summary LIKE ? ESCAPE '\\')"
        )
        params.extend([pattern, pattern])
    combination = " AND " if match == "all" else " OR "
    return "(" + combination.join(matches) + ")", params


def as_of_search(
    conn: sqlite3.Connection,
    query: str,
    namespace_ids: list[int],
    *,
    at: str,
    kinds: list[str] | None = None,
    tags: list[str] | None = None,
    retention: str = "durable",
    limit: int = 10,
    match: str = "any",
) -> list[sqlite3.Row]:
    """Historical lexical scan that can see rows deleted after ``at``.

    The FTS index only holds live rows, so point-in-time recall deliberately
    scans memory rows instead. It is an audit path, not the hot search path.
    """
    if not namespace_ids:
        return []
    tokens = query_tokens(query)
    if not tokens:
        raise ValueError(
            "query contains no searchable terms; use timeline or prime for listings"
        )
    clauses, params = _base_filters(
        namespace_ids,
        now=at,
        kinds=kinds,
        tags=tags,
        retention=retention,
        as_of=at,
    )
    term_sql, term_params = _term_filter(tokens, match)
    sql = (
        "SELECT m.*, n.name AS namespace_name FROM memories m "
        "JOIN namespaces n ON n.id = m.namespace_id "
        "WHERE " + " AND ".join([*clauses, term_sql]) + " "
        "ORDER BY m.importance DESC, m.created_at DESC, m.id DESC LIMIT ?"
    )
    return list(conn.execute(sql, [*params, *term_params, limit]))


def as_of_count(
    conn: sqlite3.Connection,
    query: str,
    namespace_ids: list[int],
    *,
    at: str,
    kinds: list[str] | None = None,
    tags: list[str] | None = None,
    retention: str = "durable",
    match: str = "any",
) -> int:
    if not namespace_ids:
        return 0
    tokens = query_tokens(query)
    if not tokens:
        raise ValueError(
            "query contains no searchable terms; use timeline or prime for listings"
        )
    clauses, params = _base_filters(
        namespace_ids,
        now=at,
        kinds=kinds,
        tags=tags,
        retention=retention,
        as_of=at,
    )
    term_sql, term_params = _term_filter(tokens, match)
    row = conn.execute(
        "SELECT COUNT(*) FROM memories m WHERE "
        + " AND ".join([*clauses, term_sql]),
        [*params, *term_params],
    ).fetchone()
    return int(row[0])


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
        for memory_id in sorted(
            distances, key=lambda mid: (distances[mid], mid)
        )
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

