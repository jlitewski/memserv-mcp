"""Consolidation, exact-hash housekeeping, and similarity helpers.

Startup housekeeping only merges exact duplicates (bounded and time-boxed).
Near-duplicate merging is always explicit through `consolidate(dry_run=True)`.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import TYPE_CHECKING, Sequence

from . import vector
from .models import ConsolidationCluster, ConsolidationResult

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .repo import Repository

logger = logging.getLogger("memserv.lifecycle")

NEAR_DUPLICATE_THRESHOLD = 0.85
STARTUP_DEDUPE_LIMIT = 500
STARTUP_DEDUPE_SECONDS = 2.0
MAX_CONSOLIDATE_LIMIT = 500
DIFF_CHARS = 4000
TRUST_RANK = {"external": 0, "agent": 1, "user": 2}
RANK_TRUST = {rank: trust for trust, rank in TRUST_RANK.items()}

_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def normalize(text: str) -> str:
    return " ".join(_NON_ALNUM.sub(" ", text.lower()).split())


def _content_hash(text: str) -> str:
    return sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _trigrams(text: str) -> set[str]:
    normalized = normalize(text)
    if not normalized:
        return set()
    if len(normalized) < 3:
        return {normalized}
    padded = f" {normalized} "
    return {padded[index : index + 3] for index in range(len(padded) - 2)}


def trigram_similarity(left: str, right: str) -> float:
    return _jaccard(_trigrams(left), _trigrams(right))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _similarity(
    primary: sqlite3.Row,
    other: sqlite3.Row,
    vectors: dict[int, list[float]],
    grams: dict[int, set[str]],
) -> tuple[float, str]:
    if primary["content_hash"] == other["content_hash"]:
        return 1.0, "exact"
    left = vectors.get(int(primary["id"]))
    right = vectors.get(int(other["id"]))
    if left is not None and right is not None:
        return vector.cosine_similarity(left, right), "vector"
    return (
        _jaccard(grams[int(primary["id"])], grams[int(other["id"])]),
        "trigram",
    )


@dataclass(slots=True)
class _Merge:
    primary_uid: str
    loser_uids: list[str]
    expected_hashes: dict[str, str]
    merged_content: str
    merged_summary: str | None
    merged_tags: list[str]
    importance: float
    confidence: float
    trust: str
    flagged: bool


def _fetch_candidates(
    repo: "Repository", scope: str, limit: int
) -> tuple[
    list[sqlite3.Row],
    dict[int, list[str]],
    dict[int, list[float]],
    bool,
]:
    conn = repo.connection()
    namespace_ids = repo.read_scope_ids(scope)
    if not namespace_ids:
        return [], {}, {}, False
    placeholders = ",".join("?" for _ in namespace_ids)
    rows = list(
        conn.execute(
            "SELECT m.*, n.name AS namespace_name FROM memories m "
            "JOIN namespaces n ON n.id = m.namespace_id "
            "WHERE m.deleted_at IS NULL AND m.retention = 'durable' "
            "AND (m.expires_at IS NULL OR m.expires_at > ?) "
            f"AND m.namespace_id IN ({placeholders}) "
            "ORDER BY m.importance DESC, m.created_at ASC, m.id ASC LIMIT ?",
            [now_iso(), *namespace_ids, limit],
        )
    )
    tags = repo._tags_for(conn, [int(row["id"]) for row in rows])
    vectors: dict[int, list[float]] = {}
    if repo.embedding.active and repo.embedding.dim:
        for row in rows:
            if row["embedding_state"] != "ok":
                continue
            embedding = vector.get_embedding(
                conn, int(row["id"]), int(repo.embedding.dim)
            )
            if embedding is not None:
                vectors[int(row["id"])] = embedding
    return rows, tags, vectors, len(rows) == limit


def _cluster(
    rows: Sequence[sqlite3.Row],
    vectors: dict[int, list[float]],
) -> list[tuple[list[sqlite3.Row], float, str]]:
    clusters: list[tuple[list[sqlite3.Row], float, str]] = []
    grams = {int(row["id"]): _trigrams(row["content"]) for row in rows}
    used: set[int] = set()
    for index, primary in enumerate(rows):
        primary_id = int(primary["id"])
        if primary_id in used:
            continue
        members = [primary]
        used.add(primary_id)
        similarities: list[float] = []
        methods: set[str] = set()
        for other in rows[index + 1 :]:
            other_id = int(other["id"])
            if other_id in used:
                continue
            if other["namespace_id"] != primary["namespace_id"]:
                continue
            if other["kind"] != primary["kind"]:
                continue
            if other["slot_key"] != primary["slot_key"]:
                continue
            if other["retention"] != primary["retention"]:
                continue
            similarity, method = _similarity(primary, other, vectors, grams)
            if method != "exact" and similarity < NEAR_DUPLICATE_THRESHOLD:
                continue
            members.append(other)
            used.add(other_id)
            similarities.append(similarity)
            methods.add(method)
        if len(members) < 2:
            continue
        if all(method == "exact" for method in methods):
            cluster_method = "exact"
        elif "vector" in methods:
            cluster_method = "vector"
        else:
            cluster_method = "trigram"
        clusters.append((members, min(similarities), cluster_method))
    return clusters


def _caps(text: str) -> str:
    return text if len(text) <= DIFF_CHARS else text[:DIFF_CHARS].rstrip() + "…"


def _build_plan(
    members: Sequence[sqlite3.Row],
    tags: dict[int, list[str]],
    similarity: float,
    method: str,
) -> tuple[ConsolidationCluster, _Merge]:
    primary = members[0]
    primary_id = int(primary["id"])

    content_choice = max(
        members, key=lambda row: len(normalize(row["content"]))
    )
    merged_content = content_choice["content"]
    summaries = [row["summary"] for row in members if row["summary"]]
    merged_summary = primary["summary"] or (
        max(summaries, key=len) if summaries else None
    )
    merged_tags = sorted(
        {
            tag
            for row in members
            for tag in tags.get(int(row["id"]), [])
        }
    )
    importance = max(float(row["importance"]) for row in members)
    confidence = max(float(row["confidence"]) for row in members)
    trust = RANK_TRUST[
        max(TRUST_RANK.get(str(row["trust"]), 1) for row in members)
    ]
    flagged = any(bool(row["flagged"]) for row in members)

    before_content = "\n\n---\n\n".join(
        dict.fromkeys(row["content"] for row in members)
    )
    cluster = ConsolidationCluster(
        primary_uid=primary["uid"],
        before_content=_caps(before_content),
        merged_content=_caps(merged_content),
        before_tags=list(tags.get(primary_id, [])),
        after_tags=merged_tags,
        loser_uids=[row["uid"] for row in members[1:]],
        similarity=float(similarity),
        method=method,  # type: ignore[arg-type]
    )
    return cluster, _Merge(
        primary_uid=primary["uid"],
        loser_uids=cluster.loser_uids,
        expected_hashes={
            row["uid"]: row["content_hash"] for row in members
        },
        merged_content=merged_content,
        merged_summary=merged_summary,
        merged_tags=merged_tags,
        importance=importance,
        confidence=confidence,
        trust=trust,
        flagged=flagged,
    )


def _apply_merge(repo: "Repository", merge: _Merge) -> bool:
    conn = repo.connection()
    primary = repo._fetch_uid(conn, merge.primary_uid)
    if primary is None or primary["deleted_at"] is not None:
        return False
    losers = [
        row
        for uid in merge.loser_uids
        if (row := repo._fetch_uid(conn, uid)) is not None
        and row["deleted_at"] is None
    ]
    if not losers:
        return False

    needs_embedding = False

    with repo._write() as write_conn:
        primary = repo._fetch_uid(write_conn, merge.primary_uid)
        if primary is None or primary["deleted_at"] is not None:
            return False
        losers = [
            row
            for uid in merge.loser_uids
            if (row := repo._fetch_uid(write_conn, uid)) is not None
            and row["deleted_at"] is None
        ]
        if not losers:
            return False

        for row in (primary, *losers):
            expected = merge.expected_hashes.get(row["uid"])
            if expected is not None and row["content_hash"] != expected:
                return False

        primary_id = int(primary["id"])
        loser_ids = [int(loser["id"]) for loser in losers]
        new_hash = _content_hash(merge.merged_content)
        excluded = [primary_id, *loser_ids]
        placeholders = ",".join("?" for _ in excluded)
        conflict = write_conn.execute(
            "SELECT uid FROM memories WHERE namespace_id = ? AND retention = ? "
            "AND content_hash = ? AND deleted_at IS NULL "
            f"AND id NOT IN ({placeholders}) LIMIT 1",
            (
                int(primary["namespace_id"]),
                primary["retention"],
                new_hash,
                *excluded,
            ),
        ).fetchone()
        if conflict is not None:
            return False

        content_changed = normalize(primary["content"]) != normalize(
            merge.merged_content
        )
        fts_changed = (
            primary["content"] != merge.merged_content
            or primary["summary"] != merge.merged_summary
        )
        timestamp = now_iso()
        try:
            metadata = json.loads(primary["metadata"] or "{}")
        except json.JSONDecodeError:
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        previous = metadata.get("consolidated_from")
        if not isinstance(previous, list):
            previous = []
        metadata["consolidated_from"] = list(
            dict.fromkeys([*previous, *merge.loser_uids])
        )
        metadata["consolidated_at"] = timestamp

        # Losers go first: the survivor may take over a loser's content hash,
        # and the live unique hash index must not see both rows at once.
        for loser in losers:
            loser_id = int(loser["id"])
            # Re-point edges at the surviving memory, then drop the old ones.
            write_conn.execute(
                "INSERT OR IGNORE INTO edges(from_id, to_id, relation, weight) "
                "SELECT ?, to_id, relation, weight FROM edges "
                "WHERE from_id = ? AND to_id NOT IN (?, ?)",
                (primary_id, loser_id, primary_id, loser_id),
            )
            write_conn.execute(
                "INSERT OR IGNORE INTO edges(from_id, to_id, relation, weight) "
                "SELECT from_id, ?, relation, weight FROM edges "
                "WHERE to_id = ? AND from_id NOT IN (?, ?)",
                (primary_id, loser_id, primary_id, loser_id),
            )
            write_conn.execute(
                "DELETE FROM edges WHERE from_id = ? OR to_id = ?",
                (loser_id, loser_id),
            )
            write_conn.execute(
                "DELETE FROM memories_fts WHERE rowid = ?", (loser_id,)
            )
            repo.embedding.delete(write_conn, loser_id)
            write_conn.execute(
                "UPDATE memories SET deleted_at = ?, delete_reason = 'consolidated', "
                "superseded_by = ?, updated_at = ? WHERE id = ?",
                (timestamp, primary_id, timestamp, loser_id),
            )

        write_conn.execute(
            "UPDATE memories SET content = ?, content_hash = ?, summary = ?, "
            "importance = ?, confidence = ?, trust = ?, flagged = ?, "
            "metadata = ?, policy_ver = NULL, updated_at = ? WHERE id = ?",
            (
                merge.merged_content,
                new_hash,
                merge.merged_summary,
                merge.importance,
                merge.confidence,
                merge.trust,
                1 if merge.flagged else 0,
                json.dumps(metadata),
                timestamp,
                primary_id,
            ),
        )
        repo._set_tags(write_conn, primary_id, merge.merged_tags)

        if fts_changed:
            write_conn.execute(
                "DELETE FROM memories_fts WHERE rowid = ?", (primary_id,)
            )
            write_conn.execute(
                "INSERT INTO memories_fts(rowid, uid, content, summary) "
                "VALUES(?,?,?,?)",
                (
                    primary_id,
                    primary["uid"],
                    merge.merged_content,
                    merge.merged_summary,
                ),
            )
        if content_changed:
            repo.embedding.delete(write_conn, primary_id)
            needs_embedding = repo._mark_embedding_pending(
                write_conn, primary_id, primary["retention"]
            )

    if needs_embedding:
        repo.embedding.enqueue_uid(merge.primary_uid)
    return True


def consolidate(
    repo: "Repository", *, scope: str, dry_run: bool, limit: int
) -> ConsolidationResult:
    if limit < 1 or limit > MAX_CONSOLIDATE_LIMIT:
        raise ValueError(
            f"consolidate limit must be between 1 and {MAX_CONSOLIDATE_LIMIT}"
        )
    rows, tags, vectors, truncated = _fetch_candidates(repo, scope, limit)
    plans = [
        _build_plan(members, tags, similarity, method)
        for members, similarity, method in _cluster(rows, vectors)
    ]
    applied = 0
    if not dry_run:
        for cluster, merge in plans:
            if _apply_merge(repo, merge):
                cluster.applied = True
                applied += 1
    items = [cluster for cluster, _ in plans]
    return ConsolidationResult(
        scope=scope,  # type: ignore[arg-type]
        dry_run=dry_run,
        examined=len(rows),
        clusters=len(items),
        mergeable=len(items),
        merged_memories=sum(len(item.loser_uids) for item in items),
        applied=applied,
        truncated=truncated,
        items=items,
    )


def exact_hash_dedupe(
    repo: "Repository",
    *,
    limit: int = STARTUP_DEDUPE_LIMIT,
    time_budget: float = STARTUP_DEDUPE_SECONDS,
) -> int:
    """Defensive housekeeping for databases with exact live duplicates.

    The live unique hash index normally makes this a no-op; it exists for
    legacy/manually altered databases and is bounded by rows and wall time.
    """
    started = time.monotonic()
    conn = repo.connection()
    groups = list(
        conn.execute(
            "SELECT namespace_id, retention, content_hash, COUNT(*) AS n "
            "FROM memories WHERE deleted_at IS NULL "
            "GROUP BY namespace_id, retention, content_hash "
            "HAVING COUNT(*) > 1 LIMIT ?",
            (limit,),
        )
    )
    merged = 0
    for group in groups:
        if time.monotonic() - started > time_budget:
            logger.warning("startup dedupe hit its %.1fs time budget", time_budget)
            break
        rows = list(
            conn.execute(
                "SELECT m.*, n.name AS namespace_name FROM memories m "
                "JOIN namespaces n ON n.id = m.namespace_id "
                "WHERE m.deleted_at IS NULL AND m.namespace_id = ? "
                "AND m.retention = ? AND m.content_hash = ? "
                "ORDER BY m.importance DESC, m.created_at ASC, m.id ASC "
                "LIMIT 500",
                (
                    int(group["namespace_id"]),
                    group["retention"],
                    group["content_hash"],
                ),
            )
        )
        tags = repo._tags_for(conn, [int(row["id"]) for row in rows])
        for members, similarity, method in _cluster(rows, {}):
            _, merge = _build_plan(members, tags, similarity, method)
            if _apply_merge(repo, merge):
                merged += len(merge.loser_uids)
    if merged:
        logger.info("startup dedupe merged %d memories", merged)
    return merged
