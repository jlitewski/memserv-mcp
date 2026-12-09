from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from ulid import ULID

from memserv import lifecycle
from memserv.embed import EmbeddingService
from memserv.models import MemorizeItem
from memserv.repo import Repository

GROUPS = (
    ("pytest", "test", "tests", "suite", "spec"),
    ("deploy", "deployment", "ship", "fly", "release"),
    ("user", "prefers", "tabs", "spaces", "style"),
    ("memory", "remember", "recall", "forget"),
)


class KeywordProvider:
    name = "fake"
    model = "fake-1"
    declared_dim = 4
    dim = 4

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.lower()
            values = [
                1.0 if any(word in lower for word in group) else 0.0
                for group in GROUPS
            ]
            norm = math.sqrt(sum(value * value for value in values))
            if norm:
                values = [value / norm for value in values]
            vectors.append(values)
        return vectors


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def test_consolidate_dry_run_reports_diff(repo: Repository) -> None:
    first_content = "Deploy to fly.io in the sjc region"
    second_content = "Deploy to fly.io in the sjc region."
    first = write(
        repo,
        first_content,
        tags=["deploy"],
        importance=0.6,
    )
    second = write(
        repo,
        second_content,
        tags=["infra"],
        importance=0.5,
    )
    unrelated = write(repo, "The user prefers tabs", kind="preference")

    result = repo.consolidate(scope="all", dry_run=True, limit=100)

    assert result.examined == 3
    assert result.clusters == 1
    assert result.mergeable == 1
    assert result.merged_memories == 1
    assert result.applied == 0
    assert result.truncated is False
    item = result.items[0]
    assert item.primary_uid == first.uid
    assert item.loser_uids == [second.uid]
    assert item.method in ("trigram", "vector")
    assert item.similarity >= lifecycle.NEAR_DUPLICATE_THRESHOLD
    assert first_content in item.before_content
    assert second_content in item.before_content
    assert item.before_tags == ["deploy"]
    assert item.after_tags == ["deploy", "infra"]

    # Dry-run changes nothing.
    assert repo.stats().live == 3
    assert repo.get_memory(unrelated.uid).deleted is False


def test_consolidate_apply_tombstones_and_merges(repo: Repository) -> None:
    first_content = "Deploy to fly.io in the sjc region"
    second_content = "Deploy to fly.io in the sjc region."
    first = write(
        repo,
        first_content,
        tags=["deploy"],
        importance=0.6,
    )
    second = write(
        repo,
        second_content,
        tags=["infra"],
        importance=0.5,
    )
    unrelated = write(repo, "The user prefers tabs", kind="preference")
    repo.link(second.uid, unrelated.uid, "related-to")

    result = repo.consolidate(scope="all", dry_run=False, limit=100)
    assert result.applied == 1
    assert result.items[0].applied is True

    loser = repo.get_memory(second.uid)
    assert loser is not None
    assert loser.deleted is True
    assert loser.delete_reason == "consolidated"

    survivor = repo.get_memory(first.uid)
    assert survivor is not None
    assert survivor.deleted is False
    assert set(survivor.tags) == {"deploy", "infra"}
    assert survivor.content in {first_content, second_content}
    assert survivor.importance == 0.6

    row = repo.connection().execute(
        "SELECT metadata, superseded_by FROM memories WHERE uid = ?",
        (second.uid,),
    ).fetchone()
    assert row["superseded_by"] is not None
    survivor_row = repo.connection().execute(
        "SELECT metadata, content, content_hash FROM memories WHERE uid = ?",
        (first.uid,),
    ).fetchone()
    metadata = json.loads(survivor_row["metadata"])
    assert metadata["consolidated_from"] == [second.uid]
    from memserv.repo import content_hash

    assert survivor_row["content_hash"] == content_hash(survivor_row["content"])

    assert repo.stats().live == 2
    assert repo.stats().tombstoned == 1
    assert repo.recall("sjc region").count == 1
    related = repo.related(first.uid)
    assert {card.uid for card in related.memories} == {unrelated.uid}


def test_consolidate_never_crosses_namespace_kind_or_slot(repo: Repository) -> None:
    write(repo, "Release cadence is weekly")
    write(repo, "Release cadence is weekly", namespace="global")

    write(repo, "Database is Postgres", kind="fact")
    write(repo, "Database is Postgres.", kind="procedure")

    write(repo, "Deploy region is sjc", slot_key="deploy.region")
    write(repo, "Deploy region is sjc.")

    result = repo.consolidate(scope="all", dry_run=True, limit=100)
    assert result.clusters == 0
    assert result.merged_memories == 0


def test_consolidate_limit_validation_and_truncation(repo: Repository) -> None:
    write(repo, "Alpha fact about caching")
    write(repo, "Beta fact about logging")
    write(repo, "Gamma fact about tracing")

    result = repo.consolidate(scope="all", dry_run=True, limit=2)
    assert result.examined == 2
    assert result.truncated is True
    assert result.clusters == 0

    with pytest.raises(ValueError, match="limit"):
        repo.consolidate(scope="all", dry_run=True, limit=0)


def test_consolidate_uses_vectors_when_available(
    tmp_path: Path, project: Path
) -> None:
    service = EmbeddingService(
        db_path=tmp_path / "vector-consolidate.db",
        backend="local",
        provider=KeywordProvider(),
        model="fake-1",
        dim=4,
        configured_dim=4,
    )
    repo = Repository(
        tmp_path / "vector-consolidate.db",
        project_root=project,
        embedding=service,
    )
    repo.init()
    try:
        write(repo, "we ship via fly")
        write(repo, "release the deployment target")
        write(repo, "user prefers tabs", kind="preference")
        assert repo.embedding.flush(5)

        result = repo.consolidate(scope="all", dry_run=True, limit=100)
        assert result.clusters == 1
        item = result.items[0]
        assert item.method == "vector"
        assert item.similarity == pytest.approx(1.0, abs=1e-5)
    finally:
        repo.close()


def test_startup_exact_hash_dedupe_is_defensive(repo: Repository) -> None:
    stored = write(repo, "Exact duplicate housekeeping target")
    repo.connection().execute("DROP INDEX ux_mem_hash")
    duplicate_uid = str(ULID())
    repo.connection().execute(
        "INSERT INTO memories ("
        "uid, namespace_id, kind, content, summary, slot_key, retention, "
        "importance, confidence, trust, flagged, content_hash, metadata, "
        "created_at, updated_at, embedding_state"
        ") SELECT ?, namespace_id, kind, content, summary, NULL, retention, "
        "importance, confidence, trust, flagged, content_hash, metadata, "
        "created_at, updated_at, 'disabled' FROM memories WHERE uid = ?",
        (duplicate_uid, stored.uid),
    )

    merged = lifecycle.exact_hash_dedupe(repo, limit=10, time_budget=5.0)
    assert merged == 1
    assert repo.stats().live == 1
    loser = repo.get_memory(duplicate_uid)
    assert loser is not None
    assert loser.deleted is True
    assert loser.delete_reason == "consolidated"
