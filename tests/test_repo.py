from __future__ import annotations

from memserv.models import MemorizeItem
from memserv.repo import Repository


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def test_memorize_and_get(repo: Repository) -> None:
    result = write(repo, "The test command is pytest -q", kind="procedure", tags=["Repo"])
    assert result.stored is True
    assert result.uid

    card = repo.get_memory(result.uid)
    assert card is not None
    assert card.content == "The test command is pytest -q"
    assert card.tags == ["repo"]
    assert card.namespace == "project"
    assert card.kind == "procedure"


def test_duplicate_content_is_deduplicated(repo: Repository) -> None:
    first = write(repo, "the user prefers tabs")
    second = write(repo, "The   user prefers   tabs")
    assert second.stored is True
    assert second.deduplicated is True
    assert second.uid == first.uid


def test_idempotency_replay_returns_same_uid(repo: Repository) -> None:
    first = write(repo, "deploy uses fly.io", idempotency_key="deploy-1")
    replay = write(repo, "different text", idempotency_key="deploy-1")
    assert replay.replayed is True
    assert replay.uid == first.uid

    repo.forget_uid(first.uid)
    after_delete = write(repo, "different text", idempotency_key="deploy-1")
    assert after_delete.replayed is True
    assert after_delete.uid == first.uid
    assert after_delete.stored is False
    assert repo.get_memory(first.uid).uid == first.uid  # tombstone still readable


def test_slot_conflict_error_ignore_replace(repo: Repository) -> None:
    first = write(repo, "pytest -q", slot_key="repo.test_command")
    assert first.stored

    conflict = write(repo, "uv run pytest", slot_key="repo.test_command")
    assert conflict.stored is False
    assert conflict.conflict is not None
    assert conflict.uid == first.uid

    ignored = write(
        repo, "make test", slot_key="repo.test_command", on_conflict="ignore"
    )
    assert ignored.stored is False
    assert ignored.ignored is True
    assert ignored.uid == first.uid

    replaced = write(
        repo, "uv run pytest", slot_key="repo.test_command", on_conflict="replace"
    )
    assert replaced.stored is True
    assert replaced.superseded == first.uid

    slot = repo.get_by_key("repo.test_command")
    assert slot.count == 1
    assert slot.memories[0].uid == replaced.uid
    assert slot.memories[0].content == "uv run pytest"

    row = repo.connection().execute(
        "SELECT deleted_at, superseded_by, delete_reason FROM memories WHERE uid = ?",
        (first.uid,),
    ).fetchone()
    assert row["deleted_at"] is not None
    assert row["delete_reason"] == "superseded"
    assert row["superseded_by"] is not None

    # The superseded value must be gone from lexical search.
    assert repo.recall("pytest -q", retention="any").count == 1


def test_same_slot_and_content_dedupes_instead_of_conflicting(repo: Repository) -> None:
    first = write(repo, "pytest -q", slot_key="repo.test_command")
    second = write(repo, "pytest -q", slot_key="repo.test_command")
    assert second.deduplicated is True
    assert second.uid == first.uid


def test_ephemeral_retention_is_separate_and_filtered(repo: Repository) -> None:
    durable = write(repo, "durable note", slot_key="note")
    ephemeral = write(
        repo, "scratch note", slot_key="note", retention="ephemeral", ttl="1h"
    )
    assert durable.uid != ephemeral.uid

    default = repo.recall("note")
    assert {card.uid for card in default.memories} == {durable.uid}

    everything = repo.recall("note", retention="any")
    assert {card.uid for card in everything.memories} == {durable.uid, ephemeral.uid}


def test_update_reindexes_fts(repo: Repository) -> None:
    result = write(repo, "uses npm")
    repo.update_memory(result.uid, content="uses pnpm", tags=["tooling"])

    assert repo.recall("npm").count == 0
    found = repo.recall("pnpm")
    assert found.count == 1
    assert found.memories[0].tags == ["tooling"]


def test_forget_soft_and_hard(repo: Repository) -> None:
    soft = write(repo, "temporary fact")
    hard = write(repo, "secret fact")

    assert repo.forget_uid(soft.uid).count == 1
    assert repo.recall("temporary").count == 0
    tombstone = repo.get_memory(soft.uid)
    assert tombstone is not None
    assert tombstone.deleted is True
    assert tombstone.delete_reason == "forgotten"

    assert repo.forget_uid(hard.uid, hard=True).count == 1
    assert repo.get_memory(hard.uid) is None
    assert repo.recall("secret").count == 0


def test_forget_by_slot_and_query(repo: Repository) -> None:
    write(repo, "pytest -q", slot_key="repo.test_command")
    assert repo.forget_slot("repo.test_command").count == 1
    assert repo.get_by_key("repo.test_command").count == 0

    write(repo, "fly.io deploy target")
    assert repo.forget_query("deploy").count == 1
    assert repo.recall("deploy").count == 0


def test_content_size_limit(project) -> None:
    repo = Repository(project / "small.db", project_root=project, max_content_bytes=10)
    repo.init()
    try:
        result = write(repo, "this is definitely too long")
        assert result.stored is False
        assert result.decision == "deny"
        assert "10-byte limit" in result.reason
        assert repo.recall("definitely").count == 0
    finally:
        repo.close()


def test_row_cap_rejects_without_evicting(project) -> None:
    repo = Repository(project / "capped.db", project_root=project, max_rows_per_ns=1)
    repo.init()
    try:
        assert write(repo, "first").stored is True
        second = write(repo, "second")
        assert second.stored is False
        assert "MAX_ROWS_PER_NS" in second.reason
        assert repo.recall("first").count == 1
    finally:
        repo.close()


def test_batch_write_and_atomic_rollback(repo: Repository) -> None:
    write(repo, "existing", slot_key="slot.one")

    batch = repo.memorize_many(
        [
            MemorizeItem(content="new fact one"),
            MemorizeItem(content="other", slot_key="slot.one"),
        ],
        atomic=True,
    )
    assert batch.aborted is True
    assert batch.stored_count == 0
    assert repo.recall("new fact").count == 0

    non_atomic = repo.memorize_many(
        [MemorizeItem(content="new fact one"), MemorizeItem(content="new fact two")]
    )
    assert non_atomic.stored_count == 2
    assert repo.recall("new fact").count == 2


def test_graph_edges(repo: Repository) -> None:
    a = write(repo, "alpha")
    b = write(repo, "beta")
    c = write(repo, "gamma")

    repo.link(a.uid, b.uid, "supports")
    repo.link(a.uid, c.uid, "supports")

    related = repo.related(a.uid, relation="supports")
    assert related.count == 2
    assert {card.uid for card in related.memories} == {b.uid, c.uid}

    assert repo.unlink(a.uid, b.uid, "supports") == 1
    assert repo.related(a.uid).count == 1


def test_stats(repo: Repository) -> None:
    write(repo, "one")
    write(repo, "two", retention="ephemeral")
    repo.forget_uid(repo.recall("one").memories[0].uid)

    stats = repo.stats()
    assert stats.version == "0.1.0"
    assert stats.schema_version == 1
    assert stats.live == 1
    assert stats.tombstoned == 1
    assert stats.ephemeral_live == 1
    assert stats.embed_backend == "none"


def test_stats_empty_namespace_has_zero_counts(repo: Repository) -> None:
    stats = repo.stats()
    global_stats = next(ns for ns in stats.namespaces if ns.kind == "global")
    assert global_stats.live == 0
    assert global_stats.tombstoned == 0


def test_init_is_idempotent(repo: Repository) -> None:
    assert repo.init() == 1
    assert repo.init() == 1
