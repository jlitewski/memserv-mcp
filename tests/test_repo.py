from __future__ import annotations

import memserv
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


def test_slot_write_over_existing_identical_content_creates_the_slot(
    repo: Repository,
) -> None:
    plain = write(repo, "identical body")
    slotted = write(
        repo,
        "identical body",
        slot_key="repo.identical",
        on_conflict="replace",
    )

    assert slotted.stored is True
    assert slotted.deduplicated is False
    assert slotted.uid != plain.uid
    assert slotted.slot_key == "repo.identical"
    assert repo.get_by_key("repo.identical").count == 1

    old = repo.get_memory(plain.uid)
    assert old is not None
    assert old.deleted is True
    assert old.delete_reason == "superseded"


def test_slot_write_supersedes_slotless_duplicate_and_old_slot_value(
    repo: Repository,
) -> None:
    slot_owner = write(repo, "old slot value", slot_key="repo.value")
    duplicate = write(repo, "shared body")
    written = write(
        repo,
        "shared body",
        slot_key="repo.value",
        on_conflict="replace",
    )

    assert written.stored is True
    assert written.slot_key == "repo.value"
    assert written.superseded is not None
    assert repo.get_by_key("repo.value").count == 1
    assert repo.get_by_key("repo.value").memories[0].uid == written.uid

    for uid in (slot_owner.uid, duplicate.uid):
        card = repo.get_memory(uid)
        assert card is not None and card.deleted is True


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


def test_atomic_abort_does_not_report_phantom_stored_items(repo: Repository) -> None:
    write(repo, "slot owner", slot_key="slot.one")

    batch = repo.memorize_many(
        [
            MemorizeItem(content="would have been written"),
            MemorizeItem(content="conflict", slot_key="slot.one"),
        ],
        atomic=True,
    )

    assert batch.aborted is True
    assert batch.stored_count == 0
    rolled_back = batch.items[0]
    assert rolled_back.stored is False
    assert rolled_back.uid is None
    assert "aborted" in (rolled_back.reason or "")
    assert batch.items[1].conflict is not None
    assert repo.recall("would have been written").count == 0


def test_atomic_abort_keeps_existing_dedupe_results_truthful(
    repo: Repository,
) -> None:
    existing = write(repo, "already here")
    write(repo, "slot owner", slot_key="slot.one")

    batch = repo.memorize_many(
        [
            MemorizeItem(content="already here"),
            MemorizeItem(content="conflict", slot_key="slot.one"),
        ],
        atomic=True,
    )

    assert batch.aborted is True
    first = batch.items[0]
    assert first.stored is True
    assert first.deduplicated is True
    assert first.uid == existing.uid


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
    assert stats.version == memserv.__version__
    assert stats.schema_version == 2
    assert stats.live == 1
    assert stats.tombstoned == 1
    assert stats.ephemeral_live == 1
    assert stats.expired_live == 0
    assert stats.embed_backend == "none"


def test_expired_rows_are_not_live_for_stats_get_or_the_row_cap(project) -> None:
    import time

    repo = Repository(
        project / "expired.db", project_root=project, max_rows_per_ns=1
    )
    repo.init()
    try:
        expiring = write(repo, "expiring durable", ttl=1)
        time.sleep(1.1)

        stats = repo.stats()
        assert stats.live == 0
        assert stats.expired_live == 1
        assert stats.ephemeral_live == 0
        assert stats.kinds == {}
        assert stats.namespaces[-1].live == 0

        card = repo.get_memory(expiring.uid)
        assert card is not None
        assert card.expired is True
        assert card.deleted is False

        fresh = write(repo, "fresh durable")
        assert fresh.stored is True
        assert repo.stats().live == 1
    finally:
        repo.close()


def test_stats_empty_namespace_has_zero_counts(repo: Repository) -> None:
    stats = repo.stats()
    global_stats = next(ns for ns in stats.namespaces if ns.kind == "global")
    assert global_stats.live == 0
    assert global_stats.tombstoned == 0


def test_init_is_idempotent(repo: Repository) -> None:
    assert repo.init() == 2
    assert repo.init() == 2


def test_expired_slot_and_content_can_be_rewritten(repo: Repository) -> None:
    import time

    first = write(
        repo, "scratch todo", retention="ephemeral", ttl=1, slot_key="todo.current"
    )
    time.sleep(1.1)  # let the ttl lapse; startup purge will not run again

    replaced = write(
        repo,
        "scratch todo 2",
        retention="ephemeral",
        ttl="1h",
        slot_key="todo.current",
    )
    assert replaced.stored is True
    assert replaced.conflict is None
    assert replaced.superseded == first.uid

    # Content-hash dedupe must not resurrect the expired row's uid either.
    fresh = write(repo, "scratch todo", retention="ephemeral", ttl="1h")
    assert fresh.stored is True
    assert fresh.deduplicated is False
    assert fresh.uid != first.uid

    row = repo.connection().execute(
        "SELECT delete_reason, superseded_by FROM memories WHERE uid = ?",
        (first.uid,),
    ).fetchone()
    assert row["delete_reason"] == "expired"
    assert row["superseded_by"] is not None


def test_force_supersedes_live_duplicate(repo: Repository) -> None:
    first = write(repo, "force me")
    second = write(repo, "force me", force=True)
    assert second.stored is True
    assert second.uid != first.uid

    old = repo.get_memory(first.uid)
    assert old is not None
    assert old.deleted is True
    assert old.delete_reason == "superseded"
    row = repo.connection().execute(
        "SELECT superseded_by FROM memories WHERE uid = ?", (first.uid,)
    ).fetchone()
    assert row["superseded_by"] is not None
    assert repo.recall("force me").count == 1


def test_update_past_expired_duplicate(repo: Repository) -> None:
    import time

    write(repo, "collide with me", ttl=1)
    time.sleep(1.1)
    base = write(repo, "something else entirely")

    result = repo.update_memory(base.uid, content="Collide With Me")
    assert result.updated is True


def test_timeline_and_related_reject_bad_limits(repo: Repository) -> None:
    write(repo, "a fact")
    uid = repo.recall("fact").memories[0].uid

    import pytest

    with pytest.raises(ValueError, match="limit"):
        repo.timeline(limit=-1)
    with pytest.raises(ValueError, match="limit"):
        repo.timeline(limit=0)
    with pytest.raises(ValueError, match="limit"):
        repo.timeline(limit=201)
    with pytest.raises(ValueError, match="limit"):
        repo.related(uid, limit=-1)
    with pytest.raises(ValueError, match="limit"):
        repo.related(uid, limit=101)


def test_timeline_validates_since(repo: Repository) -> None:
    import pytest

    write(repo, "a dated fact")

    with pytest.raises(ValueError, match="ISO 8601"):
        repo.timeline(since="not-a-date")
    with pytest.raises(ValueError, match="ISO 8601"):
        repo.timeline(since="")

    assert repo.timeline(since="2000-01-01").count == 1
    assert repo.timeline(since="2999-01-01T00:00:00Z").count == 0

    created = repo.timeline().memories[0].created_at
    assert repo.timeline(since=created).count == 1
    # An explicit offset is normalised before the string comparison.
    same_instant = created.replace("Z", "+00:00")
    assert repo.timeline(since=same_instant).count == 1


def test_link_rejects_nonfinite_weight(repo: Repository) -> None:
    import pytest

    a = write(repo, "alpha")
    b = write(repo, "beta")
    with pytest.raises(ValueError, match="weight"):
        repo.link(a.uid, b.uid, "supports", weight=float("nan"))
    with pytest.raises(ValueError, match="weight"):
        repo.link(a.uid, b.uid, "supports", weight=float("inf"))


def test_rejects_unrepresentable_ttl(repo: Repository) -> None:
    import pytest

    with pytest.raises(ValueError):
        write(repo, "far future", ttl=1e308)
    with pytest.raises(ValueError):
        write(repo, "far future", ttl="100000000w")


def test_numeric_ttl_seconds_are_accepted(repo: Repository) -> None:
    import pytest

    result = write(repo, "short scratch", retention="ephemeral", ttl=90.5)
    assert result.stored is True
    card = repo.get_memory(result.uid)
    assert card is not None
    assert card.expires_at is not None
    with pytest.raises(ValueError, match="ttl"):
        write(repo, "bad ttl", retention="ephemeral", ttl=-5)
