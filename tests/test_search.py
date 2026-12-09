from __future__ import annotations

import pytest

from memserv.models import MemorizeItem
from memserv.repo import Repository
from memserv.search import build_fts_query


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def test_build_fts_query_neutralizes_syntax() -> None:
    assert build_fts_query("hello world") == '"hello" OR "world"'
    assert build_fts_query("hello world", "all") == '"hello" AND "world"'
    assert build_fts_query('api_key = "secret" AND (x OR y)') == (
        '"api_key" OR "secret" OR "AND" OR "x" OR "OR" OR "y"'
    )
    with pytest.raises(ValueError):
        build_fts_query("!!! ???")
    with pytest.raises(ValueError, match="match must be"):
        build_fts_query("hello", "most")


def test_recall_all_terms_requires_every_word(repo: Repository) -> None:
    both = write(repo, "durable batch note")
    write(repo, "durable note that will expire")
    write(repo, "batch output")

    forgiving = repo.recall("durable batch")
    assert forgiving.count == 3
    assert forgiving.match == "any"

    strict = repo.recall("durable batch", match="all")
    assert strict.count == 1
    assert strict.match == "all"
    assert strict.memories[0].uid == both.uid

    assert repo.recall("durable missingword", match="all").count == 0

    with pytest.raises(ValueError, match="match must be"):
        repo.recall("durable", match="most")


def test_build_fts_query_keeps_unicode_terms() -> None:
    assert build_fts_query("café") == '"café"'
    assert build_fts_query("Zürich naive") == '"Zürich" OR "naive"'
    # unicode61 keeps a CJK run as one token, so allow prefix matches.
    assert build_fts_query("日本語") == '"日本語"*'


def test_recall_matches_accented_and_cjk_queries(repo: Repository) -> None:
    write(repo, "Café opens at 8am in Zürich")
    assert repo.recall("café").count == 1
    assert repo.recall("Zürich").count == 1

    write(repo, "日本語のメモです")
    assert repo.recall("日本語").count == 1


def test_recall_matches_cjk_infix_and_respects_filters(repo: Repository) -> None:
    target = write(repo, "日本語のメモです", tags=["jp"])
    write(repo, "別のノート", tags=["other"])

    found = repo.recall("メモ")
    assert [card.uid for card in found.memories] == [target.uid]

    # Infix, not just a prefix of the stored run.
    assert repo.recall("本語の").count == 1
    assert repo.recall("メモ", tags=["jp"]).count == 1
    assert repo.recall("メモ", tags=["other"]).count == 0
    assert repo.recall("メモ", kinds=["fact"]).count == 1
    assert repo.recall("メモ", kinds=["plan"]).count == 0


def test_punctuation_heavy_query_does_not_raise(repo: Repository) -> None:
    write(repo, "Embeddings use BAAI/bge-small-en-v1.5 on CPU.")
    result = repo.recall("what about BAAI/bge-small-en-v1.5?")
    assert result.count == 1


def test_soft_deleted_rows_are_not_searchable(repo: Repository) -> None:
    result = write(repo, "unique-token-xyz")
    assert repo.recall("unique-token-xyz").count == 1
    repo.forget_uid(result.uid)
    assert repo.recall("unique-token-xyz").count == 0


def test_filters_by_kind_and_tag(repo: Repository) -> None:
    write(repo, "prefer dark mode", kind="preference", tags=["ui"])
    write(repo, "prefer tabs", kind="preference", tags=["style"])
    write(repo, "deploy with fly", kind="procedure", tags=["deploy"])

    assert repo.recall("prefer", kinds=["preference"]).count == 2
    assert repo.recall("prefer", tags=["ui"]).count == 1
    assert repo.recall("prefer", kinds=["procedure"]).count == 0


def test_scope_global_and_all(repo: Repository) -> None:
    write(repo, "project-specific fact")
    write(repo, "user identity fact", namespace="global")

    assert repo.recall("fact", scope="project").count == 1
    assert repo.recall("fact", scope="global").count == 1
    assert repo.recall("fact", scope="all").count == 2


def test_project_slot_ranks_before_global(repo: Repository) -> None:
    write(repo, "project value", slot_key="editor.theme")
    write(repo, "global value", slot_key="editor.theme", namespace="global")

    slot = repo.get_by_key("editor.theme", scope="all")
    assert slot.count == 2
    assert slot.memories[0].namespace == "project"
    assert slot.memories[0].content == "project value"


def test_empty_query_is_rejected(repo: Repository) -> None:
    with pytest.raises(ValueError, match="query must not be empty"):
        repo.recall("   ")


def test_vector_mode_without_backend_errors(repo: Repository) -> None:
    with pytest.raises(ValueError, match="embedding backend"):
        repo.recall("anything", mode="vector")

    hybrid = repo.recall("anything", mode="hybrid")
    assert hybrid.mode == "lexical"
    assert hybrid.degraded is True


def test_recall_paginates_with_a_stable_tie_breaker(repo: Repository) -> None:
    uids = [write(repo, f"alpha item {number}").uid for number in range(5)]

    first = repo.recall("alpha", limit=2)
    assert first.total == 5
    assert first.offset == 0
    assert first.has_more is True
    assert first.next_offset == 2

    second = repo.recall("alpha", limit=2, offset=2)
    assert second.offset == 2
    assert second.next_offset == 4

    third = repo.recall("alpha", limit=2, offset=4)
    assert third.count == 1
    assert third.has_more is False
    assert third.next_offset is None

    seen = [card.uid for page in (first, second, third) for card in page.memories]
    assert seen == list(reversed(uids))

    past = repo.recall("alpha", limit=2, offset=10)
    assert past.count == 0
    assert past.total == 5
    assert past.has_more is False


def test_recall_rejects_bad_offsets(repo: Repository) -> None:
    write(repo, "alpha")
    with pytest.raises(ValueError, match="offset"):
        repo.recall("alpha", offset=-1)
    with pytest.raises(ValueError, match="offset"):
        repo.recall("alpha", offset=1001)


def test_timeline_paginates(repo: Repository) -> None:
    uids = [write(repo, f"timeline item {number}").uid for number in range(5)]

    first = repo.timeline(limit=2)
    assert first.total == 5
    assert first.has_more is True
    assert first.next_offset == 2
    second = repo.timeline(limit=2, offset=2)
    third = repo.timeline(limit=2, offset=4)
    assert third.count == 1
    assert third.has_more is False

    seen = [card.uid for page in (first, second, third) for card in page.memories]
    assert seen == list(reversed(uids))

    empty = repo.timeline(offset=10)
    assert empty.count == 0
    assert empty.total == 5

    with pytest.raises(ValueError, match="offset"):
        repo.timeline(offset=-1)


def test_recall_as_of_reconstructs_visibility(repo: Repository) -> None:
    old = write(repo, "deploy old note")
    new = write(repo, "deploy new note")
    conn = repo.connection()
    conn.execute(
        "UPDATE memories SET created_at = ?, updated_at = ? WHERE uid = ?",
        ("2026-01-01T00:00:00.000Z", "2026-01-01T00:00:00.000Z", old.uid),
    )
    conn.execute(
        "UPDATE memories SET created_at = ?, updated_at = ? WHERE uid = ?",
        ("2026-02-01T00:00:00.000Z", "2026-02-01T00:00:00.000Z", new.uid),
    )
    assert repo.forget_uid(old.uid).count == 1
    conn.execute(
        "UPDATE memories SET deleted_at = ? WHERE uid = ?",
        ("2026-03-01T00:00:00.000Z", old.uid),
    )

    january = repo.recall("deploy", as_of="2026-01-15")
    assert january.total == 1
    assert [card.uid for card in january.memories] == [old.uid]
    assert january.as_of == "2026-01-15T00:00:00.000Z"
    assert january.memories[0].deleted is False

    february = repo.recall("deploy", as_of="2026-02-15T00:00:00Z")
    assert february.total == 2
    assert [card.uid for card in february.memories] == [new.uid, old.uid]

    march = repo.recall("deploy", as_of="2026-03-15")
    assert march.total == 1
    assert [card.uid for card in march.memories] == [new.uid]

    assert repo.recall("deploy", as_of="2025-12-01").count == 0

    with pytest.raises(ValueError, match="ISO 8601"):
        repo.recall("deploy", as_of="not-a-date")
    with pytest.raises(ValueError, match="lexical only"):
        repo.recall("deploy", as_of="2026-01-15", mode="vector")


def test_recall_as_of_respects_expiry(repo: Repository) -> None:
    expiring = write(repo, "deploy temporary", retention="ephemeral")
    repo.connection().execute(
        "UPDATE memories SET created_at = ?, expires_at = ? WHERE uid = ?",
        (
            "2026-01-01T00:00:00.000Z",
            "2026-06-01T00:00:00.000Z",
            expiring.uid,
        ),
    )

    assert (
        repo.recall(
            "deploy", as_of="2026-03-01", retention="any"
        ).count
        == 1
    )
    assert (
        repo.recall(
            "deploy", as_of="2026-07-01", retention="any"
        ).count
        == 0
    )


def test_recall_as_of_is_lexical_when_hybrid_requested(repo: Repository) -> None:
    write(repo, "deploy note")
    result = repo.recall("deploy", as_of="2026-01-15", mode="hybrid")
    assert result.mode == "lexical"
    assert result.degraded is True
    assert "historical lexical" in (result.reason or "")


def test_timeline_newest_first(repo: Repository) -> None:
    first = write(repo, "older fact")
    second = write(repo, "newer fact")
    result = repo.timeline(limit=10)
    assert [card.uid for card in result.memories] == [second.uid, first.uid]


def test_timeline_hides_expired_rows(repo: Repository) -> None:
    result = write(repo, "expired fact", retention="ephemeral", ttl="1h")
    repo.connection().execute(
        "UPDATE memories SET expires_at = '2000-01-01T00:00:00.000Z' WHERE uid = ?",
        (result.uid,),
    )
    assert repo.timeline().count == 0
    assert repo.recall("expired", retention="any").count == 0
