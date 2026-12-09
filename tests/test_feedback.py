from __future__ import annotations

import pytest

from memserv.models import MemorizeItem
from memserv.repo import Repository


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def test_useful_feedback_moves_a_row_up(repo: Repository) -> None:
    older = write(repo, "alpha beta")
    newer = write(repo, "alpha gamma")

    baseline = [card.uid for card in repo.recall("alpha").memories]
    assert baseline == [newer.uid, older.uid]

    result = repo.record_feedback(older.uid, "alpha", True)
    assert result.useful_count == 1
    assert result.not_useful_count == 0
    assert 1.0 < result.boost <= 1.08

    ranked = [card.uid for card in repo.recall("alpha").memories]
    assert ranked == [older.uid, newer.uid]


def test_not_useful_feedback_moves_a_row_down(repo: Repository) -> None:
    older = write(repo, "alpha beta")
    newer = write(repo, "alpha gamma")

    repo.record_feedback(newer.uid, "alpha", False)
    ranked = [card.uid for card in repo.recall("alpha").memories]
    assert ranked == [older.uid, newer.uid]


def test_feedback_boost_is_bounded(repo: Repository) -> None:
    stored = write(repo, "alpha beta")
    result = None
    for _ in range(25):
        result = repo.record_feedback(stored.uid, "alpha", True)

    assert result is not None
    assert result.useful_count == 25
    assert result.boost <= 1.08
    assert result.boost > 1.07


def test_feedback_query_is_normalised(repo: Repository) -> None:
    stored = write(repo, "alpha beta")
    first = repo.record_feedback(stored.uid, "  Alpha  ", True)
    second = repo.record_feedback(stored.uid, "alpha", True)

    assert first.query == "alpha"
    assert first.useful_count == 1
    assert second.useful_count == 2
    assert second.boost > first.boost


def test_feedback_requires_a_live_memory(repo: Repository) -> None:
    stored = write(repo, "alpha beta")
    repo.forget_uid(stored.uid)

    with pytest.raises(ValueError, match="no live memory"):
        repo.record_feedback("NOPE", "alpha", True)
    with pytest.raises(ValueError, match="no live memory"):
        repo.record_feedback(stored.uid, "alpha", True)
    with pytest.raises(ValueError, match="query must not be empty"):
        repo.record_feedback(stored.uid, "   ", True)
