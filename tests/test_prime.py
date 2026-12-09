from __future__ import annotations

from memserv.models import MemorizeItem
from memserv.repo import Repository


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def seed(repo: Repository) -> dict[str, str]:
    ids: dict[str, str] = {}
    ids["preference"] = write(
        repo, "prefer dark mode", kind="preference", namespace="global", importance=0.9
    ).uid
    ids["convention"] = write(
        repo,
        "pytest -q",
        kind="procedure",
        slot_key="repo.test_command",
        importance=0.8,
    ).uid
    ids["global_convention"] = write(
        repo,
        "make test",
        kind="procedure",
        slot_key="repo.test_command",
        namespace="global",
        importance=0.7,
    ).uid
    ids["fact"] = write(repo, "python 3.11", kind="fact", importance=0.9).uid
    ids["plan"] = write(repo, "ship 0.2", kind="plan", importance=0.7).uid
    ids["warning"] = write(
        repo, "do not force push", kind="warning", importance=0.6
    ).uid
    ids["recent"] = write(repo, "recent note", kind="fact", importance=0.1).uid
    ids["scratch"] = write(
        repo, "scratch preference", kind="preference", retention="ephemeral"
    ).uid
    gone = write(repo, "forgotten fact", kind="fact")
    repo.forget_uid(gone.uid)
    return ids


def uids(*groups) -> set[str]:
    return {card.uid for group in groups for card in group}


def test_prime_sections_and_dedupe(repo: Repository) -> None:
    ids = seed(repo)
    result = repo.prime(budget=4000)

    assert result.scope == "all"
    assert result.truncated is False
    assert result.total == len(result.preferences) + len(result.conventions) + len(
        result.facts
    ) + len(result.plans) + len(result.warnings) + len(result.recent)

    assert ids["preference"] in uids(result.preferences)
    assert ids["scratch"] not in uids(result.preferences)  # ephemeral hidden

    # One live convention per slot key, project wins.
    assert [card.uid for card in result.conventions] == [ids["convention"]]

    assert {card.uid for card in result.facts} == {ids["fact"]}
    assert [card.uid for card in result.recent] == [ids["recent"]]
    assert [card.uid for card in result.plans] == [ids["plan"]]
    assert [card.uid for card in result.warnings] == [ids["warning"]]

    # No memory is repeated across sections.
    all_uids = [card.uid for name in repo.PRIME_SECTIONS for card in getattr(result, name)]
    assert len(all_uids) == len(set(all_uids))
    assert all_uids.count(ids["recent"]) == 1


def test_prime_includes_ephemeral_when_requested(repo: Repository) -> None:
    ids = seed(repo)
    result = repo.prime(budget=4000, include_ephemeral=True)
    assert ids["scratch"] in uids(result.preferences, result.recent)


def test_prime_conventions_are_durable_project_agreements(repo: Repository) -> None:
    scratch = write(
        repo,
        "scratch todo rewritten",
        kind="fact",
        retention="ephemeral",
        slot_key="dogfood.todo",
    )
    plan = write(repo, "ship next week", kind="plan", slot_key="release.plan")
    procedure = write(
        repo, "pytest -q", kind="procedure", slot_key="repo.test_command"
    )

    result = repo.prime(budget=4000, include_ephemeral=True)

    convention_uids = {card.uid for card in result.conventions}
    assert procedure.uid in convention_uids
    assert scratch.uid not in convention_uids
    assert plan.uid not in convention_uids
    # Ephemeral scratch is still available, just not presented as a convention.
    assert scratch.uid in uids(result.facts, result.recent)


def test_prime_respects_scope(repo: Repository) -> None:
    ids = seed(repo)

    project = repo.prime(scope="project", budget=4000)
    project_uids = uids(
        project.preferences,
        project.conventions,
        project.facts,
        project.plans,
        project.warnings,
        project.recent,
    )
    assert ids["preference"] not in project_uids
    assert ids["convention"] in project_uids

    global_only = repo.prime(scope="global", budget=4000)
    global_uids = uids(
        global_only.preferences,
        global_only.conventions,
        global_only.facts,
        global_only.plans,
        global_only.warnings,
        global_only.recent,
    )
    assert ids["preference"] in global_uids
    assert ids["convention"] not in global_uids
    assert ids["global_convention"] in global_uids


def test_prime_budget_and_truncation(repo: Repository) -> None:
    for number in range(25):
        write(repo, f"fact number {number} with some padding text", importance=0.9)

    result = repo.prime(budget=120)
    assert result.tokens_used <= 120
    assert 0 < result.total < 25
    assert result.truncated is True


def test_prime_empty_database(repo: Repository) -> None:
    result = repo.prime()
    assert result.total == 0
    assert result.tokens_used == 0
    assert result.truncated is False
    assert repo.PRIME_SECTIONS == (
        "preferences",
        "conventions",
        "facts",
        "plans",
        "warnings",
        "recent",
    )


def test_prime_excludes_expired(repo: Repository) -> None:
    result = write(repo, "expired fact", kind="fact", retention="ephemeral")
    repo.connection().execute(
        "UPDATE memories SET expires_at = '2000-01-01T00:00:00.000Z' WHERE uid = ?",
        (result.uid,),
    )
    primed = repo.prime(include_ephemeral=True, budget=4000)
    assert result.uid not in uids(
        primed.preferences,
        primed.conventions,
        primed.facts,
        primed.plans,
        primed.warnings,
        primed.recent,
    )


def test_prime_rejects_tiny_budget(repo: Repository) -> None:
    import pytest

    with pytest.raises(ValueError, match="budget"):
        repo.prime(budget=10)


def test_prime_explains_when_budget_cannot_fit_a_card(repo: Repository) -> None:
    import pytest

    write(repo, "E" * 4000, kind="fact")

    with pytest.raises(ValueError, match="smallest available card") as exc:
        repo.prime(budget=64)
    assert "64" in str(exc.value)


def test_prime_skips_expensive_card_but_keeps_cheaper_ones(repo: Repository) -> None:
    # The most important fact is too big for the budget; the cheaper one
    # behind it must still be selected instead of dropping the section.
    write(repo, "E" * 400, kind="fact", importance=0.9)
    cheap = write(repo, "tiny fact", kind="fact", importance=0.8)

    result = repo.prime(budget=64)
    assert result.tokens_used <= 60
    assert [card.uid for card in result.facts] == [cheap.uid]
