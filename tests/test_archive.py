from __future__ import annotations

import json
from pathlib import Path

import pytest

from memserv.__main__ import main
from memserv.archive import export_archive, import_archive
from memserv.models import MemorizeItem
from memserv.repo import Repository


def write(repo: Repository, content: str, **kwargs):
    return repo.memorize(MemorizeItem(content=content, **kwargs))


def seed(repo: Repository) -> dict[str, str]:
    ids: dict[str, str] = {}
    ids["fact"] = write(
        repo,
        "Deployments target fly.io in the sjc region",
        kind="procedure",
        summary="deploy region",
        tags=["Deploy", "Infra"],
        source="dogfood",
        source_ref="session-1",
        importance=0.7,
        confidence=0.9,
        trust="user",
    ).uid
    ids["global"] = write(
        repo,
        "User prefers tabs over spaces",
        kind="preference",
        namespace="global",
        importance=0.9,
    ).uid
    ids["target"] = write(repo, "Release checklist anchor").uid
    repo.link(ids["fact"], ids["target"], "supports", weight=0.5)

    replaced = write(repo, "pytest -q", slot_key="repo.test_command")
    ids["slot"] = write(
        repo,
        "uv run pytest -q",
        slot_key="repo.test_command",
        on_conflict="replace",
    ).uid
    ids["superseded"] = replaced.uid

    tombstone = write(repo, "old deploy note")
    repo.forget_uid(tombstone.uid, reason="superseded by runbook")
    ids["tombstone"] = tombstone.uid

    session = write(repo, "session-scoped migration note", session_id="sess-1")
    ids["session"] = session.uid
    repo.record_feedback(ids["fact"], "deploy region", True)
    return ids


def test_archive_roundtrip_preserves_records(tmp_path: Path, project: Path) -> None:
    source = Repository(tmp_path / "source.db", project_root=project)
    source.init()
    ids = seed(source)
    archive = export_archive(source, scope="all")
    source.close()

    assert archive["format"] == "memserv-archive"
    assert archive["counts"]["memories"] == 7
    assert archive["counts"]["edges"] == 1
    assert archive["counts"]["sessions"] == 1
    assert archive["counts"]["feedback"] == 1

    dest = Repository(tmp_path / "dest.db", project_root=project)
    dest.init()
    try:
        result = import_archive(dest, archive)
        assert result.imported == 7
        assert result.skipped == 0
        assert result.conflicts == []
        assert result.edges == 1
        assert result.sessions == 1
        assert result.feedback == 1

        fact = dest.get_memory(ids["fact"])
        assert fact is not None
        assert fact.content == "Deployments target fly.io in the sjc region"
        assert fact.tags == ["deploy", "infra"]
        assert fact.source == "dogfood"
        assert fact.source_ref == "session-1"
        assert fact.kind == "procedure"
        assert fact.importance == pytest.approx(0.7)
        assert fact.confidence == pytest.approx(0.9)
        assert fact.trust == "user"

        assert dest.get_memory(ids["global"]).namespace == "global"
        assert dest.get_memory(ids["tombstone"]).deleted is True
        assert (
            dest.get_memory(ids["tombstone"]).delete_reason
            == "superseded by runbook"
        )
        assert dest.recall("deployments").count == 1

        slot = dest.get_by_key("repo.test_command")
        assert slot.count == 1
        assert slot.memories[0].uid == ids["slot"]

        slot_row = dest.connection().execute(
            "SELECT id FROM memories WHERE uid = ?", (ids["slot"],)
        ).fetchone()
        old_row = dest.connection().execute(
            "SELECT superseded_by FROM memories WHERE uid = ?",
            (ids["superseded"],),
        ).fetchone()
        assert old_row["superseded_by"] == slot_row["id"]

        related = dest.related(ids["fact"])
        assert {card.uid for card in related.memories} == {ids["target"]}
        session = dest.connection().execute(
            "SELECT id, summary FROM sessions WHERE id = 'sess-1'"
        ).fetchone()
        assert session is not None

        again = import_archive(dest, archive)
        assert again.imported == 0
        assert again.skipped == 7
        assert again.feedback == 0
        assert dest.stats().live == 5
    finally:
        dest.close()


def test_import_reports_content_conflicts(tmp_path: Path, project: Path) -> None:
    source = Repository(tmp_path / "source.db", project_root=project)
    source.init()
    conflicting = write(source, "shared body")
    archive = export_archive(source)
    source.close()

    dest = Repository(tmp_path / "dest.db", project_root=project)
    dest.init()
    try:
        write(dest, "shared body")
        result = import_archive(dest, archive)
        assert result.imported == 0
        assert result.conflicts == [conflicting.uid]
        assert dest.stats().live == 1
    finally:
        dest.close()


def test_export_scope_limits_namespaces(tmp_path: Path, project: Path) -> None:
    repo = Repository(tmp_path / "source.db", project_root=project)
    repo.init()
    try:
        write(repo, "project fact")
        write(repo, "global fact", namespace="global")
        archive = export_archive(repo, scope="global")
        assert [item["uid"] for item in archive["memories"]]
        assert {item["namespace"]["kind"] for item in archive["memories"]} == {
            "global"
        }
    finally:
        repo.close()


def test_import_rejects_a_foreign_archive(tmp_path: Path, project: Path) -> None:
    repo = Repository(tmp_path / "memory.db", project_root=project)
    repo.init()
    try:
        with pytest.raises(ValueError, match="not a"):
            import_archive(repo, {"format": "something-else", "version": 1})
        with pytest.raises(ValueError, match="unsupported archive version"):
            import_archive(
                repo, {"format": "memserv-archive", "version": 99}
            )
    finally:
        repo.close()


def test_export_and_import_cli(
    tmp_path: Path, project: Path, monkeypatch, capsys
) -> None:
    source_db = tmp_path / "source.db"
    dest_db = tmp_path / "dest.db"
    archive_path = tmp_path / "archive.json"

    monkeypatch.setenv("MEMSERV_PROJECT_ROOT", str(project))
    monkeypatch.setenv("MEMSERV_GLOBAL_RULES", str(tmp_path / "rules.md"))
    monkeypatch.setenv("MEMSERV_EMBED_BACKEND", "none")
    monkeypatch.setenv("MEMSERV_DECISION_BACKEND", "none")
    monkeypatch.setenv("MEMSERV_DB", str(source_db))

    source = Repository(source_db, project_root=project)
    source.init()
    written = write(source, "CLI archive fact", tags=["cli"])
    source.close()

    assert main(["export", "--out", str(archive_path)]) == 0
    assert json.loads(archive_path.read_text())["format"] == "memserv-archive"
    capsys.readouterr()

    monkeypatch.setenv("MEMSERV_DB", str(dest_db))
    assert main(["import", str(archive_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["imported"] == 1

    dest = Repository(dest_db, project_root=project)
    dest.init()
    try:
        card = dest.get_memory(written.uid)
        assert card is not None
        assert card.content == "CLI archive fact"
        assert card.tags == ["cli"]
    finally:
        dest.close()
