from __future__ import annotations

import json
from pathlib import Path

from memserv.__main__ import main
from memserv import db
from memserv.config import Settings
from memserv.doctor import run_doctor
from memserv.embed import EmbeddingService
from memserv.models import MemorizeItem
from memserv.repo import Repository


def settings(tmp_path: Path, project: Path, **overrides) -> Settings:
    values = {
        "db_path": tmp_path / "memory.db",
        "project_root": project,
        "global_rules": tmp_path / "rules.md",
        "embed_backend": "none",
        "decision_backend": "none",
    }
    values.update(overrides)
    return Settings(**values)


def statuses(result) -> dict[str, str]:
    return {check.name: check.status for check in result.checks}


def test_doctor_healthy_initialized_database(tmp_path: Path, project: Path) -> None:
    repo = Repository(tmp_path / "memory.db", project_root=project)
    repo.init()
    repo.memorize(MemorizeItem(content="doctor probe"))
    repo.close()

    result = run_doctor(settings(tmp_path, project))

    assert result.ok is True
    assert result.schema_version == 2
    assert statuses(result)["database"] == "ok"
    assert statuses(result)["schema"] == "ok"
    assert statuses(result)["fts_index"] == "ok"
    assert statuses(result)["vectors"] in ("ok", "warn")


def test_doctor_accepts_a_new_database(tmp_path: Path, project: Path) -> None:
    result = run_doctor(settings(tmp_path, project))

    assert result.ok is True
    assert result.schema_version == 0
    assert "new database" in next(
        check.detail for check in result.checks if check.name == "schema"
    )


def test_doctor_fails_a_missing_project_root(tmp_path: Path) -> None:
    result = run_doctor(settings(tmp_path, tmp_path / "missing"))

    assert result.ok is False
    assert statuses(result)["config"] == "fail"


def test_doctor_flags_a_newer_schema(tmp_path: Path, project: Path) -> None:
    repo = Repository(tmp_path / "memory.db", project_root=project)
    repo.init()
    repo.close()
    conn = db.connect(tmp_path / "memory.db")
    try:
        conn.execute(
            "UPDATE meta SET value = '999' WHERE key = 'schema_version'"
        )
    finally:
        conn.close()

    result = run_doctor(settings(tmp_path, project))

    assert result.ok is False
    assert statuses(result)["schema"] == "fail"


def test_doctor_flags_a_missing_fts_row(tmp_path: Path, project: Path) -> None:
    repo = Repository(tmp_path / "memory.db", project_root=project)
    repo.init()
    repo.memorize(MemorizeItem(content="indexed probe"))
    repo.connection().execute("DELETE FROM memories_fts")
    repo.close()

    result = run_doctor(settings(tmp_path, project))

    assert result.ok is False
    assert statuses(result)["fts_index"] == "fail"


def test_doctor_warns_about_a_malformed_rule(
    tmp_path: Path, project: Path
) -> None:
    (tmp_path / "rules.md").write_text(
        "# Deny\n\n- ([unclosed\n", encoding="utf-8"
    )

    result = run_doctor(settings(tmp_path, project))

    assert result.ok is True
    assert statuses(result)["rules"] == "warn"
    assert "invalid deny regex" in next(
        check.detail for check in result.checks if check.name == "rules"
    )


def test_doctor_fails_a_dimension_config_mismatch(
    tmp_path: Path, project: Path
) -> None:
    class Provider:
        name = "fake"
        model = "fake-1"
        declared_dim = 4

        def embed(self, texts):
            return [[0.0] * 4 for _ in texts]

    repo = Repository(tmp_path / "memory.db", project_root=project)
    repo.init(start_embeddings=False)
    repo.close()
    service = EmbeddingService(
        db_path=tmp_path / "memory.db",
        backend="local",
        provider=Provider(),
        model="fake-1",
        dim=4,
        configured_dim=8,
    )

    result = run_doctor(settings(tmp_path, project), embedding=service)

    assert result.ok is False
    assert statuses(result)["embedding"] == "fail"
    assert "MEMSERV_EMBED_DIM" in next(
        check.detail for check in result.checks if check.name == "embedding"
    )


def test_doctor_cli_prints_json(
    tmp_path: Path, project: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("MEMSERV_DB", str(tmp_path / "cli.db"))
    monkeypatch.setenv("MEMSERV_PROJECT_ROOT", str(project))
    monkeypatch.setenv("MEMSERV_GLOBAL_RULES", str(tmp_path / "rules.md"))
    monkeypatch.setenv("MEMSERV_EMBED_BACKEND", "none")
    monkeypatch.setenv("MEMSERV_DECISION_BACKEND", "none")

    assert main(["doctor"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checks"]


def test_doctor_fails_a_malformed_base_url(tmp_path: Path, project: Path) -> None:
    result = run_doctor(
        settings(
            tmp_path,
            project,
            embed_base_url="not-a-url",
            decision_base_url="ftp://example",
        )
    )

    assert result.ok is False
    detail = next(
        check.detail for check in result.checks if check.name == "config"
    )
    assert "MEMSERV_EMBED_BASE_URL" in detail
    assert "MEMSERV_DECISION_BASE_URL" in detail
