from __future__ import annotations

from pathlib import Path

import pytest

from memserv.repo import Repository


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    return root


@pytest.fixture()
def repo(project: Path, tmp_path: Path) -> Repository:
    repository = Repository(tmp_path / "memory.db", project_root=project)
    repository.init()
    yield repository
    repository.close()
