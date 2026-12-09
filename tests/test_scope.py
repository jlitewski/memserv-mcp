from __future__ import annotations

from pathlib import Path

from memserv.scope import find_project_root, project_root_from_env_or_cwd, resolve_project


def test_find_project_root_walks_up(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / ".git").mkdir()

    assert find_project_root(nested, stop_at=tmp_path) == root


def test_find_project_root_stops_before_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    nested = home / "work" / "scratch"
    nested.mkdir(parents=True)
    (home / "pyproject.toml").write_text("")

    assert find_project_root(nested, stop_at=home) is None


def test_explicit_root_wins(tmp_path: Path) -> None:
    explicit = tmp_path / "chosen"
    explicit.mkdir()
    root, name = project_root_from_env_or_cwd(explicit)
    assert root == explicit.resolve()
    assert name == "chosen"


def test_fallback_name_is_stable(tmp_path: Path) -> None:
    scratch = tmp_path / "plain-dir"
    scratch.mkdir()
    root_a, name_a = resolve_project(scratch)
    root_b, name_b = resolve_project(scratch)
    assert root_a == scratch.resolve()
    assert name_a == name_b
    assert name_a.startswith("plain-dir-")
    assert len(name_a.rsplit("-", 1)[1]) == 8
