"""Platform-specific default paths for user data, config, and cache."""

from __future__ import annotations

import sys
from pathlib import Path

from memserv import paths
from memserv.config import load_settings


def test_linux_uses_xdg_directories(tmp_path: Path) -> None:
    env = {
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }

    assert paths.data_dir(platform="linux", env=env) == tmp_path / "data" / "memserv"
    assert (
        paths.config_dir(platform="linux", env=env)
        == tmp_path / "config" / "memserv"
    )
    assert (
        paths.cache_dir(platform="linux", env=env)
        == tmp_path / "cache" / "memserv"
    )
    assert (
        paths.default_db_path(platform="linux", env=env)
        == tmp_path / "data" / "memserv" / "memory.db"
    )


def test_linux_falls_back_to_home_directories(tmp_path: Path) -> None:
    assert (
        paths.data_dir(platform="linux", env={}, home=tmp_path)
        == tmp_path / ".local" / "share" / "memserv"
    )
    assert (
        paths.config_dir(platform="linux", env={}, home=tmp_path)
        == tmp_path / ".config" / "memserv"
    )
    assert (
        paths.cache_dir(platform="linux", env={}, home=tmp_path)
        == tmp_path / ".cache" / "memserv"
    )


def test_relative_xdg_values_are_ignored(tmp_path: Path) -> None:
    env = {
        "XDG_DATA_HOME": "relative/data",
        "XDG_CONFIG_HOME": "relative/config",
        "XDG_CACHE_HOME": "relative/cache",
    }

    assert (
        paths.data_dir(platform="linux", env=env, home=tmp_path)
        == tmp_path / ".local" / "share" / "memserv"
    )
    assert (
        paths.config_dir(platform="linux", env=env, home=tmp_path)
        == tmp_path / ".config" / "memserv"
    )
    assert (
        paths.cache_dir(platform="linux", env=env, home=tmp_path)
        == tmp_path / ".cache" / "memserv"
    )


def test_macos_uses_library_directories(tmp_path: Path) -> None:
    assert (
        paths.data_dir(platform="darwin", env={}, home=tmp_path)
        == tmp_path / "Library" / "Application Support" / "memserv"
    )
    assert (
        paths.config_dir(platform="darwin", env={}, home=tmp_path)
        == tmp_path / "Library" / "Application Support" / "memserv"
    )
    assert (
        paths.cache_dir(platform="darwin", env={}, home=tmp_path)
        == tmp_path / "Library" / "Caches" / "memserv"
    )
    assert (
        paths.default_global_rules_path(platform="darwin", env={}, home=tmp_path)
        == tmp_path
        / "Library"
        / "Application Support"
        / "memserv"
        / "rules"
        / "global.md"
    )
    assert (
        paths.default_model_dir(platform="darwin", env={}, home=tmp_path)
        == tmp_path / "Library" / "Caches" / "memserv" / "models"
    )


def test_windows_uses_local_appdata_and_appdata(tmp_path: Path) -> None:
    env = {
        "LOCALAPPDATA": str(tmp_path / "local"),
        "APPDATA": str(tmp_path / "roaming"),
    }

    assert paths.data_dir(platform="win32", env=env) == tmp_path / "local" / "memserv"
    assert (
        paths.config_dir(platform="win32", env=env)
        == tmp_path / "roaming" / "memserv"
    )
    assert (
        paths.cache_dir(platform="win32", env=env)
        == tmp_path / "local" / "memserv" / "Cache"
    )
    assert (
        paths.default_db_path(platform="win32", env=env)
        == tmp_path / "local" / "memserv" / "memory.db"
    )


def test_load_settings_uses_platform_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    settings = load_settings(
        {
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        }
    )

    assert settings.db_path == tmp_path / "data" / "memserv" / "memory.db"
    assert (
        settings.global_rules
        == tmp_path / "config" / "memserv" / "rules" / "global.md"
    )
    assert settings.model_dir == tmp_path / "cache" / "memserv" / "models"


def test_explicit_environment_overrides_platform_defaults(tmp_path: Path) -> None:
    settings = load_settings(
        {
            "MEMSERV_DB": str(tmp_path / "custom.db"),
            "MEMSERV_GLOBAL_RULES": str(tmp_path / "rules.md"),
            "MEMSERV_MODEL_DIR": str(tmp_path / "models"),
        }
    )

    assert settings.db_path == tmp_path / "custom.db"
    assert settings.global_rules == tmp_path / "rules.md"
    assert settings.model_dir == tmp_path / "models"
