"""Platform-appropriate default paths for memserv's user state.

The shared database lives in the per-user data directory so every project can
see the same ``global`` namespace. Rules live in the config directory and
downloaded models in the cache directory, following each platform's
conventions:

==========  =========================  ===============================  ======================
Platform    Data                       Config                           Cache
==========  =========================  ===============================  ======================
Linux/BSD   ``$XDG_DATA_HOME``         ``$XDG_CONFIG_HOME``             ``$XDG_CACHE_HOME``
macOS       ``~/Library/Application``  ``~/Library/Application``        ``~/Library/Caches``
Windows     ``%LOCALAPPDATA%``         ``%APPDATA%``                    ``%LOCALAPPDATA%``
==========  =========================  ===============================  ======================

Linux and BSD fall back to ``~/.local/share``, ``~/.config``, and ``~/.cache``
when the XDG variables are unset. Relative XDG values are ignored, as the XDG
specification requires. Every path is suffixed with ``memserv``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

APP_NAME = "memserv"


def _env_value(env: Mapping[str, str], key: str) -> str:
    return (env.get(key) or "").strip()


def _absolute_path(value: str) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else None


def _platform(platform: str | None) -> str:
    return platform or sys.platform


def _home(home: str | Path | None) -> Path:
    return Path(home).expanduser() if home is not None else Path.home()


def data_dir(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the per-user data directory for memserv."""
    env = os.environ if env is None else env
    base = _home(home)
    plat = _platform(platform)

    if plat == "darwin":
        return base / "Library" / "Application Support" / APP_NAME
    if plat.startswith("win"):
        root = _absolute_path(_env_value(env, "LOCALAPPDATA"))
        return (root or base / "AppData" / "Local") / APP_NAME
    root = _absolute_path(_env_value(env, "XDG_DATA_HOME"))
    return (root or base / ".local" / "share") / APP_NAME


def config_dir(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the per-user config directory for memserv."""
    env = os.environ if env is None else env
    base = _home(home)
    plat = _platform(platform)

    if plat == "darwin":
        return base / "Library" / "Application Support" / APP_NAME
    if plat.startswith("win"):
        root = _absolute_path(_env_value(env, "APPDATA"))
        root = root or _absolute_path(_env_value(env, "LOCALAPPDATA"))
        return (root or base / "AppData" / "Roaming") / APP_NAME
    root = _absolute_path(_env_value(env, "XDG_CONFIG_HOME"))
    return (root or base / ".config") / APP_NAME


def cache_dir(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the per-user cache directory for memserv."""
    env = os.environ if env is None else env
    base = _home(home)
    plat = _platform(platform)

    if plat == "darwin":
        return base / "Library" / "Caches" / APP_NAME
    if plat.startswith("win"):
        root = _absolute_path(_env_value(env, "LOCALAPPDATA"))
        return (root or base / "AppData" / "Local") / APP_NAME / "Cache"
    root = _absolute_path(_env_value(env, "XDG_CACHE_HOME"))
    return (root or base / ".cache") / APP_NAME


def default_db_path(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the default shared database path."""
    return data_dir(platform=platform, env=env, home=home) / "memory.db"


def default_global_rules_path(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the default global rules file path."""
    return config_dir(platform=platform, env=env, home=home) / "rules" / "global.md"


def default_model_dir(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Return the default downloaded-model directory."""
    return cache_dir(platform=platform, env=env, home=home) / "models"
