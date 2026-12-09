"""Project-root detection and namespace identity.

A namespace is identified by its absolute ``path``; the human-readable
``name`` is cosmetic and may collide. ``global`` is the only path-less
namespace and is seeded by the initial migration.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

MARKERS = (".git", "pyproject.toml", "package.json", ".memserv.toml")


def find_project_root(start: Path, stop_at: Path | None = None) -> Path | None:
    """Walk up from *start* to the nearest directory containing a marker.

    Stops before ascending above *stop_at* (default: the user's home directory).
    """
    current = start.expanduser().resolve()
    stop = (stop_at or Path.home()).expanduser().resolve()

    while current != stop:
        if any((current / marker).exists() for marker in MARKERS):
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent
    return None


def resolve_project(start: Path | None = None) -> tuple[Path, str]:
    """Return ``(absolute_root, namespace_name)`` for the current project."""
    cwd = (start or Path.cwd()).expanduser().resolve()
    root = find_project_root(cwd)
    if root is not None:
        return root, (root.name or "project")

    # No marker: fall back to the cwd with a short hash to keep names distinct.
    digest = hashlib.sha1(str(cwd).encode("utf-8")).hexdigest()[:8]
    return cwd, f"{cwd.name or 'cwd'}-{digest}"


def project_root_from_env_or_cwd(explicit: Path | None = None) -> tuple[Path, str]:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        return root, (root.name or "project")
    return resolve_project()


GLOBAL_NAME = "global"
GLOBAL_KIND = "global"
PROJECT_KIND = "project"


def home_dir() -> Path:
    return Path(os.path.expanduser("~"))
