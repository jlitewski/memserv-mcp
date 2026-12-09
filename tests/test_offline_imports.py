"""Guard the base install's offline contract.

The default install must not import the embedding, vector, or decision-model
extras, and must make no network calls. This runs in a subprocess with the
installed package so a stray top-level import fails here before it ships.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

OPTIONAL = ("sqlite_vec", "fastembed", "openai", "httpx")


def test_base_imports_do_not_load_optional_dependencies(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path

        from memserv.models import MemorizeItem
        from memserv.repo import Repository

        base = Path(sys.argv[1])
        repo = Repository(base / "memory.db", project_root=base)
        repo.init()
        repo.memorize(MemorizeItem(content="offline probe"))
        repo.recall("offline")
        repo.close()
        print(
            ",".join(
                name
                for name in ("sqlite_vec", "fastembed", "openai", "httpx")
                if name in sys.modules
            )
        )
        """
    )
    env = dict(os.environ)
    env.update(
        {
            "MEMSERV_EMBED_BACKEND": "none",
            "MEMSERV_DECISION_BACKEND": "none",
            "MEMSERV_DB": str(tmp_path / "memory.db"),
            "MEMSERV_PROJECT_ROOT": str(tmp_path),
            "MEMSERV_GLOBAL_RULES": str(tmp_path / "rules.md"),
        }
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", result.stdout
