"""Read-only health checks behind ``memserv doctor``.

The command never migrates, probes a model, or calls a decision backend. It
reports what is safe to inspect locally and exits non-zero on any failure.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from . import db, vector
from .config import Settings, display_url
from .embed import EmbeddingService
from .policy import PolicyEngine
from .rules import RulesLoader
from .scope import project_root_from_env_or_cwd

OPTIONAL_MODULES = ("sqlite_vec", "fastembed", "openai", "httpx")


class DoctorCheck(BaseModel):
    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str


class DoctorResult(BaseModel):
    ok: bool
    db_path: str
    project_root: str | None
    schema_version: int = 0
    checks: list[DoctorCheck] = Field(default_factory=list)


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _writable_parent(path: Path) -> bool:
    candidate = path.parent
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate.exists() and os.access(candidate, os.W_OK)


def _latest_version() -> int:
    return db.latest_version()


def run_doctor(
    settings: Settings,
    *,
    embedding: EmbeddingService | None = None,
    policy: PolicyEngine | None = None,
) -> DoctorResult:
    checks: list[DoctorCheck] = []

    def add(name: str, status: Literal["ok", "warn", "fail"], detail: str) -> None:
        checks.append(DoctorCheck(name=name, status=status, detail=detail))

    effective_root, _ = project_root_from_env_or_cwd(settings.project_root)
    db_path = Path(settings.db_path).expanduser()

    problems: list[str] = []
    if not effective_root.exists():
        problems.append(f"project root {effective_root} does not exist")
    if str(db_path) != ":memory:" and not _writable_parent(db_path):
        problems.append(f"db directory for {db_path} is not writable")
    if settings.max_content_bytes <= 0:
        problems.append("MEMSERV_MAX_CONTENT_BYTES must be positive")
    if settings.max_rows_per_ns < 0:
        problems.append("MEMSERV_MAX_ROWS_PER_NS must be zero or positive")
    if settings.policy_timeout <= 0:
        problems.append("MEMSERV_POLICY_TIMEOUT must be positive")
    if not 0.0 <= settings.decision_min_confidence <= 1.0:
        problems.append("MEMSERV_DECISION_MIN_CONFIDENCE must be between 0 and 1")
    for label, value in (
        ("MEMSERV_EMBED_BASE_URL", settings.embed_base_url),
        ("MEMSERV_DECISION_BASE_URL", settings.decision_base_url),
    ):
        if not value:
            continue
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            problems.append(f"{label} is not a valid http(s) URL: {value}")
    add(
        "config",
        "fail" if problems else "ok",
        "; ".join(problems)
        or f"project root {effective_root}; db {db_path}",
    )

    try:
        loader = RulesLoader(
            settings.global_rules, effective_root / ".memserv" / "rules.md"
        )
        ruleset = loader.load()
        summary = (
            f"{len(ruleset.deny_rules)} deny rule(s), "
            f"{len(ruleset.guidelines)} guideline(s), hash {ruleset.hash[:12]}"
        )
        if ruleset.warnings:
            add(
                "rules",
                "warn",
                f"{summary}; {ruleset.warnings[0]}",
            )
        else:
            add("rules", "ok", summary)
    except Exception as exc:  # noqa: BLE001 - doctor reports, never crashes
        add("rules", "fail", f"{type(exc).__name__}: {exc}")

    if policy is None:
        try:
            policy = PolicyEngine.from_settings(settings, effective_root)
        except Exception as exc:  # noqa: BLE001
            add("policy", "fail", f"{type(exc).__name__}: {exc}")
    if policy is not None:
        detail = (
            f"backend={policy.backend}, model={policy.model or '(none)'}, "
            f"fail_mode={policy.fail_mode}"
        )
        base_url = display_url(getattr(policy.provider, "base_url", None))
        if base_url:
            detail += f", url={base_url}"
        if policy.guidelines_inert:
            add(
                "policy",
                "warn",
                detail + "; rules have Guidelines but no decision backend",
            )
        else:
            add("policy", "ok", detail)

    if embedding is None:
        try:
            embedding = EmbeddingService.from_settings(settings)
        except Exception as exc:  # noqa: BLE001
            add("embedding", "fail", f"{type(exc).__name__}: {exc}")
    if embedding is not None:
        if not embedding.active:
            add("embedding", "ok", "disabled (base install)")
        elif embedding.config_error:
            add("embedding", "fail", embedding.config_error)
        else:
            detail = (
                f"backend={embedding.backend}, model={embedding.model}, "
                f"dim={embedding.dim}, configured_dim={embedding.configured_dim}"
            )
            base_url = display_url(embedding.base_url)
            if base_url:
                detail += f", url={base_url}"
            if embedding.dim is None:
                add("embedding", "warn", detail + "; dimension is probed on start")
            else:
                add("embedding", "ok", detail)

    conn: sqlite3.Connection | None = None
    version = 0
    vector_ready = False
    try:
        conn = db.connect(db_path)
        if embedding is not None and embedding.active:
            try:
                vector.load_extension(conn)
                vector_ready = True
            except vector.VectorError as exc:
                add("vector_extension", "fail", str(exc))

        quick = [row[0] for row in conn.execute("PRAGMA quick_check")]
        add(
            "database",
            "ok" if quick == ["ok"] else "fail",
            "PRAGMA quick_check ok" if quick == ["ok"] else "; ".join(quick),
        )

        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        if meta_exists:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            version = int(row[0]) if row else 0
        latest = _latest_version()
        if version == 0:
            tables = int(
                conn.execute(
                    "SELECT COUNT(*) FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchone()[0]
            )
            if tables == 0:
                add("schema", "ok", "new database; migrations run on first use")
            else:
                add(
                    "schema",
                    "fail",
                    f"{tables} table(s) present but schema_version is unset",
                )
        elif version < latest:
            add("schema", "warn", f"schema {version} < latest {latest}; migrate on start")
        elif version > latest:
            add(
                "schema",
                "fail",
                f"schema {version} is newer than this build ({latest})",
            )
        else:
            add("schema", "ok", f"schema version {version}")

        try:
            conn.execute("CREATE VIRTUAL TABLE temp.fts5_probe USING fts5(x)")
            conn.execute("DROP TABLE temp.fts5_probe")
            add("fts5", "ok", "FTS5 is available")
        except sqlite3.Error as exc:
            add("fts5", "fail", f"FTS5 unavailable: {exc}")

        fts_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
        ).fetchone()
        if version >= 1 and not fts_exists:
            add("fts_index", "fail", "memories_fts is missing")
        elif fts_exists:
            missing = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories m WHERE m.deleted_at IS NULL "
                    "AND NOT EXISTS (SELECT 1 FROM memories_fts f WHERE f.rowid = m.id)"
                ).fetchone()[0]
            )
            orphaned = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories_fts f "
                    "WHERE NOT EXISTS (SELECT 1 FROM memories m WHERE m.id = f.rowid)"
                ).fetchone()[0]
            )
            status: Literal["ok", "warn", "fail"] = (
                "fail" if missing else ("warn" if orphaned else "ok")
            )
            add(
                "fts_index",
                status,
                f"missing={missing}, orphaned={orphaned}",
            )

        if version >= 1:
            now = _now_iso()
            live = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL "
                    "AND (expires_at IS NULL OR expires_at > ?)",
                    (now,),
                ).fetchone()[0]
            )
            expired = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL "
                    "AND expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                ).fetchone()[0]
            )
            tombstoned = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE deleted_at IS NOT NULL"
                ).fetchone()[0]
            )
            add(
                "counts",
                "ok",
                f"live={live}, expired={expired}, tombstoned={tombstoned}",
            )

            if embedding is not None and embedding.active:
                meta = {
                    row["key"]: row["value"]
                    for row in conn.execute(
                        "SELECT key, value FROM meta WHERE key IN "
                        "('embed_backend','embed_model','embed_dim')"
                    )
                }
                mismatches: list[str] = []
                if not meta and vector_ready and vector.table_exists(conn):
                    mismatches.append("vector table exists without embedding metadata")
                if meta:
                    if meta.get("embed_backend") != embedding.backend:
                        mismatches.append(
                            f"backend {meta.get('embed_backend')!r} != {embedding.backend!r}"
                        )
                    if meta.get("embed_model") != embedding.model:
                        mismatches.append(
                            f"model {meta.get('embed_model')!r} != {embedding.model!r}"
                        )
                    if (
                        embedding.dim is not None
                        and meta.get("embed_dim") != str(embedding.dim)
                    ):
                        mismatches.append(
                            f"dim {meta.get('embed_dim')} != {embedding.dim}"
                        )
                if mismatches:
                    add(
                        "embedding_state",
                        "fail",
                        "; ".join(mismatches) + "; run memserv reindex",
                    )
                else:
                    add(
                        "embedding_state",
                        "ok",
                        "metadata matches" if meta else "no vector data yet",
                    )

            if embedding is not None and not embedding.active:
                exists = vector.table_exists(conn)
                add(
                    "vectors",
                    "warn" if exists else "ok",
                    "vector table present while embeddings are disabled"
                    if exists
                    else "no vector table (embeddings disabled)",
                )

        if vector_ready and vector.table_exists(conn):
            sql_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'memory_vecs'"
            ).fetchone()
            match = re.search(r"float\[(\d+)\]", sql_row["sql"] or "")
            if (
                match
                and embedding is not None
                and embedding.dim is not None
                and int(match.group(1)) != embedding.dim
            ):
                add(
                    "vector_table",
                    "fail",
                    f"table dim {match.group(1)} != configured {embedding.dim}; "
                    "run memserv reindex",
                )
            else:
                add("vector_table", "ok", "dimension matches")
            try:
                rows = vector.count(conn)
                orphaned = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM memory_vecs WHERE memory_id NOT IN ("
                        "SELECT id FROM memories WHERE deleted_at IS NULL)"
                    ).fetchone()[0]
                )
                add(
                    "vectors",
                    "warn" if orphaned else "ok",
                    f"rows={rows}, orphaned={orphaned}",
                )
            except sqlite3.Error as exc:
                add("vectors", "fail", f"could not read vector rows: {exc}")
    except Exception as exc:  # noqa: BLE001 - doctor reports, never crashes
        add("database", "fail", f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            conn.close()

    loaded = [name for name in OPTIONAL_MODULES if name in sys.modules]
    expected = (
        (embedding is not None and embedding.active)
        or settings.decision_backend != "none"
    )
    if loaded and not expected:
        add("imports", "warn", "optional modules imported: " + ", ".join(loaded))
    else:
        add(
            "imports",
            "ok",
            "optional modules loaded: " + (", ".join(loaded) if loaded else "(none)"),
        )

    return DoctorResult(
        ok=not any(check.status == "fail" for check in checks),
        db_path=str(db_path),
        project_root=str(effective_root),
        schema_version=version,
        checks=checks,
    )
