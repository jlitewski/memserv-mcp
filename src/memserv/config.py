"""Configuration loading.

Precedence: CLI overrides > environment > defaults.  v0.1.0 reads the
environment; model/embedding backends are configured but inert until their
milestones land.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .paths import (
    default_db_path,
    default_global_rules_path,
    default_model_dir,
)


def _env(environ: dict[str, str], key: str, default: str) -> str:
    value = environ.get(key, default)
    return value if value != "" else default


def _env_path(environ: dict[str, str], key: str, default: Path) -> Path:
    value = environ.get(key, "")
    return Path(value).expanduser() if value else default


def _env_int(environ: dict[str, str], key: str, default: int) -> int:
    raw = environ.get(key)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_optional(environ: dict[str, str], key: str) -> str | None:
    value = environ.get(key, "").strip()
    return value or None


def display_url(value: str | None) -> str | None:
    """Strip credentials from a URL before showing it in stats or doctor."""
    if not value:
        return value
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(value)
    if parts.username is None and parts.password is None:
        return value
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))


def is_official_openai(base_url: str | None) -> bool:
    """Whether an endpoint is the official OpenAI host (or no host was set)."""
    if not base_url:
        return True
    from urllib.parse import urlsplit

    host = (urlsplit(base_url).hostname or "").lower()
    return host == "api.openai.com" or host.endswith(".api.openai.com")


@dataclass(frozen=True, slots=True)
class Settings:
    db_path: Path = field(default_factory=default_db_path)
    project_root: Path | None = None
    embed_backend: str = "none"
    embed_model: str = ""
    embed_base_url: str | None = None
    embed_dim: int | None = None
    embed_ephemeral: bool = False
    embed_backfill: int = 200
    model_dir: Path = field(default_factory=default_model_dir)
    decision_backend: str = "none"
    decision_model: str = ""
    decision_base_url: str | None = None
    decision_min_confidence: float = 0.55
    decision_max_tokens: int = 7000
    global_rules: Path = field(default_factory=default_global_rules_path)
    policy_fail_mode: str = "open"
    policy_timeout: float = 10.0
    ollama_host: str = "http://localhost:11434"
    max_content_bytes: int = 65536
    max_rows_per_ns: int = 0
    openai_api_key: str | None = field(default=None, repr=False)


def load_settings(environ: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ) if environ is None else environ

    project_root_raw = env.get("MEMSERV_PROJECT_ROOT", "")
    project_root = (
        Path(project_root_raw).expanduser().resolve() if project_root_raw else None
    )

    embed_dim_raw = env.get("MEMSERV_EMBED_DIM", "")
    embed_dim = int(embed_dim_raw) if embed_dim_raw else None

    decision_min_confidence_raw = _env(
        env, "MEMSERV_DECISION_MIN_CONFIDENCE", "0.55"
    )
    try:
        decision_min_confidence = float(decision_min_confidence_raw)
    except ValueError as exc:
        raise ValueError(
            "MEMSERV_DECISION_MIN_CONFIDENCE must be a number"
        ) from exc
    if not 0.0 <= decision_min_confidence <= 1.0:
        raise ValueError(
            "MEMSERV_DECISION_MIN_CONFIDENCE must be between 0 and 1"
        )

    policy_timeout_raw = env.get("MEMSERV_POLICY_TIMEOUT", "") or "10"
    try:
        policy_timeout = float(policy_timeout_raw)
    except ValueError as exc:
        raise ValueError("MEMSERV_POLICY_TIMEOUT must be a number") from exc
    if policy_timeout <= 0:
        raise ValueError("MEMSERV_POLICY_TIMEOUT must be positive")

    return Settings(
        db_path=_env_path(env, "MEMSERV_DB", default_db_path(env=env)),
        project_root=project_root,
        embed_backend=_env(env, "MEMSERV_EMBED_BACKEND", "none").lower(),
        embed_model=env.get("MEMSERV_EMBED_MODEL", ""),
        embed_base_url=_env_optional(env, "MEMSERV_EMBED_BASE_URL"),
        embed_dim=embed_dim,
        embed_ephemeral=(
            _env(env, "MEMSERV_EMBED_EPHEMERAL", "0").strip().lower()
            not in ("0", "", "false", "no")
        ),
        embed_backfill=_env_int(env, "MEMSERV_EMBED_BACKFILL", 200),
        model_dir=_env_path(env, "MEMSERV_MODEL_DIR", default_model_dir(env=env)),
        decision_backend=_env(env, "MEMSERV_DECISION_BACKEND", "none").lower(),
        decision_model=env.get("MEMSERV_DECISION_MODEL", ""),
        decision_base_url=_env_optional(env, "MEMSERV_DECISION_BASE_URL"),
        decision_max_tokens=_env_int(env, "MEMSERV_DECISION_MAX_TOKENS", 7000),
        global_rules=_env_path(
            env, "MEMSERV_GLOBAL_RULES", default_global_rules_path(env=env)
        ),
        policy_fail_mode=_env(env, "MEMSERV_POLICY_FAIL_MODE", "open").lower(),
        policy_timeout=policy_timeout,
        decision_min_confidence=decision_min_confidence,
        ollama_host=_env(env, "OLLAMA_HOST", "http://localhost:11434"),
        max_content_bytes=_env_int(env, "MEMSERV_MAX_CONTENT_BYTES", 65536),
        max_rows_per_ns=_env_int(env, "MEMSERV_MAX_ROWS_PER_NS", 0),
        openai_api_key=env.get("OPENAI_API_KEY") or None,
    )
