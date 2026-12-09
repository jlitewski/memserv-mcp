"""Pydantic contracts for tool inputs and outputs."""

from __future__ import annotations

import math
import re
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Kind = Literal["fact", "preference", "episode", "procedure", "plan", "warning"]
Retention = Literal["durable", "ephemeral"]
RetentionFilter = Literal["durable", "ephemeral", "any"]
Trust = Literal["user", "agent", "external"]
Scope = Literal["project", "global", "all"]
NamespaceSelector = Literal["project", "global"]
RecallMode = Literal["auto", "lexical", "hybrid", "vector"]
RecallMatch = Literal["any", "all"]
OnConflict = Literal["error", "ignore", "replace"]

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw]?)\s*$", re.IGNORECASE)
_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_ttl(value: str | int | float | None) -> timedelta | None:
    """Parse ``"90m"``, ``"2h"``, ``"1d"`` or a number of seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("ttl must be a positive, finite number of seconds")
    else:
        match = _DURATION_RE.match(value)
        if not match:
            raise ValueError(
                f"invalid ttl {value!r}; use a number of seconds or a duration "
                "like '30m', '2h', '1d'"
            )
        amount, unit = match.groups()
        seconds = float(amount) * _UNIT_SECONDS[unit.lower()]
        if seconds <= 0:
            raise ValueError("ttl must be positive")
    try:
        return timedelta(seconds=seconds)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"ttl {value!r} is too large") from exc


class MemorizeItem(BaseModel):
    """One item in a batch write."""

    content: str = Field(min_length=1)
    kind: Kind = "fact"
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    ttl: str | int | float | None = None
    retention: Retention = "durable"
    namespace: NamespaceSelector = "project"
    slot_key: str | None = None
    on_conflict: OnConflict = "error"
    idempotency_key: str | None = None
    trust: Trust = "agent"
    source: str | None = None
    source_ref: str | None = None
    session_id: str | None = None
    force: bool = False

    @field_validator(
        "summary",
        "slot_key",
        "idempotency_key",
        "source",
        "source_ref",
        "session_id",
    )
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class Patch(BaseModel):
    """A policy `modify` verdict's adjustments."""

    model_config = ConfigDict(extra="forbid")

    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    summary: str | None = None
    kind: Kind | None = None
    trust: Trust | None = None
    tags: list[str] | None = None

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class MemoryCard(BaseModel):
    uid: str
    namespace: str
    kind: Kind
    content: str
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)
    importance: float
    confidence: float
    trust: Trust
    flagged: bool = False
    retention: Retention
    slot_key: str | None = None
    source: str | None = None
    source_ref: str | None = None
    created_at: str
    updated_at: str
    expires_at: str | None = None
    expired: bool = False
    deleted: bool = False
    delete_reason: str | None = None
    access_count: int = 0
    score: float | None = None


class WriteResult(BaseModel):
    stored: bool
    uid: str | None = None
    namespace: str | None = None
    slot_key: str | None = None
    replayed: bool = False
    deduplicated: bool = False
    superseded: str | None = None
    ignored: bool = False
    conflict: MemoryCard | None = None
    decision: Literal["allow", "deny", "modify"] = "allow"
    reason: str | None = None
    degraded: bool = False
    applied_patch: Patch | None = None
    warnings: list[str] = Field(default_factory=list)


class PolicyOutcome(BaseModel):
    decision: Literal["allow", "deny", "modify"] = "allow"
    reason: str | None = None
    patch: Patch | None = None
    flagged: bool = False
    injection_matches: list[str] = Field(default_factory=list)
    deny_matches: list[str] = Field(default_factory=list)
    degraded: bool = False
    source: Literal["deterministic", "llm", "cache", "fallback"] = "deterministic"
    backend: str = "none"
    model: str | None = None
    rules_hash: str
    policy_ver: str
    warnings: list[str] = Field(default_factory=list)


class UpdateResult(BaseModel):
    updated: bool
    uid: str
    decision: Literal["allow", "deny", "modify"] = "allow"
    reason: str | None = None
    degraded: bool = False
    memory: MemoryCard | None = None


class AuditItem(BaseModel):
    uid: str
    decision: Literal["allow", "deny", "modify"]
    reason: str | None = None
    stale: bool = False
    action: Literal["none", "soft_delete", "update"] = "none"
    flagged: bool = False
    degraded: bool = False
    patch: Patch | None = None
    applied: bool = False


class AuditResult(BaseModel):
    scope: Scope
    dry_run: bool
    examined: int
    denied: int
    modified: int
    stale: int
    backend: str = "none"
    model: str | None = None
    policy_ver: str
    items: list[AuditItem] = Field(default_factory=list)


class ConsolidationCluster(BaseModel):
    primary_uid: str
    before_content: str
    merged_content: str
    before_tags: list[str] = Field(default_factory=list)
    after_tags: list[str] = Field(default_factory=list)
    loser_uids: list[str] = Field(default_factory=list)
    similarity: float
    method: Literal["exact", "trigram", "vector"]
    applied: bool = False


class ConsolidationResult(BaseModel):
    scope: Scope
    dry_run: bool
    examined: int
    clusters: int
    mergeable: int
    merged_memories: int
    applied: int
    truncated: bool
    items: list[ConsolidationCluster] = Field(default_factory=list)


class ReindexResult(BaseModel):
    backend: str
    model: str
    dim: int
    embedded: int
    failed: int
    pending: int
    vector_rows: int
    status: str


class BatchWriteResult(BaseModel):
    items: list[WriteResult]
    stored_count: int
    atomic: bool = False
    aborted: bool = False


class RecallResult(BaseModel):
    query: str
    memories: list[MemoryCard]
    count: int
    mode: Literal["lexical", "hybrid", "vector"] = "lexical"
    match: RecallMatch = "any"
    offset: int = 0
    total: int | None = None
    as_of: str | None = None
    has_more: bool = False
    next_offset: int | None = None
    degraded: bool = False
    reason: str | None = None
    truncated: bool = False


class TimelineResult(BaseModel):
    memories: list[MemoryCard]
    count: int
    offset: int = 0
    total: int = 0
    has_more: bool = False
    next_offset: int | None = None


class PrimeResult(BaseModel):
    scope: Scope
    budget: int
    tokens_used: int
    truncated: bool
    include_ephemeral: bool
    project_namespace: str | None = None
    preferences: list[MemoryCard] = Field(default_factory=list)
    conventions: list[MemoryCard] = Field(default_factory=list)
    facts: list[MemoryCard] = Field(default_factory=list)
    plans: list[MemoryCard] = Field(default_factory=list)
    warnings: list[MemoryCard] = Field(default_factory=list)
    recent: list[MemoryCard] = Field(default_factory=list)
    total: int = 0


class SlotResult(BaseModel):
    slot_key: str
    memories: list[MemoryCard]
    count: int


class ForgetResult(BaseModel):
    forgotten: list[str]
    count: int
    hard: bool = False


class LinkResult(BaseModel):
    linked: bool
    from_uid: str
    to_uid: str
    relation: str


class RelatedResult(BaseModel):
    uid: str
    memories: list[MemoryCard]
    count: int


class FeedbackResult(BaseModel):
    uid: str
    query: str
    useful: bool
    useful_count: int
    not_useful_count: int
    boost: float


class NamespaceStats(BaseModel):
    name: str
    path: str | None
    kind: str
    live: int
    tombstoned: int


class StatsResult(BaseModel):
    version: str
    schema_version: int
    db_path: str
    project_root: str | None
    project_namespace: str | None
    namespaces: list[NamespaceStats]
    live: int
    tombstoned: int
    ephemeral_live: int
    expired_live: int = 0
    kinds: dict[str, int]
    embed_backend: str
    embed_model: str | None = None
    embed_base_url: str | None = None
    embed_dim: int | None
    embed_status: str = "disabled"
    embed_error: str | None = None
    embedding_counts: dict[str, int] = Field(default_factory=dict)
    vector_rows: int = 0
    decision_backend: str
    decision_model: str | None = None
    decision_base_url: str | None = None
    policy_ver: str = ""
    rules_hash: str = ""
    rules_loaded: bool = False
    guidelines_inert: bool = False
    pending_embeddings: int


class MemoryCardList(BaseModel):
    memories: list[MemoryCard]
    count: int


def clamp_importance(value: float) -> float:
    return max(0.0, min(1.0, value))


def clean_tags(tags: list[str] | None) -> list[str]:
    if not tags:
        return []
    seen: dict[str, None] = {}
    for tag in tags:
        name = tag.strip().lower()
        if name and name not in seen:
            seen[name] = None
    return list(seen)
