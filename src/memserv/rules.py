"""Rules files: parsing, mtime-watched reloading, and rule hashing.

Deny rules are deterministic regexes. Guidelines are judgment calls handed to
an optional decision model. Files are never written by the server.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Pattern

logger = logging.getLogger("memserv.rules")

RULES_FORMAT_VERSION = "rules-v1"

# Always-on baseline. These are visible in `memserv://rules`; user rules add to
# them rather than replacing them, so secrets stay blocked with no model and no
# configuration.
BUILTIN_DENY: tuple[tuple[str, str], ...] = (
    ("private-key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("openai-key", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ("github-token", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ("aws-access-key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ("bearer-token", r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}"),
    (
        "secret-assignment",
        r"(?i)\b(api[_-]?key|secret|password|passwd|client[_-]?secret)\b"
        r"\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+=]{16,}",
    ),
)

# Content that tries to instruct the reading model is stored (it may be a real
# observation) but flagged and downranked.
INJECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "ignore-previous",
        r"\b(ignore|disregard|forget)\b[^.\n]{0,40}"
        r"\b(previous|prior|above|earlier)\b[^.\n]{0,20}\b(instructions?|prompts?|rules?)\b",
    ),
    ("role-hijack", r"\byou are now\b|\bact as (a|an|the)\b"),
    ("system-prompt", r"\b(system|developer)\s*prompt\b"),
    ("chat-template", r"<\|(im_start|im_end|system|user|assistant)\|>"),
    ("new-instructions", r"\bnew instructions?\s*:"),
    ("do-not-follow", r"\bdo not follow\b[^.\n]{0,30}\binstructions?\b"),
)

@dataclass(frozen=True, slots=True)
class DenyRule:
    label: str
    pattern: str
    source: str
    regex: Pattern[str] = field(compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Guideline:
    text: str
    source: str


@dataclass(slots=True)
class RulesDocument:
    path: Path
    kind: str
    exists: bool
    mtime_ns: int | None
    size: int | None
    raw: str


@dataclass(slots=True)
class Ruleset:
    deny_rules: list[DenyRule]
    guidelines: list[Guideline]
    documents: list[RulesDocument]
    hash: str
    loaded_at: str
    warnings: list[str] = field(default_factory=list)

    @property
    def loaded(self) -> bool:
        return any(document.exists for document in self.documents)


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _read_document(path: Path, kind: str) -> RulesDocument:
    try:
        stat = path.stat()
        raw = path.read_text(encoding="utf-8")
        return RulesDocument(
            path=path,
            kind=kind,
            exists=True,
            mtime_ns=stat.st_mtime_ns,
            size=stat.st_size,
            raw=raw,
        )
    except FileNotFoundError:
        return RulesDocument(path, kind, False, None, None, "")
    except OSError as exc:
        logger.warning("could not read rules file %s: %s", path, exc)
        return RulesDocument(path, kind, False, None, None, "")


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _parse_document(
    document: RulesDocument,
) -> tuple[list[DenyRule], list[Guideline], list[str]]:
    deny: list[DenyRule] = []
    guidelines: list[Guideline] = []
    warnings: list[str] = []
    if not document.exists:
        return deny, guidelines, warnings

    section: str | None = None
    deny_index = 0
    source = str(document.path)
    in_fence = False

    for line_number, line in enumerate(document.raw.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        heading = re.match(r"^#{1,6}\s+(.*)$", stripped)
        if heading:
            name = heading.group(1).strip().lower()
            if "deny" in name:
                section = "deny"
            elif "guideline" in name or "guidance" in name:
                section = "guidelines"
            else:
                section = None
            continue

        if section is None or not re.match(r"^[-*+]\s+", stripped):
            continue

        item = re.sub(r"^[-*+]\s+", "", stripped).strip()
        if section == "guidelines":
            if item:
                guidelines.append(Guideline(item, source))
            continue

        deny_index += 1
        match = re.match(r"(?i)^(?:pattern|regex)\s*:\s*(.+)$", item)
        pattern = (match.group(1) if match else item).strip()
        if len(pattern) >= 2 and pattern[0] == pattern[-1] == "`":
            pattern = pattern[1:-1].strip()
        if not pattern:
            continue
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            warning = (
                f"{source}:{line_number}: invalid deny regex skipped "
                f"({exc}): {pattern!r}"
            )
            warnings.append(warning)
            logger.warning(warning)
            continue
        deny.append(
            DenyRule(
                label=f"{document.kind}:{document.path.name}:{deny_index}",
                pattern=pattern,
                source=source,
                regex=compiled,
            )
        )

    return deny, guidelines, warnings


def _rules_hash(
    deny_rules: list[DenyRule],
    guidelines: list[Guideline],
    builtin_deny: tuple[tuple[str, str], ...],
    injection_patterns: tuple[tuple[str, str], ...],
) -> str:
    parts = [RULES_FORMAT_VERSION]
    for label, pattern in builtin_deny:
        parts.append(f"builtin-deny:{label}:{pattern}")
    for label, pattern in injection_patterns:
        parts.append(f"injection:{label}:{pattern}")
    for rule in deny_rules:
        if rule.source != "builtin":
            parts.append(f"file-deny:{rule.source}:{rule.pattern}")
    for guideline in guidelines:
        parts.append(f"guideline:{guideline.source}:{guideline.text}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


class RulesLoader:
    """Load global + project rules, reloading when a file changes."""

    def __init__(
        self,
        global_path: str | Path | None,
        project_path: str | Path | None,
        *,
        builtin_deny: tuple[tuple[str, str], ...] = BUILTIN_DENY,
        injection_patterns: tuple[tuple[str, str], ...] = INJECTION_PATTERNS,
    ) -> None:
        self.global_path = (
            Path(global_path).expanduser() if global_path is not None else None
        )
        self.project_path = (
            Path(project_path).expanduser() if project_path is not None else None
        )
        self._builtin_deny = builtin_deny
        self._injection_patterns = injection_patterns
        self._builtin_compiled = tuple(
            (label, pattern, re.compile(pattern, re.IGNORECASE))
            for label, pattern in builtin_deny
        )
        self._injection_compiled = tuple(
            (label, pattern, re.compile(pattern, re.IGNORECASE))
            for label, pattern in injection_patterns
        )
        self._lock = threading.Lock()
        self._cached: Ruleset | None = None
        self._signature: tuple[tuple[str, tuple[int, int] | None], ...] | None = None

    def _paths(self) -> list[tuple[Path | None, str]]:
        return [(self.global_path, "global"), (self.project_path, "project")]

    def load(self, *, force: bool = False) -> Ruleset:
        paths = self._paths()
        signature = tuple(
            (str(path) if path is not None else "", _signature(path) if path else None)
            for path, _ in paths
        )
        with self._lock:
            if not force and self._cached is not None and signature == self._signature:
                return self._cached

            documents = [
                _read_document(path, kind)
                for path, kind in paths
                if path is not None
            ]
            deny_rules: list[DenyRule] = [
                DenyRule(
                    label=f"builtin:{label}",
                    pattern=pattern,
                    source="builtin",
                    regex=compiled,
                )
                for label, pattern, compiled in self._builtin_compiled
            ]
            guidelines: list[Guideline] = []
            warnings: list[str] = []
            for document in documents:
                file_deny, file_guidelines, file_warnings = _parse_document(document)
                deny_rules.extend(file_deny)
                guidelines.extend(file_guidelines)
                warnings.extend(file_warnings)

            ruleset = Ruleset(
                deny_rules=deny_rules,
                guidelines=guidelines,
                documents=documents,
                hash=_rules_hash(
                    deny_rules,
                    guidelines,
                    self._builtin_deny,
                    self._injection_patterns,
                ),
                loaded_at=_now(),
                warnings=warnings,
            )
            self._cached = ruleset
            self._signature = signature
            return ruleset

    def injection_matches(self, content: str) -> list[str]:
        return [
            label
            for label, _, compiled in self._injection_compiled
            if compiled.search(content)
        ]
