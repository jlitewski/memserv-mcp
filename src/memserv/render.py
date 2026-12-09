"""Text rendering shared by tools and the prime budget estimator."""

from __future__ import annotations

from .models import MemoryCard

MAX_LINE_CHARS = 600


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token); used for budget accounting."""
    return max(1, (len(text) + 3) // 4)


def _trim(label: str) -> str:
    label = " ".join(label.split())
    if len(label) > MAX_LINE_CHARS:
        label = label[:MAX_LINE_CHARS].rstrip() + "…"
    return label


def card_line(card: MemoryCard) -> str:
    """One compact, metadata-rich line for a model-readable card."""
    label = _trim(card.summary or card.content)
    bits = [
        f"kind={card.kind}",
        f"trust={card.trust}",
        f"importance={card.importance:.2f}",
        f"uid={card.uid}",
        f"ns={card.namespace}",
    ]
    if card.slot_key:
        bits.append(f"slot={card.slot_key}")
    if card.tags:
        bits.append("tags=" + ",".join(card.tags))
    if card.flagged:
        bits.append("FLAGGED")
    if card.deleted:
        bits.append("DELETED")
    return f"- [{', '.join(bits)}] {label}"
