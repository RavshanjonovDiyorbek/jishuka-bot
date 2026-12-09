"""Post-processing quality guard: morphological fixes, control-tag cleanup, and opener deduplication."""

from __future__ import annotations

import re

_MORPH_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bqilar\s+anding\b", re.IGNORECASE), "qilarding"),
    (re.compile(r"\bqilar\s+eding\b", re.IGNORECASE), "qilarding"),
)

_LEAKED_CONTROL_TAG_RE = re.compile(
    r"\[(?:mood|react|sticker)\s*:[^\]]*\]"
    r"|<(?:remind(?:\s+at=[\"'][^\"']*[\"'])?|user_vibe|media_note|voice)\b[^>]*>.*?</(?:remind|user_vibe|media_note|voice)>"
    r"|</?(?:remind(?:\s+at=[\"'][^\"']*[\"'])?|user_vibe|media_note|voice)\b[^>]*>",
    re.IGNORECASE | re.DOTALL,
)

_OPENER_RE = re.compile(
    r"^\s*(voo*y+|hm+|ee+h?|ha+a+|eh+|oho+|aha+)(?:[,\.\!\?\~\-\s—…]+)(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_SPACE_RE = re.compile(r"\s{2,}")


def sanitize_uzbek_reply(text: str) -> str:
    """Fix known LLM morphological glitches, strip leaked control tags, and normalize whitespace."""
    if not text:
        return ""
    cleaned = _LEAKED_CONTROL_TAG_RE.sub(" ", text)
    for pattern, repl in _MORPH_FIXES:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _extract_opener(text: str) -> tuple[str, str] | None:
    m = _OPENER_RE.match(text)
    if not m:
        return None
    raw_opener = m.group(1).lower()
    # Normalize stretched vowels: voooy -> voy, haaa -> ha, eee -> e, hmmm -> hm
    normalized = re.sub(r"(.)\1+", r"\1", raw_opener)
    rest = m.group(2).strip()
    return normalized, rest


def dedupe_opener(text: str, recent_bot_replies: list[str]) -> str:
    """Strip a leading interjection if the exact normalized opener appeared in the last 2 bot replies."""
    if not text or not recent_bot_replies:
        return text
    parsed = _extract_opener(text)
    if not parsed:
        return text
    opener_norm, rest = parsed
    if len(rest) < 12:
        return text

    recent_openers: set[str] = set()
    for prev in recent_bot_replies[:2]:
        prev_parsed = _extract_opener(str(prev or ""))
        if prev_parsed:
            recent_openers.add(prev_parsed[0])

    if opener_norm in recent_openers:
        return rest[0].upper() + rest[1:]
    return text
