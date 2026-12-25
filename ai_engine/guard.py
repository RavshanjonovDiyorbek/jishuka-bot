"""Post-processing quality guard: morphological fixes, control-tag cleanup, and opener deduplication."""

from __future__ import annotations

import re

_MORPH_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bqilar\s+anding\b", re.IGNORECASE), "qilarding"),
    (re.compile(r"\bqilar\s+eding\b", re.IGNORECASE), "qilarding"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})(?:vopsan|vapsan)(mi|)\b", re.IGNORECASE), r"\1vossan\2"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})vopman\b", re.IGNORECASE), r"\1vomman"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})vopti\b", re.IGNORECASE), r"\1votti"),
    (re.compile(r"\bqulyapsan(mi|)\b", re.IGNORECASE), r"kulyapsan\1"),
    (re.compile(r"\buzing\b", re.IGNORECASE), "o'zing"),
    (re.compile(r"\buzim\b", re.IGNORECASE), "o'zim"),
    (re.compile(r"\bsho['’‘ʻ`]?xvorstan", re.IGNORECASE), "sho'x"),
    (re.compile(r"\bishonmas\s+ang\b", re.IGNORECASE), "ishonmasang"),
    (re.compile(r"\bketasan\s+mi\b", re.IGNORECASE), "ketasanmi"),
    (re.compile(r"\b([A-Za-z'ʻ]{3,}m)\s+(ading(?:mi)?|adim|adik|adingiz|asiz|asan|aman|adi)\b", re.IGNORECASE), r"\1\2"),
    (re.compile(r"\b([A-Za-z'ʻ]{2,}gan)\s+(ing(?:ni|iz|ga|da|dan)?)\b", re.IGNORECASE), r"\1\2"),
    (re.compile(r"([A-Za-z])\s+'([A-Za-z])"), r"\1'\2"),
)

_SCOLDING_LAUGH_EMOJI_RE = re.compile(r"[🤣😂]+")
_SCOLDING_CUES: tuple[str, ...] = ("so'kinish", "sokinish", "gapingni qara", "uyalmaysanmi")

_LEAKED_CONTROL_TAG_RE = re.compile(
    r"\[(?:mood|react|sticker)\s*:[^\]]*\]"
    r"|\[(?:giggles|laughs|sighs|softly|whispers|excited|short pause|gasp|cheerfully)\]"
    r"|<(?:remind(?:\s+at=[\"'][^\"']*[\"'])?|user_vibe|media_note|voice)\b[^>]*>.*?</(?:remind|user_vibe|media_note|voice)>"
    r"|</?(?:remind(?:\s+at=[\"'][^\"']*[\"'])?|user_vibe|media_note|voice)\b[^>]*>",
    re.IGNORECASE | re.DOTALL,
)

_LEADING_FILLER_RE = re.compile(
    r"^\s*(?:asalim|oho+|rostini\s+aytsam|rostdan\s+aytganda|nazarimda)\s*[,\!\.\—…\-:]+\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_OPENER_RE = re.compile(
    r"^\s*(voo*y+|hm+|ee+h?|ha+a+|eh+|oho+|aha+|xo'sh|xosh|qiziq|albatta|tushunarli)(?:[,\.\!\?\~\-\s—…]+)(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_SPACE_RE = re.compile(r"\s{2,}")


_CYR_TO_LAT_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("Ё", "Yo"), ("ё", "yo"),
    ("Ю", "Yu"), ("ю", "yu"),
    ("Я", "Ya"), ("я", "ya"),
    ("Ш", "Sh"), ("ш", "sh"),
    ("Ч", "Ch"), ("ч", "ch"),
    ("Ў", "O'"), ("ў", "o'"),
    ("Ғ", "G'"), ("ғ", "g'"),
    ("Ц", "Ts"), ("ц", "ts"),
    ("Щ", "Shch"), ("щ", "shch"),
)

_CYR_TO_LAT_SINGLE: dict[str, str] = {
    "а": "a", "А": "A", "б": "b", "Б": "B", "в": "v", "В": "V", "г": "g", "Г": "G",
    "д": "d", "Д": "D", "е": "e", "Е": "E", "ж": "j", "Ж": "J", "з": "z", "З": "Z",
    "и": "i", "И": "I", "й": "y", "Й": "Y", "к": "k", "К": "K", "қ": "q", "Қ": "Q",
    "л": "l", "Л": "L", "м": "m", "М": "M", "н": "n", "Н": "N", "о": "o", "О": "O",
    "п": "p", "П": "P", "р": "r", "Р": "R", "с": "s", "С": "S", "т": "t", "Т": "T",
    "у": "u", "У": "U", "ф": "f", "Ф": "F", "х": "x", "Х": "X", "ҳ": "h", "Ҳ": "H",
    "ъ": "'", "Ъ": "'", "ь": "", "Ь": "", "э": "e", "Э": "E", "ы": "i", "Ы": "I",
}

_CYR_CHAR_RE = re.compile(r"[\u0400-\u04FF]")
_LAT_CHAR_RE = re.compile(r"[A-Za-z]")


def _transliterate_stray_cyrillic(text: str) -> str:
    """Convert stray Cyrillic words inside a predominantly Latin Uzbek reply (e.g. 'дедим-да' -> 'dedim-da')."""
    cyr_count = len(_CYR_CHAR_RE.findall(text))
    if cyr_count == 0:
        return text
    lat_count = len(_LAT_CHAR_RE.findall(text))
    if lat_count < 12 or lat_count < cyr_count * 2:
        return text
    out = text
    for src, dst in _CYR_TO_LAT_DIGRAPHS:
        out = out.replace(src, dst)
    return "".join(_CYR_TO_LAT_SINGLE.get(ch, ch) for ch in out)


def sanitize_uzbek_reply(text: str) -> str:
    """Fix known LLM morphological glitches, Turkish ı, stray Cyrillic, leaked tags, and leading filler."""
    if not text:
        return ""
    cleaned = _LEAKED_CONTROL_TAG_RE.sub(" ", text)
    cleaned = cleaned.replace("ı", "i").replace("İ", "I")
    cleaned = _transliterate_stray_cyrillic(cleaned)
    for pattern, repl in _MORPH_FIXES:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    m_filler = _LEADING_FILLER_RE.match(cleaned)
    if m_filler and len(m_filler.group(1).strip()) >= 10:
        rest = m_filler.group(1).strip()
        cleaned = rest[0].upper() + rest[1:]
    lowered = cleaned.lower()
    if any(cue in lowered for cue in _SCOLDING_CUES):
        cleaned = _SPACE_RE.sub(" ", _SCOLDING_LAUGH_EMOJI_RE.sub("", cleaned)).strip()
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
