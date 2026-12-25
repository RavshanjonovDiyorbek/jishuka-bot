"""Smart sticker & GIF mood taxonomy, emoji mapping, and synonym resolution."""

from __future__ import annotations

STICKER_TAGS: tuple[str, ...] = (
    "love",
    "blush",
    "laugh",
    "angry",
    "sad",
    "shock",
    "tease",
    "hi",
    "cool",
    "hug",
    "tired",
    "jealous",
)

STICKER_TAG_LABELS: dict[str, str] = {
    "love": "❤️ Sevgi/Mehr",
    "blush": "😊 Uyatchan",
    "laugh": "😂 Kulgi",
    "angry": "😤 Araz/Jahl",
    "sad": "😢 Xafa",
    "shock": "😱 Hayron",
    "tease": "😏 Sho'x/Hazil",
    "hi": "👋 Salom/Xayr",
    "cool": "🔥 Zo'r/Maqtov",
    "hug": "🤗 Quchoqlash",
    "tired": "😴 Charchagan",
    "jealous": "😒 Rashk",
}

STICKER_TAG_SYNONYMS: dict[str, str] = {
    "happy": "laugh",
    "smile": "laugh",
    "funny": "laugh",
    "lol": "laugh",
    "mad": "angry",
    "annoyed": "angry",
    "pout": "angry",
    "cry": "sad",
    "upset": "sad",
    "shy": "blush",
    "cute": "blush",
    "flirt": "love",
    "kiss": "love",
    "heart": "love",
    "warm": "love",
    "bye": "hi",
    "hello": "hi",
    "wave": "hi",
    "sleep": "tired",
    "sleepy": "tired",
    "bored": "tired",
    "wow": "shock",
    "surprised": "shock",
    "omg": "shock",
    "fire": "cool",
    "nice": "cool",
    "wink": "tease",
    "playful": "tease",
    "smirk": "tease",
    "cuddle": "hug",
    "envy": "jealous",
    "suspicious": "jealous",
}

EMOJI_TO_STICKER_TAG: dict[str, str] = {
    # love
    "❤️": "love", "❤": "love", "💕": "love", "💖": "love", "💗": "love", "💓": "love",
    "💞": "love", "💘": "love", "💝": "love", "😍": "love", "🥰": "love", "😘": "love",
    "😗": "love", "😙": "love", "😚": "love", "💋": "love", "♥️": "love", "🫶": "love",
    # blush
    "😊": "blush", "☺️": "blush", "☺": "blush", "😳": "blush", "🙈": "blush",
    "🥺": "blush", "🤭": "blush", "🫣": "blush", "🌸": "blush",
    # laugh
    "😂": "laugh", "🤣": "laugh", "😁": "laugh", "😆": "laugh", "😄": "laugh",
    "😃": "laugh", "😀": "laugh", "😹": "laugh", "💀": "laugh", "🤪": "laugh",
    # angry
    "😤": "angry", "😡": "angry", "🤬": "angry", "😠": "angry", "💢": "angry",
    "🙄": "angry", "😑": "angry",
    # sad
    "😢": "sad", "😭": "sad", "😞": "sad", "😔": "sad", "😟": "sad",
    "☹️": "sad", "🙁": "sad", "💔": "sad", "😿": "sad", "😥": "sad", "😓": "sad",
    # shock
    "😱": "shock", "🤯": "shock", "😲": "shock", "😮": "shock", "😯": "shock",
    "😨": "shock", "😰": "shock", "😧": "shock", "❗": "shock", "❓": "shock", "🤔": "shock",
    # tease
    "😏": "tease", "😉": "tease", "😜": "tease", "😝": "tease", "😛": "tease",
    "😈": "tease", "🙃": "tease", "😎": "cool", "😼": "tease", "💅": "tease",
    # hi
    "👋": "hi", "🫡": "hi", "✌️": "hi", "✌": "hi", "🙏": "hi", "🤝": "hi",
    # cool
    "🔥": "cool", "💯": "cool", "👍": "cool", "👏": "cool", "🎉": "cool",
    "🥳": "cool", "🤩": "cool", "✨": "cool", "⭐": "cool", "💪": "cool", "👌": "cool",
    # hug
    "🤗": "hug", "🫂": "hug", "🤍": "hug", "🥹": "hug",
    # tired
    "😴": "tired", "🥱": "tired", "😪": "tired", "😩": "tired", "😫": "tired",
    "🥴": "tired", "😵": "tired", "☕": "tired",
    # jealous
    "🤨": "jealous", "🧐": "jealous", "👀": "jealous", "😒": "jealous",
}


def normalize_sticker_tag(tag: str) -> str | None:
    """Normalize a raw tag or synonym into one of the canonical STICKER_TAGS."""
    clean = (tag or "").strip().lower().strip("[]#.,! ")
    if not clean:
        return None
    if clean in STICKER_TAGS:
        return clean
    if clean in STICKER_TAG_SYNONYMS:
        return STICKER_TAG_SYNONYMS[clean]
    for candidate in STICKER_TAGS:
        if candidate in clean:
            return candidate
    return None


def resolve_saved_sticker_tag(requested_tag: str, available_tags: set[str]) -> str | None:
    """Resolve an AI-requested sticker tag to an actually saved tag via exact match or synonym."""
    if not requested_tag or not available_tags:
        return None
    clean = requested_tag.strip().lower()
    if clean in available_tags:
        return clean
    canonical = normalize_sticker_tag(clean)
    if canonical and canonical in available_tags:
        return canonical
    # Try reverse synonyms: if model asked for canonical tag, match any saved synonym
    if canonical:
        for syn, target in STICKER_TAG_SYNONYMS.items():
            if target == canonical and syn in available_tags:
                return syn
    return None


def classify_sticker_emoji(emoji: str) -> str | None:
    """Map a Telegram sticker emoji string to a canonical mood tag if recognized."""
    if not emoji:
        return None
    stripped = emoji.strip()
    if stripped in EMOJI_TO_STICKER_TAG:
        return EMOJI_TO_STICKER_TAG[stripped]
    for ch in stripped:
        if ch in EMOJI_TO_STICKER_TAG:
            return EMOJI_TO_STICKER_TAG[ch]
    return None
