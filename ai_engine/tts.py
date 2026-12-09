"""TTS clients: Gemini 2.5 Flash TTS (Anti-Acting Phone Voice), ElevenLabs, Kotib AI & Fish Audio."""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import shutil
import subprocess
import threading
import time
from typing import Any

import httpx

logger = logging.getLogger("jishuka-tts")

_URL_RE = re.compile(r"https?://\S+")
_AUDIO_TAG_TOKEN_RE = re.compile(
    r"(\[(?:giggles|laughs|sighs|softly|whispers|excited|short pause|gasp|cheerfully)\])",
    flags=re.IGNORECASE,
)
_MARKDOWN_RE = re.compile(r"[*_`~#>]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_APOSTROPHE_RE = re.compile(r"[’‘`ʻʹʼ´]")
_ELONGATED_RE = re.compile(r"([a-zA-Zа-яА-Я])\1{2,}")
_SPACE_RE = re.compile(r"\s+")

_UZ_ABBREVIATIONS: dict[str, str] = {
    "slm": "salom",
    "nma": "nima",
    "xop": "xo'p",
    "kn": "keyin",
}


def _case_repl(replacement: str):
    def _fn(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.isupper() and len(word) > 1:
            return replacement.upper()
        if word[0].isupper():
            return replacement[0].upper() + replacement[1:]
        return replacement

    return _fn


_TASHKENT_WHOLE_SWAPS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(r"\bnima qilyapsan\b", re.IGNORECASE), _case_repl("nima qivossan")),
    (re.compile(r"\boz\s*gina shirin so'zlarim bilan\b", re.IGNORECASE), _case_repl("hozi")),
    (re.compile(r"\bbo'lib qolibdi\b", re.IGNORECASE), _case_repl("bo'p qopti")),
    (re.compile(r"\bbo'lib qolgan edim\b", re.IGNORECASE), _case_repl("bo'p qoluvdim")),
    (re.compile(r"\baytib yuboribman\b", re.IGNORECASE), _case_repl("etvoribman")),
    (re.compile(r"\baytib yubor\b", re.IGNORECASE), _case_repl("etvor")),
    (re.compile(r"\btashlab yubor\b", re.IGNORECASE), _case_repl("tashavor")),
    (re.compile(r"\bqilib yubor\b", re.IGNORECASE), _case_repl("qivor")),
    (re.compile(r"\bqilar\s+anding\b", re.IGNORECASE), _case_repl("qilarding")),
    (re.compile(r"\bqilar\s+eding\b", re.IGNORECASE), _case_repl("qilarding")),
    (re.compile(r"\bbir zumda\b", re.IGNORECASE), _case_repl("darrov")),
    (re.compile(r"\bqistayverma\b", re.IGNORECASE), _case_repl("shoshiltiruvirma")),
    (re.compile(r"\bolib kel\b", re.IGNORECASE), _case_repl("obke")),
    (re.compile(r"\bbo'lib\b", re.IGNORECASE), _case_repl("bo'p")),
    (re.compile(r"\bqilib\b", re.IGNORECASE), _case_repl("qip")),
    (re.compile(r"\bkelib\b", re.IGNORECASE), _case_repl("kep")),
    (re.compile(r"\bolib\b", re.IGNORECASE), _case_repl("op")),
    (re.compile(r"\btashlayman\b", re.IGNORECASE), _case_repl("tashiman")),
    (re.compile(r"\bqilyapsan\b", re.IGNORECASE), _case_repl("qivossan")),
    (re.compile(r"\bqilyapman\b", re.IGNORECASE), _case_repl("qivomman")),
    (re.compile(r"\bbo'lyapti\b", re.IGNORECASE), _case_repl("bo'votti")),
    (re.compile(r"\bbo'lopti\b", re.IGNORECASE), _case_repl("bo'pti")),
    (re.compile(r"\bqayerda\b", re.IGNORECASE), _case_repl("qatta")),
    (re.compile(r"\bqayerga\b", re.IGNORECASE), _case_repl("qatga")),
    (re.compile(r"\bqayerdan\b", re.IGNORECASE), _case_repl("qattan")),
    (re.compile(r"\bkeyinroq\b", re.IGNORECASE), _case_repl("keyinro")),
    (re.compile(r"\baytaman\b", re.IGNORECASE), _case_repl("etaman")),
    (re.compile(r"\baytib\b", re.IGNORECASE), _case_repl("etib")),
    (re.compile(r"\bbilmayman\b", re.IGNORECASE), _case_repl("bilmiman")),
    (re.compile(r"\buxlayman\b", re.IGNORECASE), _case_repl("uxliman")),
    (re.compile(r"\bbiroz\b", re.IGNORECASE), _case_repl("ozgina")),
    (re.compile(r"\bmening\b", re.IGNORECASE), _case_repl("mani")),
    (re.compile(r"\bsening\b", re.IGNORECASE), _case_repl("sani")),
    (re.compile(r"\bmenga\b", re.IGNORECASE), _case_repl("manga")),
    (re.compile(r"\bsenga\b", re.IGNORECASE), _case_repl("sanga")),
    (re.compile(r"\bmen\b", re.IGNORECASE), _case_repl("man")),
    (re.compile(r"\bvaqt\b", re.IGNORECASE), _case_repl("voqt")),
    (re.compile(r"\bhozir\b", re.IGNORECASE), _case_repl("hozi")),
]

_TASHKENT_SUFFIX_SWAPS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(r"([a-zA-Z'ʻ]{2,})gan edim\b", re.IGNORECASE), r"\1uvdim"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})gan eding\b", re.IGNORECASE), r"\1uvding"),
    (re.compile(r"\b(bo'l|qil|kel)mayman\b", re.IGNORECASE), lambda m: m.group(1)[:-1] + "miman"),
    (re.compile(r"\b(bo'l|qil|kel)maysan(mi|)\b", re.IGNORECASE), lambda m: m.group(1)[:-1] + "misan" + m.group(2)),
    (re.compile(r"\b(bo'l|qil|kel)maydi(-ku|-da|-yu|)\b", re.IGNORECASE), lambda m: m.group(1)[:-1] + "midi" + m.group(2)),
    (re.compile(r"([a-zA-Z'ʻ]{2,})mayman\b", re.IGNORECASE), r"\1miman"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})maysan(mi|)\b", re.IGNORECASE), r"\1misan\2"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})maydi(-ku|-da|-yu|)\b", re.IGNORECASE), r"\1midi\2"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})larni\b", re.IGNORECASE), r"\1lani"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})lardan\b", re.IGNORECASE), r"\1ladan"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})larga\b", re.IGNORECASE), r"\1laga"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})larda\b", re.IGNORECASE), r"\1lada"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})sangiz\b", re.IGNORECASE), r"\1sez"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})manki\b", re.IGNORECASE), r"\1man,"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})(?:vopsan|vapsan|vassan)(mi|)\b", re.IGNORECASE), r"\1vossan\2"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})yapman\b", re.IGNORECASE), r"\1vomman"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})yapsan(mi|)\b", re.IGNORECASE), r"\1vossan\2"),
    (re.compile(r"([a-zA-Z'ʻ]{2,})yapti\b", re.IGNORECASE), r"\1votti"),
]

_LORE_PHONETICS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bOvergeared\b", re.IGNORECASE), "Overgird"),
    (re.compile(r"\bBow\s+Saint\b", re.IGNORECASE), "Bou Seynt"),
    (re.compile(r"\bSatisfy\b", re.IGNORECASE), "Satisfay"),
    (re.compile(r"\bJishuka\b", re.IGNORECASE), "Jishuka"),
]

MOOD_VOICE_SETTINGS: dict[str, dict[str, Any]] = {
    "playful": {"stability": 0.62, "similarity_boost": 0.85, "style": 0.10, "use_speaker_boost": True},
    "warm": {"stability": 0.68, "similarity_boost": 0.85, "style": 0.06, "use_speaker_boost": True},
    "flirty": {"stability": 0.64, "similarity_boost": 0.85, "style": 0.08, "use_speaker_boost": True},
    "confident": {"stability": 0.66, "similarity_boost": 0.85, "style": 0.08, "use_speaker_boost": True},
    "battle": {"stability": 0.62, "similarity_boost": 0.85, "style": 0.12, "use_speaker_boost": True},
    "annoyed": {"stability": 0.66, "similarity_boost": 0.85, "style": 0.05, "use_speaker_boost": True},
}

_MODEL_FALLBACK_CHAIN = ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_flash_v2_5", "eleven_multilingual_v2")
_TAGS_UNSUPPORTED_MODELS = {"eleven_flash_v2_5", "eleven_multilingual_v2"}

_MULTI_MAP: list[tuple[str, str]] = [
    ("Yo'", "Йў"),
    ("YO'", "ЙЎ"),
    ("yo'", "йў"),
    ("O'", "Ў"),
    ("o'", "ў"),
    ("G'", "Ғ"),
    ("g'", "ғ"),
    ("Sh", "Ш"),
    ("SH", "Ш"),
    ("sh", "ш"),
    ("Ch", "Ч"),
    ("CH", "Ч"),
    ("ch", "ч"),
    ("Ya", "Я"),
    ("YA", "Я"),
    ("ya", "я"),
    ("Yo", "Ё"),
    ("YO", "Ё"),
    ("yo", "ё"),
    ("Yu", "Ю"),
    ("YU", "Ю"),
    ("yu", "ю"),
    ("Ye", "Е"),
    ("YE", "Е"),
    ("ye", "е"),
    ("Ts", "Ц"),
    ("TS", "Ц"),
    ("ts", "ц"),
]

_SINGLE_MAP: dict[str, str] = {
    "a": "а", "A": "А",
    "b": "б", "B": "Б",
    "d": "д", "D": "Д",
    "e": "е", "E": "Е",
    "f": "ф", "F": "Ф",
    "g": "г", "G": "Г",
    "h": "ҳ", "H": "Ҳ",
    "i": "и", "I": "И",
    "j": "ж", "J": "Ж",
    "k": "к", "K": "К",
    "l": "л", "L": "Л",
    "m": "м", "M": "М",
    "n": "н", "N": "Н",
    "o": "о", "O": "О",
    "p": "п", "P": "П",
    "q": "қ", "Q": "Қ",
    "r": "р", "R": "Р",
    "s": "с", "S": "С",
    "t": "т", "T": "Т",
    "u": "у", "U": "У",
    "v": "в", "V": "В",
    "x": "х", "X": "Х",
    "y": "й", "Y": "Й",
    "z": "з", "Z": "З",
}

GEMINI_VOICES: list[tuple[str, str]] = [
    ("Aoede", "Tiniq, xotirjam va tabiiy qiz ovozi"),
    ("Despina", "Mayin, iliq telefon ovozi"),
    ("Leda", "Samimiy va erka qiz"),
    ("Kore", "Iliq va ishonchli qiz"),
    ("Zephyr", "Yengil va sho'x qiz"),
]

KOTIB_VOICES: list[tuple[str, str]] = [
    ("Laylo", "Toshkentlik jonli qiz ovozi"),
    ("Dilnoza", "Mayin o'zbek qizi"),
    ("Malika", "Tiniq o'zbek qizi"),
    ("Madina", "Iliq o'zbek qizi"),
    ("Nilufar", "Quvnoq o'zbek qizi"),
]

MOOD_VOCAL_DIRECTIONS: dict[str, str] = {
    "playful": "Quick, cheeky, genuinely amused and teasing — audible real smile, brisk lively tempo on the opening question, then a playful drop at the end",
    "flirty": "Warm, close-mic affectionate softness — unhurried, tender, dropping lower and quieter on the final words",
    "warm": "Sincere, caring, relaxed and attentive — warm everyday empathy with natural pitch movement",
    "confident": "Crisp, upbeat, self-assured and energetic — lively pace, bright natural conviction",
    "battle": "Fast, fiery, bold and excited — sharp focus and high spontaneous energy",
    "annoyed": "Cool, dry, slightly unimpressed pout — ZERO smile, shorter pauses, crisp matter-of-fact tone",
}

MOOD_PROSODY_PROFILES: dict[str, str] = {
    "playful": "Speak at ~1.08x brisk natural pace with a light spontaneous smile and gentle rising pitch on teasing questions.",
    "warm": "Speak at ~0.93x calm unhurried pace in a soft chest register with warm empathy and gentle downward endings — ZERO announcer energy.",
    "flirty": "Speak at ~0.90x close-mic intimate softness with relaxed, slightly breathy low-volume sentence endings.",
    "confident": "Speak at ~1.04x crisp, grounded pace with bright natural conviction and clear articulation.",
    "battle": "Speak at ~1.10x energetic, focused pace with crisp spontaneous urgency.",
    "annoyed": "Speak at ~0.96x cool, dry pouting pace with ZERO smile, clipped ends, and brief crisp pauses.",
}

# Telephone-acoustics DSP chain: gentle smartphone mic warmth without metallic boost or over-compression
_MIC_FILTER_CHAIN = (
    "highpass=f=80,lowpass=f=8200,"
    "equalizer=f=210:width_type=o:width=1.2:g=1.0,"
    "acompressor=threshold=-16dB:ratio=1.35:attack=25:release=250:makeup=1.0dB,"
    "alimiter=limit=0.93"
)


def _resolve_ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


_FFMPEG_BIN: str | None = _resolve_ffmpeg_bin()
_FFMPEG_LOCK = threading.Lock()


def to_tashkent_spoken(text: str) -> str:
    """Convert formal/literary Uzbek forms to natural colloquial Tashkent spoken morphology."""
    out = _APOSTROPHE_RE.sub("'", text)
    for pattern, repl in _TASHKENT_WHOLE_SWAPS:
        out = pattern.sub(repl, out)
    for pattern, repl in _TASHKENT_SUFFIX_SWAPS:
        out = pattern.sub(repl, out)
    return out


def make_voice_cache_key(provider: str, voice: str, mood: str, text: str) -> str:
    """Build deterministic SHA-256 cache key for reusing Telegram voice file_ids."""
    norm = _SPACE_RE.sub(" ", text.strip().lower())
    raw = f"{provider}|{voice}|{mood}|{norm}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _apply_lore_phonetics(text: str) -> str:
    for pattern, repl in _LORE_PHONETICS:
        text = pattern.sub(repl, text)
    return text


def _latin_to_cyrillic_uz(text: str) -> str:
    """Convert Uzbek Latin text to Uzbek Cyrillic for unambiguous ElevenLabs TTS pronunciation."""
    text = _APOSTROPHE_RE.sub("'", text)
    text = re.sub(r"\bE", "Э", text)
    text = re.sub(r"\be", "э", text)

    for lat, cyr in _MULTI_MAP:
        text = text.replace(lat, cyr)

    out: list[str] = []
    n = len(text)
    for idx, ch in enumerate(text):
        if ch == "'":
            prev_is_alpha = idx > 0 and text[idx - 1].isalpha()
            next_is_alpha = idx + 1 < n and text[idx + 1].isalpha()
            if prev_is_alpha and next_is_alpha:
                out.append("ъ")
            continue
        out.append(_SINGLE_MAP.get(ch, ch))
    return "".join(out)


def _normalize_standard_uzbek_orthography(text: str) -> str:
    """Undo Gemini-only dotless-ı and man-ga/san-ga hyphens for Cyrillic & third-party TTS engines."""
    out = text.replace("ı", "i").replace("İ", "I")
    out = re.sub(r"\bman-ga\b", _case_repl("manga"), out, flags=re.IGNORECASE)
    out = re.sub(r"\bsan-ga\b", _case_repl("sanga"), out, flags=re.IGNORECASE)
    return out


_GEMINI_PHONETIC_FIXES: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(r"\bmanga\b", re.IGNORECASE), _case_repl("man-ga")),
    (re.compile(r"\bsanga\b", re.IGNORECASE), _case_repl("san-ga")),
]


def _apply_gemini_uzbek_phonetics(text: str) -> str:
    """Apply safe hyphenation for man-ga/san-ga in Gemini TTS without Turkish ı mutations."""
    out = text
    for pat, repl in _GEMINI_PHONETIC_FIXES:
        out = pat.sub(repl, out)
    return out


def _clean_text_segment(segment: str) -> str:
    cleaned = _URL_RE.sub("", segment)
    cleaned = cleaned.replace("~", "...")
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_RE.sub("'", cleaned)
    cleaned = _ELONGATED_RE.sub(r"\1\1", cleaned)
    cleaned = _normalize_standard_uzbek_orthography(cleaned)
    cleaned = to_tashkent_spoken(cleaned)
    cleaned = _apply_lore_phonetics(cleaned)

    words: list[str] = []
    for token in cleaned.split():
        prefix = ""
        suffix = ""
        core = token
        while core and not core[0].isalnum() and core[0] != "'":
            prefix += core[0]
            core = core[1:]
        while core and not core[-1].isalnum() and core[-1] != "'":
            suffix = core[-1] + suffix
            core = core[:-1]
        replacement = _UZ_ABBREVIATIONS.get(core.lower())
        if replacement:
            words.append(f"{prefix}{replacement}{suffix}")
        else:
            words.append(token)

    normalized = " ".join(words)
    return _latin_to_cyrillic_uz(normalized)


def _clean_uzbek_latin_for_speech(text: str) -> str:
    """Clean text and apply colloquial Tashkent spoken Uzbek forms while keeping Latin script."""
    seg = _AUDIO_TAG_TOKEN_RE.sub(" ", text)
    seg = _URL_RE.sub("", seg)
    seg = seg.replace("~", "...")
    seg = _MARKDOWN_RE.sub("", seg)
    seg = _EMOJI_RE.sub(" ", seg)
    seg = _APOSTROPHE_RE.sub("'", seg)
    seg = _ELONGATED_RE.sub(r"\1\1", seg)
    seg = _normalize_standard_uzbek_orthography(seg)
    seg = to_tashkent_spoken(seg)
    seg = _apply_lore_phonetics(seg)
    words: list[str] = []
    for token in seg.split():
        prefix = ""
        suffix = ""
        core = token
        while core and not core[0].isalnum() and core[0] != "'":
            prefix += core[0]
            core = core[1:]
        while core and not core[-1].isalnum() and core[-1] != "'":
            suffix = core[-1] + suffix
            core = core[:-1]
        replacement = _UZ_ABBREVIATIONS.get(core.lower())
        words.append(f"{prefix}{replacement}{suffix}" if replacement else token)
    return _SPACE_RE.sub(" ", " ".join(words)).strip()


def _prepare_uzbek_for_tts(text: str, strip_tags: bool = True) -> str:
    """Prepare Uzbek text for ElevenLabs: strip robotic audio tags by default and convert to Uzbek Cyrillic."""
    parts = _AUDIO_TAG_TOKEN_RE.split(text)
    processed: list[str] = []
    for part in parts:
        if not part:
            continue
        if _AUDIO_TAG_TOKEN_RE.fullmatch(part):
            if not strip_tags:
                processed.append(part.lower())
        else:
            cleaned = _clean_text_segment(part)
            if cleaned:
                processed.append(cleaned)
    return _SPACE_RE.sub(" ", " ".join(processed)).strip()


def _pcm_to_ogg_opus(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes | None:
    """Encode 16-bit mono PCM bytes to Telegram OGG Opus with fast telephone-acoustics DSP."""
    ffmpeg_bin = _FFMPEG_BIN or _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        logger.warning("ffmpeg binary not found; cannot encode OGG Opus")
        return None

    try:
        with _FFMPEG_LOCK:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-af",
                    _MIC_FILTER_CHAIN,
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "28k",
                    "-vbr",
                    "on",
                    "-compression_level",
                    "3",
                    "-application",
                    "voip",
                    "-threads",
                    "1",
                    "-f",
                    "ogg",
                    "pipe:1",
                ],
                input=pcm_bytes,
                capture_output=True,
                timeout=15,
            )
        if proc.returncode == 0 and proc.stdout.startswith(b"OggS"):
            return proc.stdout
        logger.warning(
            "ffmpeg OGG Opus encoding failed (rc=%s): %s",
            proc.returncode,
            proc.stderr.decode("utf-8", errors="ignore")[:250],
        )
    except Exception as err:
        logger.warning("ffmpeg invocation failed (%s)", err)
    return None


def _audio_bytes_to_ogg_opus(audio_bytes: bytes) -> bytes | None:
    """Pass through OGG Opus bytes or transcode WAV/MP3/AAC bytes via ffmpeg telephone DSP chain."""
    if not audio_bytes:
        return None
    if audio_bytes.startswith(b"OggS"):
        return audio_bytes

    ffmpeg_bin = _FFMPEG_BIN or _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        logger.warning("ffmpeg binary not found; cannot transcode audio to OGG Opus")
        return None

    try:
        with _FFMPEG_LOCK:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    "pipe:0",
                    "-ac",
                    "1",
                    "-af",
                    _MIC_FILTER_CHAIN,
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "28k",
                    "-vbr",
                    "on",
                    "-compression_level",
                    "3",
                    "-application",
                    "voip",
                    "-threads",
                    "1",
                    "-f",
                    "ogg",
                    "pipe:1",
                ],
                input=audio_bytes,
                capture_output=True,
                timeout=15,
            )
        if proc.returncode == 0 and proc.stdout.startswith(b"OggS"):
            return proc.stdout
        logger.warning(
            "ffmpeg audio transcode failed (rc=%s): %s",
            proc.returncode,
            proc.stderr.decode("utf-8", errors="ignore")[:250],
        )
    except Exception as err:
        logger.warning("ffmpeg audio transcode exception (%s)", err)
    return None


class ElevenLabsTTS:
    """Persistent HTTP/2 ElevenLabs REST API client outputting Telegram OGG Opus audio."""

    def __init__(
        self,
        api_key: str,
        default_voice_id: str = "EXAVITQu4vr4xnSDxMaL",
        model_id: str = "eleven_v4",
    ) -> None:
        self.api_key = api_key.strip()
        self.default_voice_id = default_voice_id.strip() or "EXAVITQu4vr4xnSDxMaL"
        self.model_id = model_id.strip() or "eleven_v4"
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=12.0, write=5.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _call_tts(
        self,
        text: str,
        voice_id: str,
        model_id: str,
        voice_settings: dict[str, Any],
    ) -> tuple[bytes | None, int | None]:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=opus_48000_64"
        payload: dict[str, Any] = {
            "text": text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }
        if model_id != "eleven_multilingual_v2":
            payload["language_code"] = "uz"

        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/ogg",
        }
        for attempt in range(2):
            try:
                resp = self._client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    return resp.content, 200
                logger.warning("ElevenLabs HTTP %s (%s): %s", resp.status_code, model_id, resp.text[:200])
                if resp.status_code in (500, 502, 503, 504) and attempt == 0:
                    time.sleep(0.4)
                    continue
                return None, resp.status_code
            except httpx.HTTPError as err:
                logger.warning("ElevenLabs TTS failed (%s): %s", model_id, err)
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                return None, None
        return None, None

    def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        mood: str = "playful",
    ) -> bytes | None:
        """Convert reply text to Telegram OGG Opus bytes tuned to Jishuka's current mood."""
        if not self.api_key:
            return None

        vid = (voice_id or self.default_voice_id).strip() or self.default_voice_id
        voice_settings = MOOD_VOICE_SETTINGS.get(mood, MOOD_VOICE_SETTINGS["playful"])

        models_to_try = [self.model_id] + [m for m in _MODEL_FALLBACK_CHAIN if m != self.model_id]
        for model in models_to_try:
            speech_text = _prepare_uzbek_for_tts(text, strip_tags=True)
            if not speech_text:
                return None
            audio, status = self._call_tts(speech_text, vid, model, voice_settings)
            if audio:
                return audio
            if status is None or not (400 <= status < 500) or status in (401, 403, 429):
                break
        return None

    def list_voices(self, limit: int = 15) -> list[dict[str, str]]:
        """Fetch available voices from the user's ElevenLabs account."""
        if not self.api_key:
            return []
        try:
            resp = self._client.get(
                "https://api.elevenlabs.io/v1/voices",
                headers={"xi-api-key": self.api_key},
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as err:
            logger.warning("ElevenLabs list_voices failed: %s", err)
            return []

        result: list[dict[str, str]] = []
        for v in data.get("voices", [])[:limit]:
            labels: dict[str, Any] = v.get("labels") or {}
            result.append(
                {
                    "voice_id": str(v.get("voice_id", "")),
                    "name": str(v.get("name", "Unknown")),
                    "gender": str(labels.get("gender", "")),
                }
            )
        return result


class KotibTTS:
    """Kotib AI native Uzbek TTS REST client (e.g. Laylo, Dilnoza, Malika)."""

    def __init__(self, api_key: str, default_voice: str = "Laylo") -> None:
        self.api_key = api_key.strip()
        self.default_voice = default_voice.strip() or "Laylo"
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=12.0, write=5.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        mood: str = "playful",
    ) -> bytes | None:
        """Synthesize colloquial Uzbek speech via Kotib AI and convert to OGG Opus."""
        if not self.api_key:
            return None
        speech_text = _clean_uzbek_latin_for_speech(text)
        if not speech_text:
            return None

        voice_name = (voice or self.default_voice).strip() or self.default_voice
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "text": speech_text,
            "voice": voice_name,
            "language": "uz",
        }
        try:
            resp = self._client.post("https://developer.kotib.ai/api/v1/tts", json=payload, headers=headers)
            if resp.status_code != 200:
                logger.warning("KotibTTS HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            ctype = resp.headers.get("content-type", "").lower()
            raw_audio: bytes | None = None
            if "application/json" in ctype:
                data = resp.json()
                audio_url = str(data.get("audio_url") or data.get("url") or "").strip()
                if audio_url:
                    dl = self._client.get(audio_url)
                    if dl.status_code == 200:
                        raw_audio = dl.content
            else:
                raw_audio = resp.content
            return _audio_bytes_to_ogg_opus(raw_audio) if raw_audio else None
        except Exception as err:
            logger.warning("KotibTTS failed: %s", err)
            return None

    def list_voices(self) -> list[dict[str, str]]:
        """Return curated Kotib AI female Uzbek voices."""
        return [
            {"voice_id": name, "name": f"{name} — {desc}", "gender": "female"}
            for name, desc in KOTIB_VOICES
        ]


class FishAudioTTS:
    """Fish Audio (OpenAudio S1) REST client supporting zero-shot Uzbek voice clones."""

    def __init__(self, api_key: str, default_voice_id: str = "") -> None:
        self.api_key = api_key.strip()
        self.default_voice_id = default_voice_id.strip()
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=12.0, write=5.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def synthesize(
        self,
        text: str,
        voice_id: str | None = None,
        mood: str = "playful",
    ) -> bytes | None:
        """Synthesize natural Uzbek speech via Fish Audio S1 and return OGG Opus bytes."""
        if not self.api_key:
            return None
        speech_text = _clean_uzbek_latin_for_speech(text)
        if not speech_text:
            return None

        vid = (voice_id or self.default_voice_id).strip()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "model": "s1",
        }
        payload: dict[str, Any] = {
            "text": speech_text,
            "format": "opus",
        }
        if vid:
            payload["reference_id"] = vid
        try:
            resp = self._client.post("https://api.fish.audio/v1/tts", json=payload, headers=headers)
            if resp.status_code != 200:
                logger.warning("FishAudioTTS HTTP %s: %s", resp.status_code, resp.text[:200])
                return None
            return _audio_bytes_to_ogg_opus(resp.content)
        except Exception as err:
            logger.warning("FishAudioTTS failed: %s", err)
            return None


def _normalize_tts_keys(api_key: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(api_key, (list, tuple)):
        raw = [str(k).strip() for k in api_key]
    else:
        raw = [part.strip() for part in str(api_key).split(",")]
    out: list[str] = []
    for k in raw:
        if k and k not in out:
            out.append(k)
    return out


class GeminiTTS:
    """Persistent HTTP/2 Google Gemini 2.5 Flash TTS with Multi-Key Pool, Per-Key Cooldown & Mood Prosody."""

    def __init__(
        self,
        api_key: str | list[str] | tuple[str, ...],
        default_voice: str = "Aoede",
    ) -> None:
        self.api_keys: list[str] = _normalize_tts_keys(api_key)
        self.api_key: str = self.api_keys[0] if self.api_keys else ""
        self.default_voice = default_voice.strip() or "Aoede"
        self._key_cooldown_until: dict[int, float] = {}
        self._key_cursor: int = 0
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=10.0, write=5.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def _ordered_healthy_key_indices(self) -> list[int]:
        if not self.api_keys:
            return []
        n = len(self.api_keys)
        now = time.monotonic()
        start = self._key_cursor % n
        rotated = [(start + offset) % n for offset in range(n)]
        self._key_cursor = (start + 1) % n
        return [idx for idx in rotated if self._key_cooldown_until.get(idx, 0.0) <= now]

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _prepare_prompt(
        self,
        text: str,
        mood: str,
        is_owner: bool,
        target_name: str = "friend",
        energy_note: str = "",
        tension: float = 0.0,
    ) -> str:
        """Build dynamic Real-Human Director's Notes with Mood-Specific Prosody & Uzbek phonetics."""
        transcript = _clean_uzbek_latin_for_speech(text)
        transcript = _apply_gemini_uzbek_phonetics(transcript)
        transcript = (
            transcript.replace("o'", "oʻ")
            .replace("O'", "Oʻ")
            .replace("g'", "gʻ")
            .replace("G'", "Gʻ")
        )
        if len(transcript) > 240:
            transcript = transcript[:240].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

        mood_dir = MOOD_PROSODY_PROFILES.get(mood, MOOD_PROSODY_PROFILES["playful"])
        extra_dyn = []
        if tension >= 0.35:
            extra_dyn.append("subtle hurt or pouting edge")
        if energy_note:
            extra_dyn.append(energy_note)
        dyn_suffix = f" ({'; '.join(extra_dyn)})" if extra_dyn else ""

        return (
            "Read ONLY the Uzbek lines under #### TRANSCRIPT. Never read headers or directions aloud.\n\n"
            "# AUDIO PROFILE\n"
            "21-year-old native Tashkent Uzbek girl recording a spontaneous Telegram voice note. Expressive, genuinely alive human voice — never an announcer, never a robot, never monotonous.\n\n"
            "## THE SCENE\n"
            f"Real-life spontaneous voice message on a smartphone for {target_name}. Natural human energy that reacts to the actual meaning of each sentence.\n\n"
            "### DIRECTOR'S NOTES\n"
            f"- Real Human Dynamics & Prosody: {mood_dir}{dyn_suffix} Let energy shift naturally BETWEEN phrases (brief breath at '—' or '...', never stiff announcer stops).\n"
            "- Authentic Uzbek Phonetics: Syllable-timed Tashkent Uzbek rhythm. Keep short crisp Uzbek 'i' vowels (never stretch 'asalim' into 'asaliym'). Pronounce hyphenated 'man-ga' and 'san-ga' smoothly as single Uzbek words /mɑnɡɑ/ and /sɑnɡɑ/ with a soft voiced 'g'. Use unaspirated 't', 'p', 'k' and deep uvular 'q' and 'gʻ'.\n\n"
            "#### TRANSCRIPT\n"
            f"{transcript}"
        )

    def synthesize(
        self,
        text: str,
        voice_name: str | None = None,
        mood: str = "playful",
        is_owner: bool = False,
        target_name: str = "friend",
        energy_note: str = "",
        tension: float = 0.0,
    ) -> bytes | None:
        """Synthesize colloquial Uzbek speech via Gemini 2.5 Flash TTS as OGG Opus bytes."""
        if not self.api_keys:
            return None
        healthy_indices = self._ordered_healthy_key_indices()
        if not healthy_indices:
            logger.info("GeminiTTS all keys in cooldown; skipping directly to fallback")
            return None

        stripped = _clean_uzbek_latin_for_speech(text)
        if not stripped:
            return None

        vname = (voice_name or self.default_voice).strip() or self.default_voice
        prompt = self._prepare_prompt(
            text, mood, is_owner, target_name=target_name, energy_note=energy_note, tension=tension
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": vname},
                    }
                },
            },
        }

        data: dict[str, Any] | None = None
        for key_idx in healthy_indices:
            key_val = self.api_keys[key_idx]
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash-preview-tts:generateContent?key={key_val}"
            )
            try:
                resp = self._client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    break
                logger.warning("GeminiTTS HTTP %s (key#%d): %s", resp.status_code, key_idx, resp.text[:200])
                if resp.status_code in (429, 403):
                    self._key_cooldown_until[key_idx] = time.monotonic() + 45.0
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(0.25)
                    continue
                return None
            except httpx.TimeoutException as err:
                logger.warning("GeminiTTS timed out (key#%d, %s); cooling key 45s", key_idx, err)
                self._key_cooldown_until[key_idx] = time.monotonic() + 45.0
                continue
            except (httpx.HTTPError, ValueError) as err:
                logger.warning("GeminiTTS failed (key#%d): %s", key_idx, err)
                continue

        if data is None:
            return None

        try:
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    pcm = base64.b64decode(inline["data"])
                    if pcm:
                        return _pcm_to_ogg_opus(pcm, sample_rate=24000)
            logger.warning("GeminiTTS returned no audio part (finishReason=%s)", candidates[0].get("finishReason"))
            return None
        except (KeyError, IndexError, TypeError, ValueError) as err:
            logger.warning("Unexpected GeminiTTS payload: %s", err)
            return None

    def list_voices(self) -> list[dict[str, str]]:
        """Return curated Gemini female voices."""
        return [
            {"voice_id": name, "name": f"{name} — {desc}", "gender": "female"}
            for name, desc in GEMINI_VOICES
        ]
