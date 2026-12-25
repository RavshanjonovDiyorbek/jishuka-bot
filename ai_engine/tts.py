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
_APOSTROPHE_RE = re.compile(r"[’‘`ʻʹʼ´′ˈ]")
_ELONGATED_RE = re.compile(r"([a-zA-Zа-яА-ЯўқғҳЎҚҒҲ])\1{2,}", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_UZ_CYR_CHARS_RE = re.compile(r"[ўқғҳЎҚҒҲ]")
_LATIN_VOWELS = set("aeiouAEIOU")
_ALL_VOWELS = set("aeiouAEIOUаэиоуўяёюеАЭИОУЎЯЁЮЕ")

_UZ_ABBREVIATIONS: dict[str, str] = {
    "slm": "salom",
    "nma": "nima",
    "xop": "xo'p",
    "kn": "keyin",
}

_UZ_ONES = [
    "",
    "bir",
    "ikki",
    "uch",
    "to'rt",
    "besh",
    "olti",
    "yetti",
    "sakkiz",
    "to'qqiz",
]
_UZ_TENS = [
    "",
    "o'n",
    "yigirma",
    "o'ttiz",
    "qirq",
    "ellik",
    "oltmish",
    "yetmish",
    "sakson",
    "to'qson",
]
_UZ_SCALES = [
    (1_000_000_000, "milliard"),
    (1_000_000, "million"),
    (1_000, "ming"),
]

_UZ_MONTHS_RE = (
    r"yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|"
    r"sentabr|sentyabr|oktabr|oktyabr|noyabr|dekabr"
)

_UNIT_WORDS_CS: dict[str, str] = {
    "GB": "gigabayt",
    "MB": "megabayt",
    "TB": "terabayt",
    "KB": "kilobayt",
    "GHz": "gigagers",
    "MHz": "megagers",
    "Hz": "gers",
    "mAh": "milliamper-soat",
    "W": "vatt",
    "kg": "kilogramm",
    "km": "kilometr",
    "cm": "santimetr",
    "mm": "millimetr",
    "%": "foiz",
}

_UNIT_ATTACHED_RE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(GHz|MHz|Hz|GB|MB|TB|KB|mAh|fps|FPS|Mbps|kg|km|cm|mm|W|%)(?!\w)"
)

_ABBR_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)va\s+h\.\s*k\.(?=\s|$)", re.IGNORECASE), "va hokazo"),
    (re.compile(r"(?<!\w)v\.\s*b\.(?=\s|$)", re.IGNORECASE), "va boshqalar"),
    (re.compile(r"(?<!\w)v\.\s*h\.(?=\s|$)", re.IGNORECASE), "va hokazo"),
    (re.compile(r"(?<!\w)sh\.\s*k\.(?=\s|$)", re.IGNORECASE), "shu kabilar"),
    (re.compile(r"(?<!\w)h\.\s*k\.(?=\s|$)", re.IGNORECASE), "hokazo"),
    (re.compile(r"(?<!\w)prof\.(?=\s|$)", re.IGNORECASE), "professor"),
    (re.compile(r"(?<!\w)akad\.(?=\s|$)", re.IGNORECASE), "akademik"),
    (re.compile(r"(?<!\w)mln\.(?=\s|$)", re.IGNORECASE), "million"),
    (re.compile(r"(?<!\w)mlrd\.(?=\s|$)", re.IGNORECASE), "milliard"),
    (re.compile(r"(?<!\w)tel\.(?=\s|$)", re.IGNORECASE), "telefon"),
]

_PROTECT_TOKEN_RE = re.compile(
    r"https?://\S+|"
    r"www\.\S+|"
    r"\bt\.me/\S+|"
    r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b|"
    r"\bv\d+(?:\.\d+)+\b|"
    r"\b\d+(?:\.\d+){2,}\b|"
    r"\b(?:[A-Za-z0-9-]+\.)+(?:uz|com|org|net|me|io|ai|ru|vrm|vrma|py|js|ts|json|md|txt|pdf|mp3|mp4)\b",
    re.IGNORECASE,
)

_EN_STOPWORDS = {
    "the", "and", "you", "your", "is", "are", "was", "were", "have", "has",
    "this", "that", "with", "for", "from", "what", "how", "hello", "please",
    "thank", "thanks", "sure", "here", "can", "will", "would", "could",
    "today", "help", "good", "great", "sorry", "doing", "about", "just",
}

_UZ_COMMON_WORDS = {
    "salom", "assalomu", "alaykum", "yaxshi", "yaxshimisan", "jonim", "nima",
    "qanday", "qayerda", "bilan", "uchun", "kerak", "bo'ldi", "bo'ladi", "bor",
    "yo'q", "hozir", "men", "sen", "senga", "menga", "biz", "siz", "ham",
    "lekin", "ammo", "chunki", "bugun", "ertaga", "kecha", "qalesan", "rahmat",
    "mayli", "xo'p", "albatta", "ha", "qilyapsan", "ayt", "qil", "ber",
}

# Uzbek case/possessive/plural suffixes where an apostrophe before them is a separator, NOT glottal ъ
_UZ_SUFFIX_AFTER_APOS_RE = re.compile(
    r"([A-Za-zА-Яа-яЎҚҒҲўқғҳ]{3,})'(ning|ni|ga|ka|qa|da|dan|ta|tan|dagi|lar|larni|larga|larda|lardan|cha|lik|siz|mi)\b",
    re.IGNORECASE,
)

# Only convert 'ts' -> 'ц' in genuine loanword patterns, NEVER in Uzbek verbs like ketsa, aytsa, o'tsa, ketsin
_TS_LOANWORD_RE = re.compile(
    r"ts(?=iya|ion|irk|ement|ikl|ex|ent|ess|in[ae]\b|ey\b)|(?<=abza)ts\b|(?<=shpri)ts\b|(?<=kvar)ts\b",
    re.IGNORECASE,
)

# Multi-word & single-word English/tech/app/unit terms adapted to natural Uzbek Cyrillic phonetics
_TECH_MULTI_PHONETIC: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bVS\s+Code\b", re.IGNORECASE), "Ви-Эс Код"),
    (re.compile(r"\bVisual\s+Studio\b", re.IGNORECASE), "Вижуал Студио"),
    (re.compile(r"\bGoogle\s+Search\b", re.IGNORECASE), "Гугл қидирув"),
    (re.compile(r"\bEdge[\s-]TTS\b", re.IGNORECASE), "Эдж-Ти-Ти-Эс"),
    (re.compile(r"\bFish\s+Audio\b", re.IGNORECASE), "Фиш Аудио"),
    (re.compile(r"\bGemini\s+Live\b", re.IGNORECASE), "Жемини Лайв"),
    (re.compile(r"\bWi[\s-]?Fi\b", re.IGNORECASE), "Вай-Фай"),
    (re.compile(r"\bNode\.js\b", re.IGNORECASE), "Ноуд-Жей-Эс"),
    (re.compile(r"\bC\+\+", re.IGNORECASE), "Си плюс-плюс"),
    (re.compile(r"\bC#", re.IGNORECASE), "Си шарп"),
]

_TECH_WORD_PHONETIC_CI: dict[str, str] = {
    "youtube": "Ютуб",
    "chrome": "Хром",
    "spotify": "Спотифай",
    "google": "Гугл",
    "windows": "Виндовс",
    "telegram": "Телеграм",
    "whatsapp": "Ватсап",
    "instagram": "Инстаграм",
    "tiktok": "ТикТок",
    "discord": "Дискорд",
    "facebook": "Фейсбук",
    "netflix": "Нетфликс",
    "chatgpt": "Чат-Жи-Пи-Ти",
    "openai": "Опен-Эй-Ай",
    "gemini": "Жемини",
    "claude": "Клод",
    "github": "Гитҳаб",
    "excel": "Эксель",
    "powerpoint": "Пауэрпоинт",
    "photoshop": "Фотошоп",
    "notion": "Ноушн",
    "figma": "Фигма",
    "steam": "Стим",
    "minecraft": "Майнкрафт",
    "android": "Андроид",
    "iphone": "Айфон",
    "ios": "Ай-О-Эс",
    "macos": "Мак-О-Эс",
    "linux": "Линукс",
    "apple": "Эппл",
    "microsoft": "Майкрософт",
    "bluetooth": "Блутуз",
    "python": "Пайтон",
    "javascript": "Жаваскрипт",
    "typescript": "Тайпскрипт",
    "react": "Реакт",
    "docker": "Докер",
    "elevenlabs": "ИлевенЛабс",
    "cpu": "процессор",
    "gpu": "видеокарта",
    "ssd": "Эс-Эс-Ди",
    "hdd": "Эйч-Ди-Ди",
    "fps": "Эф-Пи-Эс",
    "usb": "Ю-Эс-Би",
    "hdmi": "Эйч-Ди-Эм-Ай",
    "vpn": "Ви-Пи-Эн",
    "pdf": "Пи-Ди-Эф",
    "api": "Эй-Пи-Ай",
    "url": "Ю-Ар-Эл",
    "html": "Эйч-Ти-Эм-Эл",
    "css": "Си-Эс-Эс",
    "json": "Жейсон",
    "sql": "Эс-Кю-Эл",
    "tts": "Ти-Ти-Эс",
    "mp3": "Эм-Пи-уч",
    "mp4": "Эм-Пи-тўрт",
    "jpeg": "Жейпег",
    "jpg": "Жейпег",
    "png": "Пи-Эн-Жи",
    "zip": "Зип",
}

_TECH_WORD_PHONETIC_CS: dict[str, str] = {
    "AI": "Эй-Ай",
    "RAM": "оператив хотира",
    "GB": "гигабайт",
    "MB": "мегабайт",
    "KB": "килобайт",
    "TB": "терабайт",
    "GHz": "гигагерц",
    "MHz": "мегагерц",
    "Word": "Ворд",
    "Git": "Гит",
}

_TECH_CI_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_TECH_WORD_PHONETIC_CI, key=len, reverse=True)) + r")(?:'(?=[A-Za-z]))?(?=\b|[a-z]{2,})",
    re.IGNORECASE,
)
_TECH_CS_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_TECH_WORD_PHONETIC_CS, key=len, reverse=True)) + r")(?:'(?=[A-Za-z]))?(?=\b|[a-z]{2,})"
)

_TRIPLE_CYR_MAP: dict[str, str] = {
    "Yo'": "Йў",
    "YO'": "ЙЎ",
    "yo'": "йў",
    "yO'": "йЎ",
    "S'h": "Сҳ",
    "S'H": "СҲ",
    "s'h": "сҳ",
    "s'H": "сҲ",
}

_DIGRAPH_CYR_MAP: dict[str, str] = {
    "O'": "Ў", "o'": "ў",
    "G'": "Ғ", "g'": "ғ",
    "Sh": "Ш", "SH": "Ш", "sh": "ш", "sH": "ш",
    "Ch": "Ч", "CH": "Ч", "ch": "ч", "cH": "ч",
    "Ph": "Ф", "PH": "Ф", "ph": "ф",
    "Ck": "К", "CK": "К", "ck": "к",
    "Ya": "Я", "YA": "Я", "ya": "я",
    "Yo": "Ё", "YO": "Ё", "yo": "ё",
    "Yu": "Ю", "YU": "Ю", "yu": "ю",
    "Ye": "Е", "YE": "Е", "ye": "е",
}

_SINGLE_CYR_MAP: dict[str, str] = {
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
    "w": "в", "W": "В",
    "x": "х", "X": "Х",
    "y": "й", "Y": "Й",
    "z": "з", "Z": "З",
}

# Cache (working_model_id, supports_language_code) keyed by API key prefix
_ELEVENLABS_MODEL_CACHE: dict[str, tuple[str, bool]] = {}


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
    (re.compile(r"\bJishuka\b", re.IGNORECASE), "Jishuka"),
]

MOOD_VOICE_SETTINGS: dict[str, dict[str, Any]] = {
    "playful": {"stability": 0.68, "similarity_boost": 0.86, "style": 0.06, "use_speaker_boost": True},
    "warm": {"stability": 0.72, "similarity_boost": 0.86, "style": 0.05, "use_speaker_boost": True},
    "flirty": {"stability": 0.70, "similarity_boost": 0.86, "style": 0.06, "use_speaker_boost": True},
    "confident": {"stability": 0.72, "similarity_boost": 0.86, "style": 0.05, "use_speaker_boost": True},
    "battle": {"stability": 0.68, "similarity_boost": 0.86, "style": 0.08, "use_speaker_boost": True},
    "annoyed": {"stability": 0.74, "similarity_boost": 0.86, "style": 0.04, "use_speaker_boost": True},
}

_MODEL_FALLBACK_CHAIN = ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_flash_v2_5", "eleven_multilingual_v2")
_TAGS_UNSUPPORTED_MODELS = {"eleven_flash_v2_5", "eleven_multilingual_v2"}

_CYR_LOANWORD_FIXES: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(r"\bkompyuter", re.IGNORECASE), _case_repl("компьютер")),
    (re.compile(r"\bobyekt", re.IGNORECASE), _case_repl("объект")),
    (re.compile(r"\bsubyekt", re.IGNORECASE), _case_repl("субъект")),
    (re.compile(r"\bsentabr\b", re.IGNORECASE), _case_repl("сентябрь")),
    (re.compile(r"\boktabr\b", re.IGNORECASE), _case_repl("октябрь")),
    (re.compile(r"\bnoyabr\b", re.IGNORECASE), _case_repl("ноябрь")),
    (re.compile(r"\bdekabr\b", re.IGNORECASE), _case_repl("декабрь")),
    (re.compile(r"\bfevral\b", re.IGNORECASE), _case_repl("февраль")),
    (re.compile(r"\baprel\b", re.IGNORECASE), _case_repl("апрель")),
]

GEMINI_VOICES: list[tuple[str, str]] = [
    ("Aoede", "Vazmin, tiniq va sirli ovoz"),
    ("Despina", "Mayin, past ohangli telefon ovozi"),
    ("Leda", "Sokin va nazokatli ovoz"),
    ("Kore", "Sovuqqon va ishonchli ovoz"),
    ("Zephyr", "Yengil, ammo bosiq ovoz"),
]

KOTIB_VOICES: list[tuple[str, str]] = [
    ("Laylo", "Toshkentlik vazmin qiz ovozi"),
    ("Dilnoza", "Mayin o'zbek qizi"),
    ("Malika", "Tiniq o'zbek qizi"),
    ("Madina", "Iliq o'zbek qizi"),
    ("Nilufar", "Quvnoq o'zbek qizi"),
]

MOOD_VOCAL_DIRECTIONS: dict[str, str] = {
    "playful": "Cool, velvety, subtly amused half-smile — unhurried, poised, sly teasing undertone without giggling, calm downward finish",
    "flirty": "Low, composed, close-mic enigmatic warmth — unhurried, silky, restrained intimacy with quiet confident phrasing",
    "warm": "Rare, understated, genuinely caring calmness — soft low register, steady tempo, zero saccharine or announcer energy",
    "confident": "Poised, sharp, self-possessed and cool — crisp deliberate articulation, unbothered calm conviction",
    "battle": "Focused, razor-sharp, ice-cool urgency — tight controlled pacing, calm commanding authority",
    "annoyed": "Icy, dry, utterly unbothered sarcasm — ZERO smile, clipped cool pauses, measured sharp finality",
}

MOOD_PROSODY_PROFILES: dict[str, str] = {
    "playful": "Speak at ~0.95x composed, velvety pace with a faint sly half-smile — NEVER giggly or hyper; let teasing lines settle softly downward.",
    "warm": "Speak at ~0.90x calm, unhurried low chest register with rare, restrained sincerity and gentle quiet endings — ZERO announcer energy.",
    "flirty": "Speak at ~0.88x close-mic silky, mysterious softness with deliberate breaths and low, assured sentence endings.",
    "confident": "Speak at ~0.96x poised, crisp, unbothered pace with cool authority and effortless clarity.",
    "battle": "Speak at ~1.02x sharp, ice-cool focused pace — controlled, decisive, never frantic or loud.",
    "annoyed": "Speak at ~0.93x dry, icy, matter-of-fact pace with ZERO smile, subtle clipped phrasing, and cool deliberate pauses.",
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


def detect_speech_language(text: str) -> str:
    """Detect primary language of text: 'ja', 'ru', 'uz_cyr', 'en', or 'uz'."""
    if not text:
        return "uz"
    kana_count = len(_KANA_RE.findall(text))
    if kana_count >= 3:
        return "ja"

    lat_count = len(_LATIN_RE.findall(text))
    cyr_count = len(_CYRILLIC_RE.findall(text))
    if cyr_count > lat_count and cyr_count >= 3:
        if _UZ_CYR_CHARS_RE.search(text):
            return "uz_cyr"
        return "ru"

    if lat_count >= 3:
        norm = _APOSTROPHE_RE.sub("'", text.lower())
        tokens = re.findall(r"[a-z']+", norm)
        uz_markers = 0
        en_hits = 0
        if "o'" in norm or "g'" in norm or "q" in norm:
            uz_markers += 1
        for tok in tokens:
            if tok in _UZ_COMMON_WORDS:
                uz_markers += 1
            elif tok.endswith(("man", "san", "miz", "siz", "lar", "ning", "dan", "dagi", "yapman", "yapsan")):
                if len(tok) >= 5:
                    uz_markers += 1
            if tok in _EN_STOPWORDS:
                en_hits += 1
        if en_hits >= 2 and uz_markers == 0:
            return "en"

    return "uz"


def uzbek_int_to_words(n: int) -> str:
    """Convert a non-negative integer to natural Uzbek Latin words."""
    if n < 0:
        return f"minus {uzbek_int_to_words(-n)}"
    if n == 0:
        return "nol"

    def _under_1000(num: int) -> str:
        parts: list[str] = []
        hundreds, rem = divmod(num, 100)
        if hundreds:
            if hundreds == 1 and n == 100:
                parts.append("yuz")
            elif hundreds == 1:
                parts.append("bir yuz")
            else:
                parts.append(f"{_UZ_ONES[hundreds]} yuz")
        tens, ones = divmod(rem, 10)
        if tens:
            parts.append(_UZ_TENS[tens])
        if ones:
            parts.append(_UZ_ONES[ones])
        return " ".join(parts)

    parts: list[str] = []
    rem = n
    for scale_val, scale_name in _UZ_SCALES:
        chunk, rem = divmod(rem, scale_val)
        if chunk:
            if scale_val == 1_000 and chunk == 1 and n == 1_000:
                parts.append(scale_name)
            else:
                parts.append(f"{_under_1000(chunk)} {scale_name}")
    if rem:
        parts.append(_under_1000(rem))
    return " ".join(parts)


def uzbek_ordinal_to_words(n: int) -> str:
    """Convert an integer to Uzbek ordinal words (e.g. 1 -> birinchi, 2 -> ikkinchi)."""
    base = uzbek_int_to_words(n)
    parts = base.split()
    if not parts:
        return base
    last = parts[-1]
    if last.endswith(("a", "i", "o", "u", "e", "o'")):
        parts[-1] = f"{last}nchi"
    else:
        parts[-1] = f"{last}inchi"
    return " ".join(parts)


def uzbek_count_to_words(n: int) -> str:
    """Convert an integer with Uzbek counting suffix (1 -> bitta, 21 -> yigirma bitta, 5 -> beshta)."""
    parts = uzbek_int_to_words(n).split()
    if not parts:
        return ""
    if parts[-1] == "bir":
        parts[-1] = "bitta"
    else:
        parts[-1] = f"{parts[-1]}ta"
    return " ".join(parts)


def expand_uzbek_abbreviations(text: str) -> str:
    """Expand common Uzbek abbreviations while preserving sentence-ending periods."""
    out = text
    for pat, repl in _ABBR_RULES:
        def _repl(m: re.Match[str], _r: str = repl, _src: str = out) -> str:
            end_pos = m.end()
            after = _src[end_pos:]
            if not after.strip() or re.match(r"^\s+[A-ZА-ЯЎҚҒҲ]", after):
                return f"{_r}."
            return _r

        out = pat.sub(_repl, out)
    return out


def _decimal_to_uzbek(int_str: str, frac_str: str) -> str:
    int_words = uzbek_int_to_words(int(int_str))
    leading_zeros = len(frac_str) - len(frac_str.lstrip("0"))
    frac_rem = frac_str.lstrip("0")
    frac_parts = ["nol"] * leading_zeros
    if frac_rem:
        frac_parts.append(uzbek_int_to_words(int(frac_rem)))
    elif not frac_parts:
        frac_parts.append("nol")
    return f"{int_words} butun {' '.join(frac_parts)}"


def _num_str_to_uzbek(raw: str) -> str:
    cleaned = raw.replace(",", ".")
    if "." in cleaned:
        int_s, frac_s = cleaned.split(".", 1)
        return _decimal_to_uzbek(int_s, frac_s)
    if len(cleaned) > 12:
        return " ".join(uzbek_int_to_words(int(ch)) for ch in cleaned)
    return uzbek_int_to_words(int(cleaned))


def normalize_numbers_uz(text: str) -> str:
    """Expand idioms, dates, years, times, fractions, units, counts, ordinals, decimals, and numbers."""
    placeholders: dict[str, str] = {}

    def _protect(m: re.Match[str]) -> str:
        key = f"\x00P{len(placeholders)}\x00"
        placeholders[key] = m.group(0)
        return key

    out = _PROTECT_TOKEN_RE.sub(_protect, text)

    # 1. Special idioms (24/7 -> kecha-yu kunduz)
    out = re.sub(r"(?<![\d/])24/7(?![\d/])", "kecha-yu kunduz", out)

    # 2. Years (2026-yil, 2026-yilda)
    out = re.sub(
        r"\b(\d{4})[-‐‑–]?(yil(?:da|dan|ga|ning|ni)?)\b",
        lambda m: f"{uzbek_ordinal_to_words(int(m.group(1)))} {m.group(2)}",
        out,
        flags=re.IGNORECASE,
    )

    # 3. Calendar dates (1-mart, 21-mart, 1-sentabrda)
    out = re.sub(
        rf"\b(\d{{1,2}})[-‐‑–]({_UZ_MONTHS_RE})(da|dan|ga|ning|ni)?\b",
        lambda m: f"{uzbek_ordinal_to_words(int(m.group(1)))} {m.group(2)}{m.group(3) or ''}",
        out,
        flags=re.IGNORECASE,
    )

    # 4. Times HH:MM with optional 'soat ' prefix and suffix (da|dan|ga|gacha)
    def _time_repl(m: re.Match[str]) -> str:
        had_soat = bool(m.group(1))
        h = int(m.group(2))
        mins = int(m.group(3))
        suffix = m.group(4) or ""
        if h == 0 and mins == 0:
            core = "nol nol" if had_soat else "yarim tun"
        else:
            h_words = uzbek_int_to_words(h)
            if mins == 0:
                core = h_words
            elif mins < 10:
                core = f"{h_words} nol {uzbek_int_to_words(mins)}"
            else:
                core = f"{h_words} {uzbek_int_to_words(mins)}"
        prefix = "soat " if had_soat or not (h == 0 and mins == 0) else ""
        return f"{prefix}{core}{suffix}"

    out = re.sub(
        r"(?i)(soat\s+)?(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(da|dan|ga|gacha)?(?!\d)",
        _time_repl,
        out,
    )

    # 5. Fractions (1/2 -> yarim, 1/4 -> chorak, 2/3 -> uchdan ikki)
    def _frac_repl(m: re.Match[str]) -> str:
        a = int(m.group(1))
        b = int(m.group(2))
        if not (1 <= a < b <= 20):
            return m.group(0)
        if (a, b) == (1, 2):
            return "yarim"
        if (a, b) == (1, 4):
            return "chorak"
        return f"{uzbek_int_to_words(b)}dan {uzbek_int_to_words(a)}"

    out = re.sub(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])", _frac_repl, out)

    # 6. Temperature (+25°C, -5°C, 20°)
    def _temp_repl(m: re.Match[str]) -> str:
        sign = m.group(1) or ""
        num = _num_str_to_uzbek(m.group(2))
        prefix = "plyus " if sign == "+" else ("minus " if sign == "-" else "")
        return f"{prefix}{num} daraja"

    out = re.sub(r"([+-])?\s*(\d+(?:[.,]\d+)?)\s*°\s*[CcСс]?", _temp_repl, out)

    # 7. Numbers with attached or spaced units (16GB, 30fps, 100Mbps, 3.5GHz, 50%)
    def _unit_repl(m: re.Match[str]) -> str:
        num_words = _num_str_to_uzbek(m.group(1))
        unit = m.group(2)
        if unit.lower() == "fps":
            return f"soniyasiga {num_words} kadr"
        if unit == "Mbps":
            return f"soniyasiga {num_words} megabit"
        return f"{num_words} {_UNIT_WORDS_CS.get(unit, unit)}"

    out = _UNIT_ATTACHED_RE.sub(_unit_repl, out)

    # 8. Currencies ($100, 100$, €50, 50€)
    out = re.sub(
        r"\$\s*(\d+(?:[.,]\d+)?)",
        lambda m: f"{_num_str_to_uzbek(m.group(1))} dollar",
        out,
    )
    out = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*\$",
        lambda m: f"{_num_str_to_uzbek(m.group(1))} dollar",
        out,
    )
    out = re.sub(
        r"€\s*(\d+(?:[.,]\d+)?)",
        lambda m: f"{_num_str_to_uzbek(m.group(1))} yevro",
        out,
    )
    out = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*€",
        lambda m: f"{_num_str_to_uzbek(m.group(1))} yevro",
        out,
    )

    # 9. Counting suffixes (1ta -> bitta, 21ta -> yigirma bitta, 3tasini -> uchtasini)
    out = re.sub(
        r"\b(\d+)\s*ta(sini|siga|sidan|ning|dan|si|ni|ga|da)?\b",
        lambda m: f"{uzbek_count_to_words(int(m.group(1)))}{m.group(2) or ''}",
        out,
        flags=re.IGNORECASE,
    )

    # 10. Generic ordinals (3-chi, 2-o'rin, 10-sinf)
    out = re.sub(
        r"\b(\d{1,4})-(?:chi|inchi|nchi)\b",
        lambda m: uzbek_ordinal_to_words(int(m.group(1))),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(\d{1,4})-([A-Za-z'ʻʼ]+)",
        lambda m: f"{uzbek_ordinal_to_words(int(m.group(1)))} {m.group(2)}",
        out,
    )

    # 11. Numeric ranges (1-3, 10-15)
    out = re.sub(
        r"\b(\d{1,4})\s*[-–—]\s*(\d{1,4})\b",
        lambda m: f"{uzbek_int_to_words(int(m.group(1)))} {uzbek_int_to_words(int(m.group(2)))}",
        out,
    )

    # 12. Decimals (3.5, 0.25) — skip version numbers like 2.5.1 or IPs
    out = re.sub(
        r"(?<!\.)\b(\d+)[.,](\d+)\b(?!\.\d)",
        lambda m: _decimal_to_uzbek(m.group(1), m.group(2)),
        out,
    )

    # 13. Signed standalone numbers (+2, -10)
    out = re.sub(
        r"(?<!\w)([+-])(\d+)\b",
        lambda m: f"{'plyus' if m.group(1) == '+' else 'minus'} {uzbek_int_to_words(int(m.group(2)))}",
        out,
    )

    # 14. Other numbers with attached Uzbek suffix (2da, 10dan, 5ga, 100lik)
    out = re.sub(
        r"\b(\d+)(da|dan|ga|ka|qa|ni|ning|lar|larni|larga|larda|lardan|chi|lik)\b",
        lambda m: f"{_num_str_to_uzbek(m.group(1))}{m.group(2)}",
        out,
        flags=re.IGNORECASE,
    )

    # 15. Remaining standalone integers
    out = re.sub(r"\b(\d+)\b", lambda m: _num_str_to_uzbek(m.group(1)), out)

    for key, val in placeholders.items():
        out = out.replace(key, val)

    return out


def adapt_tech_terms_uz(text: str) -> str:
    """Adapt common English/tech/app/unit terms to clear Uzbek Cyrillic phonetics."""
    out = _APOSTROPHE_RE.sub("'", text)
    for pat, repl in _TECH_MULTI_PHONETIC:
        out = pat.sub(repl, out)
    out = _TECH_CS_RE.sub(lambda m: _TECH_WORD_PHONETIC_CS[m.group(1)], out)
    out = _TECH_CI_RE.sub(lambda m: _TECH_WORD_PHONETIC_CI[m.group(1).lower()], out)
    return out


def latin_to_cyrillic_uz(text: str) -> str:
    """Single-pass context-aware Uzbek Latin -> Cyrillic transliterator for ElevenLabs TTS."""
    text = _APOSTROPHE_RE.sub("'", text)
    text = _UZ_SUFFIX_AFTER_APOS_RE.sub(r"\1\2", text)
    for pat, repl in _CYR_LOANWORD_FIXES:
        text = pat.sub(repl, text)
    text = _TS_LOANWORD_RE.sub(lambda m: "Ц" if m.group(0)[0].isupper() else "ц", text)

    out: list[str] = []
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if not (("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "'"):
            out.append(ch)
            idx += 1
            continue

        # 1. 3-character sequences: yo', s'h (Is'hoq -> Исҳоқ)
        if idx + 3 <= n:
            tri = text[idx : idx + 3]
            if tri in _TRIPLE_CYR_MAP:
                out.append(_TRIPLE_CYR_MAP[tri])
                idx += 3
                continue

        # 2. Double 'y' before vowel: tayyor -> тайёр
        if (
            idx + 3 <= n
            and ch in ("y", "Y")
            and text[idx + 1] in ("y", "Y")
            and text[idx + 2] in _LATIN_VOWELS
        ):
            out.append("Й" if ch == "Y" else "й")
            idx += 1
            continue

        # 3. 2-character digraphs: o', g', sh, ch, ph, ck, ya, yo, yu, ye
        if idx + 2 <= n:
            di = text[idx : idx + 2]
            if di in _DIGRAPH_CYR_MAP:
                out.append(_DIGRAPH_CYR_MAP[di])
                idx += 2
                continue

        # 4. Context-sensitive e/E: word-initial or after vowel -> э/Э, else е/Е
        if ch in ("e", "E"):
            prev_ch = text[idx - 1] if idx > 0 else ""
            prev_out = out[-1] if out else ""
            at_word_start = (idx == 0) or (not prev_ch.isalpha() and prev_ch != "'")
            after_vowel = (prev_ch in _ALL_VOWELS) or (prev_out in _ALL_VOWELS)
            if at_word_start or after_vowel:
                out.append("Э" if ch == "E" else "э")
            else:
                out.append("Е" if ch == "E" else "е")
            idx += 1
            continue

        # 5. Apostrophe: lexical tutuq belgisi between letters -> ъ, otherwise drop
        if ch == "'":
            prev_is_alpha = idx > 0 and text[idx - 1].isalpha()
            next_is_alpha = idx + 1 < n and text[idx + 1].isalpha()
            if prev_is_alpha and next_is_alpha:
                out.append("ъ")
            idx += 1
            continue

        # 6. Contextual c/C
        if ch in ("c", "C"):
            next_ch = text[idx + 1].lower() if idx + 1 < n else ""
            if next_ch in ("e", "i", "y", "е", "и", "э"):
                out.append("С" if ch == "C" else "с")
            else:
                out.append("К" if ch == "C" else "к")
            idx += 1
            continue

        # 7. Single letter lookup
        out.append(_SINGLE_CYR_MAP.get(ch, ch))
        idx += 1

    return "".join(out)


def _latin_to_cyrillic_uz(text: str) -> str:
    """Backwards-compatible alias for single-pass Uzbek Latin -> Cyrillic transliteration."""
    return latin_to_cyrillic_uz(text)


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


def _expand_short_uz_tokens(text: str) -> str:
    words: list[str] = []
    for token in text.split():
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
    return " ".join(words)


def _clean_text_segment(segment: str) -> str:
    prepared, _ = prepare_text_for_elevenlabs(segment, strip_tags=True)
    return prepared


def _clean_uzbek_latin_for_speech(text: str) -> str:
    """Clean text and apply colloquial Tashkent spoken Uzbek + number/unit/abbr normalization in Latin."""
    seg = _AUDIO_TAG_TOKEN_RE.sub(" ", text)
    seg = _URL_RE.sub("", seg)
    seg = seg.replace("~", "...")
    seg = _MARKDOWN_RE.sub("", seg)
    seg = _EMOJI_RE.sub(" ", seg)
    seg = _APOSTROPHE_RE.sub("'", seg)
    seg = _ELONGATED_RE.sub(r"\1\1", seg)
    seg = _normalize_standard_uzbek_orthography(seg)
    lang = detect_speech_language(seg)
    if lang in ("ja", "ru", "en"):
        return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _SPACE_RE.sub(" ", seg)).strip()
    seg = to_tashkent_spoken(seg)
    seg = expand_uzbek_abbreviations(seg)
    seg = normalize_numbers_uz(seg)
    seg = _apply_lore_phonetics(seg)
    seg = _expand_short_uz_tokens(seg)
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _SPACE_RE.sub(" ", seg)).strip()


def prepare_text_for_elevenlabs(text: str, strip_tags: bool = True) -> tuple[str, str]:
    """Clean, detect language, normalize numbers/units/abbrs, and prepare text for ElevenLabs."""
    if strip_tags:
        cleaned = _AUDIO_TAG_TOKEN_RE.sub(" ", text)
    else:
        cleaned = text
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = cleaned.replace("~", "...")
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_RE.sub("'", cleaned)
    cleaned = _ELONGATED_RE.sub(r"\1\1", cleaned)
    cleaned = _normalize_standard_uzbek_orthography(cleaned)

    lang = detect_speech_language(cleaned)
    if lang in ("ja", "ru", "en"):
        normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _SPACE_RE.sub(" ", cleaned)).strip()
        return normalized, lang

    if lang == "uz_cyr":
        cleaned = normalize_numbers_uz(cleaned)
        cleaned = expand_uzbek_abbreviations(cleaned)
        cleaned = adapt_tech_terms_uz(cleaned)
        cleaned = latin_to_cyrillic_uz(cleaned)
        normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _SPACE_RE.sub(" ", cleaned)).strip()
        return normalized, "uz"

    cleaned = to_tashkent_spoken(cleaned)
    cleaned = expand_uzbek_abbreviations(cleaned)
    cleaned = normalize_numbers_uz(cleaned)
    cleaned = _apply_lore_phonetics(cleaned)
    cleaned = adapt_tech_terms_uz(cleaned)
    cleaned = _expand_short_uz_tokens(cleaned)
    normalized = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _SPACE_RE.sub(" ", cleaned)).strip()
    return latin_to_cyrillic_uz(normalized), "uz"


def _prepare_uzbek_for_tts(text: str, strip_tags: bool = True) -> str:
    """Prepare Uzbek text for ElevenLabs: strip robotic audio tags by default and convert to Uzbek Cyrillic."""
    prepared, _ = prepare_text_for_elevenlabs(text, strip_tags=strip_tags)
    return prepared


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
        language_code: str | None = "uz",
    ) -> tuple[bytes | None, int | None]:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=opus_48000_64"
        payload: dict[str, Any] = {
            "text": text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }
        if model_id != "eleven_multilingual_v2" and language_code:
            payload["language_code"] = language_code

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
                logger.warning("ElevenLabs HTTP %s (%s, lang=%s): %s", resp.status_code, model_id, bool(language_code), resp.text[:200])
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

        speech_text, lang_code = prepare_text_for_elevenlabs(text, strip_tags=True)
        if not speech_text:
            return None

        vid = (voice_id or self.default_voice_id).strip() or self.default_voice_id
        base_settings = dict(MOOD_VOICE_SETTINGS.get(mood, MOOD_VOICE_SETTINGS["playful"]))

        cache_key = self.api_key[:12]
        cached = _ELEVENLABS_MODEL_CACHE.get(cache_key)
        models_to_try = [self.model_id] + [m for m in _MODEL_FALLBACK_CHAIN if m != self.model_id]
        if cached and cached[0] in models_to_try:
            models_to_try.remove(cached[0])
            models_to_try.insert(0, cached[0])

        for model in models_to_try:
            voice_settings = dict(base_settings)
            if model.startswith(("eleven_v3", "eleven_v4")):
                # Eleven v3/v4 require discrete stability values (0.0 Creative, 0.5 Natural, 1.0 Robust)
                voice_settings["stability"] = 0.5

            if model == "eleven_multilingual_v2":
                lang_attempts = [False]
            elif cached and cached[0] == model and not cached[1]:
                lang_attempts = [False]
            else:
                lang_attempts = [True, False]

            for use_lang in lang_attempts:
                audio, status = self._call_tts(
                    speech_text,
                    vid,
                    model,
                    voice_settings,
                    language_code=(lang_code if use_lang else None),
                )
                if audio:
                    _ELEVENLABS_MODEL_CACHE[cache_key] = (model, use_lang)
                    return audio
                if status in (401, 403, 429) or status is None:
                    return None
                if status in (400, 422) and use_lang:
                    continue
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
            head = transcript[:240]
            best_end = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
            if best_end >= 60:
                transcript = head[: best_end + 1].strip()
            else:
                transcript = head.rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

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
            "21-year-old native Tashkent Uzbek woman with a poised, enigmatic, cool-headed femme-fatale demeanor (Ada Wong archetype). Calm, velvety low-medium voice — understated confidence, never bubbly, never giggly, never an announcer or a robot.\n\n"
            "## THE SCENE\n"
            f"Unrushed, composed late-evening smartphone voice note for {target_name}. She speaks effortlessly, slightly detached yet observant, letting every word carry quiet weight.\n\n"
            "### DIRECTOR'S NOTES\n"
            f"- Real Human Dynamics & Prosody: {mood_dir}{dyn_suffix} Use subtle, natural pauses at '—' or '...' — poised and controlled, never hyper or stiff.\n"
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
