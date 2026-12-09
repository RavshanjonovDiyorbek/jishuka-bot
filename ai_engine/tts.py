"""TTS clients: Gemini 2.5 Flash TTS (Director's Notes + ffmpeg mic chain) & ElevenLabs v4 fallback."""

from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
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

_LORE_PHONETICS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bOvergeared\b", re.IGNORECASE), "Overgird"),
    (re.compile(r"\bBow\s+Saint\b", re.IGNORECASE), "Bou Seynt"),
    (re.compile(r"\bSatisfy\b", re.IGNORECASE), "Satisfay"),
    (re.compile(r"\bJishuka\b", re.IGNORECASE), "Jishuka"),
]

MOOD_VOICE_SETTINGS: dict[str, dict[str, float]] = {
    "playful": {"stability": 0.40, "similarity_boost": 0.78, "style": 0.28},
    "warm": {"stability": 0.44, "similarity_boost": 0.80, "style": 0.22},
    "flirty": {"stability": 0.38, "similarity_boost": 0.80, "style": 0.30},
    "confident": {"stability": 0.46, "similarity_boost": 0.78, "style": 0.24},
    "battle": {"stability": 0.42, "similarity_boost": 0.80, "style": 0.32},
    "annoyed": {"stability": 0.45, "similarity_boost": 0.78, "style": 0.25},
}

_MODEL_FALLBACK_CHAIN = ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_multilingual_v2")
_RETRY_BACKOFFS = (0.7, 1.5)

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
    ("Leda", "Mayin, samimiy va jonli qiz"),
    ("Aoede", "Quvnoq, tiniq va dadil qiz"),
    ("Kore", "Iliq va ishonchli qiz"),
    ("Zephyr", "Yengil va sho'x qiz"),
]

MOOD_VOCAL_DIRECTIONS: dict[str, str] = {
    "playful": "Playful, bubbly, slightly teasing, light giggling energy with natural pitch rises",
    "flirty": "Intimate, warm, softly teasing, affectionate voice dropping softer and closer on tender words",
    "warm": "Gentle, caring, reassuring, heartfelt and relaxed conversational warmth",
    "confident": "Upbeat, self-assured, expressive and lively",
    "battle": "Energetic, bold, determined and spirited",
    "annoyed": "Slightly pouting, mock-grumpy yet still fond, with a playful sigh",
}

_MIC_FILTER_CHAIN = (
    "silenceremove=start_periods=1:start_duration=0.03:start_threshold=-45dB,"
    "highpass=f=85,lowpass=f=13500,"
    "equalizer=f=3000:width_type=o:width=1.4:g=1.5,"
    "acompressor=threshold=-18dB:ratio=2.5:attack=15:release=120,"
    "dynaudnorm=f=150:g=11"
)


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


def _clean_text_segment(segment: str) -> str:
    cleaned = _URL_RE.sub("", segment)
    cleaned = cleaned.replace("~", "...")
    cleaned = _MARKDOWN_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_RE.sub("'", cleaned)
    cleaned = _ELONGATED_RE.sub(r"\1\1", cleaned)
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


def _prepare_uzbek_for_tts(text: str) -> str:
    """Prepare Uzbek text for ElevenLabs v4: preserve audio tags, convert speech to Uzbek Cyrillic."""
    parts = _AUDIO_TAG_TOKEN_RE.split(text)
    processed: list[str] = []
    for part in parts:
        if not part:
            continue
        if _AUDIO_TAG_TOKEN_RE.fullmatch(part):
            processed.append(part.lower())
        else:
            cleaned = _clean_text_segment(part)
            if cleaned:
                processed.append(cleaned)
    return _SPACE_RE.sub(" ", " ".join(processed)).strip()


def _pcm_to_ogg_opus(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes | None:
    """Encode 16-bit mono PCM bytes to Telegram-native VoIP OGG Opus with smartphone mic post-processing."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg  # type: ignore[import-untyped]

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if not ffmpeg_bin:
        logger.warning("ffmpeg binary not found; cannot encode OGG Opus")
        return None

    try:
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
                "32k",
                "-vbr",
                "on",
                "-application",
                "voip",
                "-f",
                "ogg",
                "pipe:1",
            ],
            input=pcm_bytes,
            capture_output=True,
            timeout=25,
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


class ElevenLabsTTS:
    """Persistent HTTP/2 ElevenLabs REST API client outputting Telegram-native OGG Opus audio."""

    def __init__(
        self,
        api_key: str,
        default_voice_id: str = "EXAVITQu4vr4xnSDxMaL",
        model_id: str = "eleven_v4",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.default_voice_id = default_voice_id.strip() or "EXAVITQu4vr4xnSDxMaL"
        self.model_id = model_id.strip() or "eleven_v4"
        self.timeout = timeout
        self._client = httpx.Client(http2=True, timeout=timeout)

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _call_tts(
        self,
        text: str,
        voice_id: str,
        model_id: str,
        voice_settings: dict[str, float],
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
        for attempt in range(len(_RETRY_BACKOFFS) + 1):
            try:
                resp = self._client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    return resp.content, 200
                logger.warning("ElevenLabs HTTP %s (%s): %s", resp.status_code, model_id, resp.text[:200])
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                return None, resp.status_code
            except httpx.HTTPError as err:
                logger.warning("ElevenLabs TTS failed (%s): %s", model_id, err)
                if attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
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
        speech_text = _prepare_uzbek_for_tts(text)
        if not speech_text:
            return None

        vid = (voice_id or self.default_voice_id).strip() or self.default_voice_id
        voice_settings = MOOD_VOICE_SETTINGS.get(mood, MOOD_VOICE_SETTINGS["playful"])

        models_to_try = [self.model_id] + [m for m in _MODEL_FALLBACK_CHAIN if m != self.model_id]
        for model in models_to_try:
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


class GeminiTTS:
    """Persistent HTTP/2 Google Gemini 2.5 Flash TTS using canonical 4-block Director's Notes."""

    def __init__(
        self,
        api_key: str,
        default_voice: str = "Leda",
        timeout: float = 35.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.default_voice = default_voice.strip() or "Leda"
        self.timeout = timeout
        self._client = httpx.Client(http2=True, timeout=timeout)

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _prepare_prompt(self, text: str, mood: str, is_owner: bool, target_name: str = "him") -> str:
        """Build 4-block Director's Notes prompt while preserving inline audio tags in TRANSCRIPT."""
        parts = _AUDIO_TAG_TOKEN_RE.split(text)
        cleaned_parts: list[str] = []
        for part in parts:
            if not part:
                continue
            if _AUDIO_TAG_TOKEN_RE.fullmatch(part):
                cleaned_parts.append(part.lower())
            else:
                seg = _URL_RE.sub("", part)
                seg = seg.replace("~", "...")
                seg = _MARKDOWN_RE.sub("", seg)
                seg = _EMOJI_RE.sub(" ", seg)
                seg = _APOSTROPHE_RE.sub("'", seg)
                seg = _ELONGATED_RE.sub(r"\1\1", seg)
                seg = _apply_lore_phonetics(seg)
                seg = _SPACE_RE.sub(" ", seg).strip()
                if seg:
                    cleaned_parts.append(seg)

        transcript = _SPACE_RE.sub(" ", " ".join(cleaned_parts)).strip()
        mood_dir = MOOD_VOCAL_DIRECTIONS.get(mood, MOOD_VOCAL_DIRECTIONS["playful"])
        target_person = f"her beloved boyfriend {target_name}" if is_owner else f"her friend {target_name}"

        return (
            "Synthesize speech for the performance below. Metadata sections are direction ONLY — "
            "do NOT read them aloud. Speak ONLY the Uzbek lines under #### TRANSCRIPT.\n\n"
            "# AUDIO PROFILE\n"
            "Jishuka: A 21-year-old affectionate, witty young Uzbek woman from Tashkent. "
            "Natural, warm, slightly breathy female timbre — never an announcer or AI assistant.\n\n"
            "## THE SCENE\n"
            f"Quiet room in the evening, holding her smartphone close to her lips, recording a spontaneous personal Telegram voice note to {target_person}.\n\n"
            "### DIRECTOR'S NOTES\n"
            "- Accent & Phonetics: Native colloquial Tashkent Uzbek. Deep uvular 'q' and 'gʻ', soft rounded 'oʻ', natural Uzbek vowel flow, warm rising pitch at the end of questions.\n"
            f"- Delivery & Dynamics: {mood_dir}. Begin naturally with a slight micro-breath as if pressing the Telegram mic button. "
            "Speak faster on playful/teasing phrases, and slow down while dropping volume closer to an intimate near-whisper on tender words.\n\n"
            "#### TRANSCRIPT\n"
            f"{transcript}"
        )

    def synthesize(
        self,
        text: str,
        voice_name: str | None = None,
        mood: str = "playful",
        is_owner: bool = False,
        target_name: str = "him",
    ) -> bytes | None:
        """Synthesize expressive Uzbek speech via Gemini 2.5 Flash TTS as OGG Opus bytes."""
        if not self.api_key:
            return None
        stripped = _AUDIO_TAG_TOKEN_RE.sub("", text)
        stripped = _EMOJI_RE.sub("", stripped)
        stripped = _MARKDOWN_RE.sub("", stripped).strip()
        if not stripped:
            return None

        vname = (voice_name or self.default_voice).strip() or self.default_voice
        prompt = self._prepare_prompt(text, mood, is_owner, target_name=target_name)
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash-preview-tts:generateContent?key={self.api_key}"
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
        for attempt in range(len(_RETRY_BACKOFFS) + 1):
            try:
                resp = self._client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    break
                logger.warning("GeminiTTS HTTP %s: %s", resp.status_code, resp.text[:250])
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                return None
            except (httpx.HTTPError, ValueError) as err:
                logger.warning("GeminiTTS failed: %s", err)
                if attempt < len(_RETRY_BACKOFFS):
                    time.sleep(_RETRY_BACKOFFS[attempt])
                    continue
                return None

        if data is None:
            return None

        try:
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    pcm = base64.b64decode(inline["data"])
                    if pcm:
                        return _pcm_to_ogg_opus(pcm, sample_rate=24000)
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
