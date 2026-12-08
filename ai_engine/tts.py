"""TTS clients: Gemini 2.5 Flash TTS (primary, genuinely expressive) & ElevenLabs v4 (fallback)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import wave
from typing import Any

logger = logging.getLogger("jishuka-tts")

_URL_RE = re.compile(r"https?://\S+")
_AUDIO_TAG_TOKEN_RE = re.compile(
    r"(\[(?:giggles|laughs|sighs|softly|whispers|excited)\])",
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

MOOD_VOICE_SETTINGS: dict[str, dict[str, float]] = {
    "playful": {"stability": 0.40, "similarity_boost": 0.78, "style": 0.28},
    "warm": {"stability": 0.44, "similarity_boost": 0.80, "style": 0.22},
    "flirty": {"stability": 0.38, "similarity_boost": 0.80, "style": 0.30},
    "confident": {"stability": 0.46, "similarity_boost": 0.78, "style": 0.24},
    "battle": {"stability": 0.42, "similarity_boost": 0.80, "style": 0.32},
    "annoyed": {"stability": 0.45, "similarity_boost": 0.78, "style": 0.25},
}

_MODEL_FALLBACK_CHAIN = ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_multilingual_v2")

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


def _latin_to_cyrillic_uz(text: str) -> str:
    """Convert Uzbek Latin text to Uzbek Cyrillic for unambiguous TTS pronunciation."""
    text = _APOSTROPHE_RE.sub("'", text)
    # Word-initial e/E -> э/Э (mid-word e becomes е)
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
    cleaned = _ELONGATED_RE.sub(r"\1", cleaned)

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


class ElevenLabsTTS:
    """Lightweight ElevenLabs REST API client outputting Telegram-native OGG Opus audio."""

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
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/ogg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read(), resp.status
        except urllib.error.HTTPError as err:
            body = ""
            try:
                body = err.read().decode("utf-8", errors="ignore")[:250]
            except Exception:
                pass
            logger.warning("ElevenLabs HTTPError %s (%s): %s", err.code, model_id, body)
            return None, err.code
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            logger.warning("ElevenLabs TTS failed (%s): %s", model_id, err)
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
        for idx, model in enumerate(models_to_try):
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
        req = urllib.request.Request(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": self.api_key},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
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


GEMINI_VOICES: list[tuple[str, str]] = [
    ("Leda", "Mayin, samimiy va jonli qiz"),
    ("Aoede", "Quvnoq, tiniq va dadil qiz"),
    ("Kore", "Iliq va ishonchli qiz"),
    ("Zephyr", "Yengil va sho'x qiz"),
]

MOOD_VOCAL_DIRECTIONS: dict[str, str] = {
    "playful": "Playful, bubbly, slightly teasing, light giggling energy with natural pitch rises.",
    "flirty": "Intimate, warm, softly teasing, affectionate voice dropping softer and closer on tender words.",
    "warm": "Gentle, caring, reassuring, heartfelt and relaxed conversational warmth.",
    "confident": "Upbeat, self-assured, expressive and lively.",
    "battle": "Energetic, bold, determined and spirited.",
    "annoyed": "Slightly pouting, mock-grumpy yet still fond, with a playful sigh.",
}

_TAG_ACTING_CUES: dict[str, str] = {
    "giggles": "Include a brief soft, natural giggle where appropriate.",
    "laughs": "Include a light, warm laugh where appropriate.",
    "sighs": "Include a soft, natural sigh.",
    "softly": "Drop your voice softer and gentler.",
    "whispers": "Speak parts in a close, intimate whisper.",
    "excited": "Sound genuinely excited and animated.",
}


def _pcm_to_ogg_opus(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Encode 16-bit mono PCM bytes to Telegram-native OGG Opus via ffmpeg, with WAV fallback."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg  # type: ignore[import-untyped]

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if ffmpeg_bin:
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
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "48k",
                    "-f",
                    "ogg",
                    "pipe:1",
                ],
                input=pcm_bytes,
                capture_output=True,
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.startswith(b"OggS"):
                return proc.stdout
            logger.warning("ffmpeg OGG Opus encoding failed (rc=%s), falling back to WAV", proc.returncode)
        except Exception as err:
            logger.warning("ffmpeg invocation failed (%s), falling back to WAV", err)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class GeminiTTS:
    """Google Gemini 2.5 Flash TTS client producing expressive, human-like Uzbek voice notes."""

    def __init__(
        self,
        api_key: str,
        default_voice: str = "Leda",
        timeout: float = 35.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.default_voice = default_voice.strip() or "Leda"
        self.timeout = timeout

    def _prepare_prompt(self, text: str, mood: str, is_owner: bool) -> str:
        cues: list[str] = []
        for match in _AUDIO_TAG_TOKEN_RE.finditer(text):
            key = match.group(1).strip("[]").lower()
            if key in _TAG_ACTING_CUES and _TAG_ACTING_CUES[key] not in cues:
                cues.append(_TAG_ACTING_CUES[key])

        cleaned = _AUDIO_TAG_TOKEN_RE.sub(" ", text)
        cleaned = _URL_RE.sub("", cleaned)
        cleaned = cleaned.replace("~", "...")
        cleaned = _MARKDOWN_RE.sub("", cleaned)
        cleaned = _EMOJI_RE.sub(" ", cleaned)
        cleaned = _APOSTROPHE_RE.sub("'", cleaned)
        cleaned = _SPACE_RE.sub(" ", cleaned).strip()

        mood_dir = MOOD_VOCAL_DIRECTIONS.get(mood, MOOD_VOCAL_DIRECTIONS["playful"])
        rel_dir = (
            "You are sending a personal voice note to your beloved boyfriend on Telegram."
            if is_owner
            else "You are sending a casual voice note to a friend on Telegram."
        )
        extra_cue = (" " + " ".join(cues)) if cues else ""
        return (
            f"Act as a real young Uzbek woman speaking naturally in colloquial Tashkent Uzbek — NOT reading like a robot or announcer. "
            f"{rel_dir} Mood: {mood_dir}{extra_cue} "
            f"Vary your pitch, volume (soft/intimate on quiet words, lively on questions/exclamations), breath, and natural pauses:\n\n"
            f"{cleaned}"
        )

    def synthesize(
        self,
        text: str,
        voice_name: str | None = None,
        mood: str = "playful",
        is_owner: bool = False,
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
        prompt = self._prepare_prompt(text, mood, is_owner)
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
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            body = ""
            try:
                body = err.read().decode("utf-8", errors="ignore")[:250]
            except Exception:
                pass
            logger.warning("GeminiTTS HTTPError %s: %s", err.code, body)
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            logger.warning("GeminiTTS failed: %s", err)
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
