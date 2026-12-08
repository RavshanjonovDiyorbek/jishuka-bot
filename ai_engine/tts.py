"""ElevenLabs Text-to-Speech client (v4, OGG Opus, mood-aware voice settings, Uzbek pre-processor)."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger("jishuka-tts")

_URL_RE = re.compile(r"https?://\S+")
_MARKDOWN_RE = re.compile(r"[*_`~#>\[\]]+")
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
    "assalom": "assalomu alaykum",
    "qalesan": "qalaysan",
    "qalesiz": "qalaysiz",
    "qales": "qalaysan",
    "nma": "nima",
    "nmagap": "nima gap",
    "xop": "xo'p",
    "xosh": "xo'sh",
    "rahmattt": "rahmat",
    "tashakkur": "rahmat",
    "kn": "keyin",
    "chotki": "zo'r",
}

MOOD_VOICE_SETTINGS: dict[str, dict[str, float]] = {
    "playful": {"stability": 0.52, "similarity_boost": 0.76, "style": 0.10},
    "warm": {"stability": 0.58, "similarity_boost": 0.78, "style": 0.0},
    "flirty": {"stability": 0.50, "similarity_boost": 0.78, "style": 0.08},
    "confident": {"stability": 0.62, "similarity_boost": 0.76, "style": 0.05},
    "battle": {"stability": 0.56, "similarity_boost": 0.78, "style": 0.12},
    "annoyed": {"stability": 0.58, "similarity_boost": 0.75, "style": 0.08},
}

_MODEL_FALLBACK_CHAIN = ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_multilingual_v2")


def _prepare_uzbek_for_tts(text: str) -> str:
    """Normalize Uzbek text and expand chat slang so TTS reads smoothly and naturally."""
    cleaned = _URL_RE.sub("", text)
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

    return _SPACE_RE.sub(" ", " ".join(words)).strip()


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
            # Only continue fallback chain on 4xx model/parameter rejection
            if status is None or not (400 <= status < 500) or status in (401, 403, 429):
                if idx == 0 and status in (401, 403, 429):
                    break
                if status is None:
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
