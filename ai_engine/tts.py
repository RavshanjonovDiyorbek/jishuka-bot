"""ElevenLabs Text-to-Speech client for Jishuka voice replies."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger("jishuka-tts")

_MARKDOWN_RE = re.compile(r"[*_`~]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]+",
    flags=re.UNICODE,
)
_SPACE_RE = re.compile(r"\s+")


def _clean_for_speech(text: str) -> str:
    """Strip markdown symbols and emojis so ElevenLabs speaks cleanly."""
    cleaned = _MARKDOWN_RE.sub("", text)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


class ElevenLabsTTS:
    """Lightweight ElevenLabs REST API client using Python stdlib."""

    def __init__(
        self,
        api_key: str,
        default_voice_id: str = "FGY2WhTYpPnrIDTdsKH5",
        model_id: str = "eleven_v3",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.default_voice_id = default_voice_id.strip() or "FGY2WhTYpPnrIDTdsKH5"
        self.model_id = model_id.strip() or "eleven_v3"
        self.timeout = timeout

    def _call_tts(self, text: str, voice_id: str, model_id: str) -> tuple[bytes | None, int | None]:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": 0.45,
                "similarity_boost": 0.80,
                "style": 0.35,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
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
            logger.warning("ElevenLabs TTS failed: %s", err)
            return None, None

    def synthesize(self, text: str, voice_id: str | None = None) -> bytes | None:
        """Convert reply text to MP3 bytes via ElevenLabs, returning None on error."""
        if not self.api_key:
            return None
        speech_text = _clean_for_speech(text)
        if not speech_text:
            return None

        vid = (voice_id or self.default_voice_id).strip() or self.default_voice_id
        audio, status = self._call_tts(speech_text, vid, self.model_id)
        if audio:
            return audio

        # Fallback if selected model (e.g. eleven_v3) rejects a parameter or isn't enabled on voice
        if status is not None and 400 <= status < 500 and self.model_id != "eleven_multilingual_v2":
            fallback_audio, _ = self._call_tts(speech_text, vid, "eleven_multilingual_v2")
            return fallback_audio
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
