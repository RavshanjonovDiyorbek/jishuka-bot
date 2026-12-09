"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _parse_admin_ids(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned.isdigit():
            ids.add(int(cleaned))
    return ids


def _parse_port(raw: str) -> int | None:
    cleaned = raw.strip()
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _parse_bool(raw: str, default: bool = True) -> bool:
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    return cleaned in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    """Runtime settings for the Jishuka Telegram bot."""

    bot_token: str
    admin_ids: set[int]
    db_path: str
    database_url: str
    gemini_api_key: str
    gemini_model: str
    tts_provider: str
    gemini_tts_voice: str
    elevenlabs_api_key: str
    elevenlabs_voice_id: str
    elevenlabs_model: str
    webhook_url: str
    webhook_secret: str
    timezone: str
    voice_mode: str
    proactive_enabled: bool
    port: int | None


def load_config() -> Config:
    """Load configuration from environment variables with safe defaults."""
    return Config(
        bot_token=os.getenv("BOT_TOKEN", "").strip(),
        admin_ids=_parse_admin_ids(os.getenv("ADMIN_IDS", "")),
        db_path=os.getenv("DB_PATH", "data/jishuka.db").strip() or "data/jishuka.db",
        database_url=os.getenv("DATABASE_URL", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        tts_provider=os.getenv("TTS_PROVIDER", "elevenlabs").strip().lower() or "elevenlabs",
        gemini_tts_voice=os.getenv("GEMINI_TTS_VOICE", "Leda").strip() or "Leda",
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL").strip() or "EXAVITQu4vr4xnSDxMaL",
        elevenlabs_model=os.getenv("ELEVENLABS_MODEL", "eleven_v4").strip() or "eleven_v4",
        webhook_url=os.getenv("WEBHOOK_URL", "").strip().rstrip("/"),
        webhook_secret=os.getenv("WEBHOOK_SECRET", "").strip(),
        timezone=os.getenv("BOT_TIMEZONE", "Asia/Tashkent").strip() or "Asia/Tashkent",
        voice_mode=os.getenv("VOICE_MODE", "auto").strip().lower() or "auto",
        proactive_enabled=_parse_bool(os.getenv("PROACTIVE_ENABLED", "true"), default=True),
        port=_parse_port(os.getenv("PORT", "")),
    )
