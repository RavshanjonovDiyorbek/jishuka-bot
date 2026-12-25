"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _parse_admin_ids_ordered(raw: str) -> tuple[int, ...]:
    ids: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned.isdigit():
            val = int(cleaned)
            if val not in ids:
                ids.append(val)
    return tuple(ids)


def _parse_admin_ids(raw: str) -> set[int]:
    return set(_parse_admin_ids_ordered(raw))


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


def _parse_csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


@dataclass(frozen=True)
class Config:
    """Runtime settings for the Jishuka Telegram bot."""

    bot_token: str
    admin_ids: set[int]
    db_path: str
    database_url: str
    gemini_api_key: str
    gemini_api_keys: tuple[str, ...]
    gemini_model: str
    tts_provider: str
    gemini_tts_voice: str
    elevenlabs_api_key: str
    elevenlabs_voice_id: str
    elevenlabs_model: str
    kotib_api_key: str
    kotib_voice: str
    fish_api_key: str
    fish_voice_id: str
    dashboard_token: str
    webhook_url: str
    webhook_secret: str
    timezone: str
    voice_mode: str
    proactive_enabled: bool
    port: int | None
    host: str = "0.0.0.0"
    zanslab_api_key: str = ""
    zanslab_base_url: str = "https://zanslab.id/v1"
    zanslab_model: str = "de/deepseek-v4.1-flash"
    ai_provider: str = "auto"
    primary_owner_id: int | None = None


def load_config() -> Config:
    """Load configuration from environment variables with safe defaults."""
    primary_key = os.getenv("GEMINI_API_KEY", "").strip()
    extra_keys = _parse_csv_list(os.getenv("GEMINI_API_KEYS", ""))
    merged_keys: list[str] = []
    for candidate in ([primary_key] if primary_key else []) + extra_keys:
        if candidate and candidate not in merged_keys:
            merged_keys.append(candidate)
    ordered_admins = _parse_admin_ids_ordered(os.getenv("ADMIN_IDS", ""))

    return Config(
        bot_token=os.getenv("BOT_TOKEN", "").strip(),
        admin_ids=set(ordered_admins),
        primary_owner_id=(ordered_admins[0] if ordered_admins else None),
        db_path=os.getenv("DB_PATH", "data/jishuka.db").strip() or "data/jishuka.db",
        database_url=os.getenv("DATABASE_URL", "").strip(),
        gemini_api_key=merged_keys[0] if merged_keys else "",
        gemini_api_keys=tuple(merged_keys),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        tts_provider=os.getenv("TTS_PROVIDER", "elevenlabs").strip().lower() or "elevenlabs",
        gemini_tts_voice=os.getenv("GEMINI_TTS_VOICE", "Aoede").strip() or "Aoede",
        elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
        elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL").strip() or "EXAVITQu4vr4xnSDxMaL",
        elevenlabs_model=os.getenv("ELEVENLABS_MODEL", "eleven_v4").strip() or "eleven_v4",
        kotib_api_key=os.getenv("KOTIB_API_KEY", "").strip(),
        kotib_voice=os.getenv("KOTIB_VOICE", "Laylo").strip() or "Laylo",
        fish_api_key=os.getenv("FISH_AUDIO_API_KEY", "").strip(),
        fish_voice_id=os.getenv("FISH_AUDIO_VOICE_ID", "").strip(),
        dashboard_token=os.getenv("DASHBOARD_TOKEN", "").strip(),
        webhook_url=os.getenv("WEBHOOK_URL", "").strip().rstrip("/"),
        webhook_secret=os.getenv("WEBHOOK_SECRET", "").strip(),
        timezone=os.getenv("BOT_TIMEZONE", "Asia/Tashkent").strip() or "Asia/Tashkent",
        voice_mode=os.getenv("VOICE_MODE", "auto").strip().lower() or "auto",
        proactive_enabled=_parse_bool(os.getenv("PROACTIVE_ENABLED", "true"), default=True),
        port=_parse_port(os.getenv("PORT", "")),
        host=(os.getenv("IP") or os.getenv("HOST") or "0.0.0.0").strip() or "0.0.0.0",
        zanslab_api_key=os.getenv("ZANSLAB_API_KEY", "").strip(),
        zanslab_base_url=(
            os.getenv("ZANSLAB_BASE_URL", "https://zanslab.id/v1").strip().rstrip("/")
            or "https://zanslab.id/v1"
        ),
        zanslab_model=(
            os.getenv("ZANSLAB_MODEL", "de/deepseek-v4.1-flash").strip()
            or "de/deepseek-v4.1-flash"
        ),
        ai_provider=(os.getenv("AI_PROVIDER", "auto").strip().lower() or "auto"),
    )
