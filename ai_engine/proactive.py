"""Proactive Initiative Engine: scheduled & /ping-triggered unprompted follow-ups in local timezone."""

from __future__ import annotations

import asyncio
import html
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from aiogram import Bot
from aiogram.types import BufferedInputFile

from ai_engine.engine import JishukaEngine, ReplyResult
from ai_engine.tts import ElevenLabsTTS, FishAudioTTS, GeminiTTS, KotibTTS
from config import Config

logger = logging.getLogger("jishuka-proactive")

_BOLD_MD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_ITALIC_MD_RE = re.compile(r"(?:(?<=^)|(?<=\s))\*([^*\s\n][^*\n]*?)\*(?=\s|$|[.,!?:;])")


def _markdown_to_telegram_html(text: str) -> str:
    """Escape HTML and convert **bold** / *italic* markdown spans to Telegram HTML."""
    escaped = html.escape(text, quote=False)
    converted = _BOLD_MD_RE.sub(r"<b>\1</b>", escaped)
    converted = _ITALIC_MD_RE.sub(r"<i>\1</i>", converted)
    return converted


class ProactiveEngine:
    """Checks for due episodic follow-ups and silent owner check-ins without spamming."""

    def __init__(
        self,
        engine: JishukaEngine,
        bot: Bot,
        gemini_tts: GeminiTTS | None,
        eleven_tts: ElevenLabsTTS | None,
        cfg: Config,
        kotib_tts: KotibTTS | None = None,
        fish_tts: FishAudioTTS | None = None,
    ) -> None:
        self.engine = engine
        self.bot = bot
        self.gemini_tts = gemini_tts
        self.eleven_tts = eleven_tts
        self.kotib_tts = kotib_tts
        self.fish_tts = fish_tts
        self.cfg = cfg
        self._lock = asyncio.Lock()
        try:
            self._tz = ZoneInfo(cfg.timezone)
        except Exception as err:
            logger.warning("ZoneInfo(%s) failed (%s); falling back to fixed offset", cfg.timezone, err)
            self._tz = timezone(timedelta(hours=5)) if cfg.timezone == "Asia/Tashkent" else timezone.utc

    def _is_enabled(self) -> bool:
        default_val = "on" if self.cfg.proactive_enabled else "off"
        return self.engine.get_setting("proactive_enabled", default_val) == "on"

    def _is_quiet_hours(self, local_dt: datetime) -> bool:
        # Quiet hours: 00:30 to 08:00 local time
        minutes = local_dt.hour * 60 + local_dt.minute
        return 30 <= minutes < 8 * 60

    async def _deliver(self, user_id: int, result: ReplyResult) -> None:
        voice_enabled = self.engine.get_setting("voice_enabled", "on") == "on"
        has_tts = any(
            p is not None for p in (self.gemini_tts, self.eleven_tts, self.kotib_tts, self.fish_tts)
        )
        if voice_enabled and has_tts and result.send_voice:
            provider = self.engine.get_setting("tts_provider", self.cfg.tts_provider)
            g_voice = self.engine.get_setting("gemini_voice", "") or self.cfg.gemini_tts_voice
            e_voice = self.engine.get_setting("voice_id", "") or self.cfg.elevenlabs_voice_id
            k_voice = self.engine.get_setting("kotib_voice", "") or self.cfg.kotib_voice
            f_voice = self.engine.get_setting("fish_voice_id", "") or self.cfg.fish_voice_id

            order = [provider] + [p for p in ("kotib", "fish", "elevenlabs", "gemini") if p != provider]
            audio_bytes: bytes | None = None
            for prov in order:
                if prov == "kotib" and self.kotib_tts is not None:
                    audio_bytes = await asyncio.to_thread(
                        self.kotib_tts.synthesize, result.voice_script, k_voice, result.mood
                    )
                elif prov == "fish" and self.fish_tts is not None:
                    audio_bytes = await asyncio.to_thread(
                        self.fish_tts.synthesize, result.voice_script, f_voice, result.mood
                    )
                elif prov == "elevenlabs" and self.eleven_tts is not None:
                    audio_bytes = await asyncio.to_thread(
                        self.eleven_tts.synthesize, result.voice_script, e_voice, result.mood
                    )
                elif prov == "gemini" and self.gemini_tts is not None:
                    audio_bytes = await asyncio.to_thread(
                        self.gemini_tts.synthesize,
                        result.voice_script,
                        g_voice,
                        result.mood,
                        result.is_owner,
                        result.user_name,
                    )
                if audio_bytes:
                    break

            if audio_bytes:
                await self.bot.send_voice(
                    chat_id=user_id,
                    voice=BufferedInputFile(audio_bytes, filename="jishuka.ogg"),
                )
                return

        await self.bot.send_message(chat_id=user_id, text=result.text)

    async def _check_reminders_unlocked(self, now_iso: str, voice_mode: str) -> int:
        due_reminders = await asyncio.to_thread(self.engine.memory.get_due_reminders, now_iso, 5)
        sent = 0
        for item in due_reminders:
            uid = int(item["user_id"])
            if not self.engine.is_admin(uid):
                continue
            target_chat = int(item.get("chat_id") or 0) or uid
            res = await asyncio.to_thread(
                self.engine.generate_reminder_message,
                uid,
                str(item["reminder_text"]),
                voice_mode,
            )
            try:
                await self._deliver(target_chat, res)
                await asyncio.to_thread(self.engine.memory.mark_reminder_done, int(item["id"]))
                sent += 1
            except Exception as err:
                logger.warning("Explicit reminder send failed for %s: %s", uid, err)
        return sent

    async def _send_news_to_channels(self, channels: list[dict[str, Any]], digest: str) -> int:
        html_text = _markdown_to_telegram_html(digest)
        sent = 0
        for ch in channels:
            ch_id = int(ch["chat_id"])
            try:
                await self.bot.send_message(
                    chat_id=ch_id,
                    text=html_text,
                    parse_mode="HTML",
                    disable_web_page_preview=True,
                )
                sent += 1
            except Exception as err:
                logger.warning("HTML AI news send failed for channel %s (%s); retrying plain text", ch_id, err)
                try:
                    await self.bot.send_message(
                        chat_id=ch_id,
                        text=digest,
                        disable_web_page_preview=True,
                    )
                    sent += 1
                except Exception as plain_err:
                    logger.warning("AI news send failed for channel %s: %s", ch_id, plain_err)
        return sent

    async def _check_daily_news_unlocked(self, local_dt: datetime) -> int:
        if local_dt.hour == 23 and local_dt.minute >= 59:
            target_date = local_dt.strftime("%Y-%m-%d")
        elif local_dt.hour < 2:
            target_date = (local_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            return 0

        if self.engine.get_setting("last_ai_news_date", "") == target_date:
            return 0

        channels = [
            c
            for c in await asyncio.to_thread(self.engine.list_managed_channels, "channel")
            if int(c.get("news_enabled", 1)) == 1
        ]
        if not channels:
            logger.info("Daily AI news (%s) skipped: no enabled managed channels", target_date)
            return 0

        logger.info("Generating scheduled daily AI news for %s (%d channel(s))", target_date, len(channels))
        digest = await asyncio.to_thread(self.engine.generate_daily_ai_news, target_date)
        if not digest:
            logger.warning("Daily AI news (%s) generation returned empty digest", target_date)
            return 0

        sent = await self._send_news_to_channels(channels, digest)
        if sent > 0:
            await asyncio.to_thread(self.engine.set_setting, "last_ai_news_date", target_date)
            await asyncio.to_thread(self.engine.commit_last_news_keys, target_date)
            logger.info("Scheduled daily AI news (%s) sent to %d/%d channel(s)", target_date, sent, len(channels))
        return sent

    async def publish_ai_news_now(self) -> tuple[int, int, str | None]:
        """Manually generate and publish daily AI news digest to all enabled admin channels."""
        channels = [
            c
            for c in await asyncio.to_thread(self.engine.list_managed_channels, "channel")
            if int(c.get("news_enabled", 1)) == 1
        ]
        if not channels:
            return 0, 0, None
        async with self._lock:
            local_date = datetime.now(timezone.utc).astimezone(self._tz).strftime("%Y-%m-%d")
            digest = await asyncio.to_thread(self.engine.generate_daily_ai_news, local_date)
            if not digest:
                return 0, len(channels), None
            sent = await self._send_news_to_channels(channels, digest)
            if sent > 0:
                await asyncio.to_thread(self.engine.commit_last_news_keys, local_date)
            return sent, len(channels), digest

    async def check_reminders_once(self) -> int:
        """Check due explicit reminders and the 23:59 daily AI news schedule."""
        if self._lock.locked():
            return 0
        async with self._lock:
            now_utc = datetime.now(timezone.utc)
            now_iso = now_utc.isoformat(timespec="seconds")
            local_dt = now_utc.astimezone(self._tz)
            voice_mode = self.engine.get_setting("voice_mode", self.cfg.voice_mode)
            sent = await self._check_reminders_unlocked(now_iso, voice_mode)
            sent += await self._check_daily_news_unlocked(local_dt)
            return sent

    async def check_and_send_once(self) -> int:
        """Run reminders, daily AI news, and proactive check-in cycle."""
        if self._lock.locked():
            return 0

        async with self._lock:
            now_utc = datetime.now(timezone.utc)
            now_iso = now_utc.isoformat(timespec="seconds")
            local_dt = now_utc.astimezone(self._tz)
            voice_mode = self.engine.get_setting("voice_mode", self.cfg.voice_mode)
            sent_count = await self._check_reminders_unlocked(now_iso, voice_mode)
            sent_count += await self._check_daily_news_unlocked(local_dt)

            if not self._is_enabled():
                return sent_count

            if self._is_quiet_hours(local_dt):
                return sent_count

            # 1. Due episodic follow-ups
            due_items = await asyncio.to_thread(self.engine.memory.get_due_followups, now_iso, 3)
            for item in due_items:
                uid = int(item["user_id"])
                if not self.engine.is_admin(uid):
                    continue
                res = await asyncio.to_thread(
                    self.engine.generate_proactive_message,
                    uid,
                    "follow_up",
                    str(item["event_text"]),
                    voice_mode,
                )
                if res:
                    try:
                        await self._deliver(uid, res)
                        await asyncio.to_thread(self.engine.memory.mark_episodic_done, int(item["id"]))
                        sent_count += 1
                    except Exception as err:
                        logger.warning("Proactive follow-up send failed for %s: %s", uid, err)

            # 2. Owner check-in after >= 6 hours of silence (only during 08:30-23:30)
            local_minutes = local_dt.hour * 60 + local_dt.minute
            if 8 * 60 + 30 <= local_minutes <= 23 * 60 + 30 and sent_count == 0:
                candidates: list[dict[str, Any]] = await asyncio.to_thread(
                    self.engine.memory.get_proactive_candidates
                )
                for row in candidates:
                    uid = int(row["user_id"])
                    if not self.engine.is_primary_owner(uid):
                        continue
                    last_user_raw = row.get("last_user_msg_at")
                    if not last_user_raw:
                        continue
                    try:
                        last_user_dt = datetime.fromisoformat(str(last_user_raw))
                    except ValueError:
                        continue
                    if (now_utc - last_user_dt).total_seconds() < 6 * 3600:
                        continue

                    res = await asyncio.to_thread(
                        self.engine.generate_proactive_message,
                        uid,
                        "miss_you",
                        "",
                        voice_mode,
                    )
                    if res:
                        try:
                            await self._deliver(uid, res)
                            sent_count += 1
                        except Exception as err:
                            logger.warning("Proactive check-in send failed for %s: %s", uid, err)
            return sent_count

    async def run_loop(self, interval_seconds: int = 300) -> None:
        """Background 30s reminder loop + periodic proactive check loop."""
        tick_seconds = 30
        proactive_every_ticks = max(1, interval_seconds // tick_seconds)
        ticks = 0
        try:
            await self.check_reminders_once()
        except Exception as err:
            logger.warning("Startup reminder/news check error: %s", err)
        while True:
            await asyncio.sleep(tick_seconds)
            ticks += 1
            try:
                if ticks % proactive_every_ticks == 0:
                    await self.check_and_send_once()
                else:
                    await self.check_reminders_once()
            except Exception as err:
                logger.warning("Proactive loop error: %s", err)
