"""Telegram bot entrypoint: Webhook/Polling, Debounce, Continuous ChatAction, 3-Layer Memory, Proactive AI."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import sys
import time
from contextlib import suppress
from typing import Any

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction, ChatType
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    ChatMemberUpdated,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ReactionTypeEmoji,
)
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiohttp import web

from ai_engine import JishukaEngine
from ai_engine.dashboard import get_dashboard_token, register_dashboard_routes
from ai_engine.engine import ReplyResult, is_asking_about_sent_media
from ai_engine.knowledge import MOODS
from ai_engine.proactive import ProactiveEngine
from ai_engine.sticker_ai import STICKER_TAG_LABELS, classify_sticker_emoji
from ai_engine.tts import (
    GEMINI_VOICES,
    KOTIB_VOICES,
    ElevenLabsTTS,
    FishAudioTTS,
    GeminiTTS,
    KotibTTS,
    make_voice_cache_key,
)
from config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("jishuka-bot")


def _build_mood_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text=str(info["label"]), callback_data=f"mood:{key}")]
        for key, info in MOODS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


STICKER_PRESET_TAGS: list[tuple[str, str]] = [
    (tag, label) for tag, label in STICKER_TAG_LABELS.items()
]


def _build_admin_keyboard(voice_on: bool) -> InlineKeyboardMarkup:
    voice_label = "🎙️ Ovoz: ON" if voice_on else "🔇 Ovoz: OFF"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="📊 Statistika", callback_data="admin:stats"),
                InlineKeyboardButton(text="👥 Adminlar", callback_data="admin:admins"),
            ],
            [
                InlineKeyboardButton(text="🤖 AI rejimi", callback_data="admin:ai_mode"),
                InlineKeyboardButton(text=voice_label, callback_data="admin:toggle_voice"),
            ],
            [
                InlineKeyboardButton(text="🎭 Stikerlar", callback_data="admin:stickers"),
                InlineKeyboardButton(text="📢 Kanallar", callback_data="admin:channels"),
            ],
            [
                InlineKeyboardButton(text="❓ Tushunilmaganlar", callback_data="admin:unknowns"),
                InlineKeyboardButton(text="📢 E'lon yuborish", callback_data="admin:broadcast_help"),
            ],
            [
                InlineKeyboardButton(text="🔄 Yangilash", callback_data="admin:refresh"),
            ],
        ]
    )


def _build_ai_mode_menu(engine: JishukaEngine) -> tuple[str, InlineKeyboardMarkup]:
    current = engine.get_ai_provider()
    g_status = f"Tayyor ({engine.gemini.model})" if engine.gemini else "Kalit yo'q"
    z_status = f"Tayyor ({engine.zanslab.model})" if engine.zanslab else "Kalit yo'q"
    options = [
        ("auto", "⚡️ Auto (Gemini → Zanslab)"),
        ("gemini", "💎 Gemini"),
        ("zanslab", "🧠 Zanslab (DeepSeek)"),
        ("local", "🧩 Lokal NLP"),
    ]
    rows: list[list[InlineKeyboardButton]] = []
    for key, label in options:
        mark = "✅ " if current == key else ""
        rows.append([InlineKeyboardButton(text=f"{mark}{label}", callback_data=f"admin:set_ai:{key}")])
    rows.append([InlineKeyboardButton(text="◀️ Orqaga", callback_data="admin:stats")])
    text = (
        "🤖 AI Rejimini Tanlash\n\n"
        f"• Hozirgi rejim: {current} ({engine.get_ai_mode_label()})\n"
        f"• Gemini: {g_status}\n"
        f"• Zanslab: {z_status}\n\n"
        "Kerakli AI provayderni tanlang (video/ovoz va qidiruv kerak bo'lsa Gemini zaxira sifatida ishlaydi):"
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def _build_channels_menu(engine: JishukaEngine) -> tuple[str, InlineKeyboardMarkup]:
    channels = engine.list_managed_channels()
    lines: list[str] = []
    rows: list[list[InlineKeyboardButton]] = []
    for ch in channels:
        cid = int(ch["chat_id"])
        ctype = str(ch.get("chat_type") or "channel")
        icon = "📢" if ctype == "channel" else "👥"
        title = str(ch.get("title") or cid)
        uname = f" (@{ch['username']})" if ch.get("username") else ""
        c_on = int(ch.get("auto_comment", 1)) == 1
        n_on = int(ch.get("news_enabled", 1)) == 1
        if ctype == "channel":
            lines.append(
                f"{icon} **{title}**{uname} (`{cid}`)\n"
                f"   • Kament: {'✅' if c_on else '❌'} | 23:59 AI yangilik: {'✅' if n_on else '❌'}"
            )
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"💬 {title[:12]}: {'ON' if c_on else 'OFF'}",
                        callback_data=f"admin:ch_toggle_comment:{cid}",
                    ),
                    InlineKeyboardButton(
                        text=f"📰 {title[:12]}: {'ON' if n_on else 'OFF'}",
                        callback_data=f"admin:ch_toggle_news:{cid}",
                    ),
                ]
            )
        else:
            lines.append(f"{icon} **{title}**{uname} (`{cid}`)")

    body = "\n".join(lines) if lines else "_Hozircha ulangan kanal yoki guruh yo'q._"
    text = (
        "📢 **Admin Kanallar & Guruhlar Boshqaruvi**\n\n"
        f"{body}\n\n"
        "• Botni o'zingizning kanalingizga (admin qilib) va bog'langan kommentariya guruhiga qo'shing.\n"
        "• Avvalroq qo'shilgan kanalni ulash uchun: `/setchannel @kanal_nomi` (yoki kanal postiga reply qilib `/setchannel`).\n"
        "• O'chirish: `/delchannel CHAT_ID`"
    )
    rows.append([InlineKeyboardButton(text="📰 Hozir AI yangilik tashlash", callback_data="admin:send_ainews")])
    rows.append([InlineKeyboardButton(text="◀️ Orqaga", callback_data="admin:stats")])
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def _pack_short_id(set_name: str) -> str:
    return hashlib.sha1(set_name.encode("utf-8")).hexdigest()[:12]


def _build_stickers_menu(engine: JishukaEngine) -> tuple[str, InlineKeyboardMarkup]:
    tags_map = engine.list_sticker_tags()
    packs = engine.list_sticker_packs()
    if tags_map:
        saved_lines = ", ".join(f"`{t}` ({c})" for t, c in tags_map.items())
    else:
        saved_lines = "_Hozircha saqlangan stiker yo'q_"
    pack_line = f"\n• Saqlangan to'plamlar: **{len(packs)}** ta" if packs else ""
    text = (
        "🎭 **Jishuka Stiker va GIF Boshqaruvi**\n\n"
        f"• Saqlangan teglar: {saved_lines}{pack_line}\n\n"
        "Shunchaki stiker tashlasangiz — uning butun to‘plamini avtomatik qo‘shib, har birini rasmi bo‘yicha teglaydi!\n"
        "• To‘plamni o‘chirish: **🗑 O‘chirish** tugmasi yoki stikerga reply qilib `/delpack`\n"
        "• Bitta stiker/GIF o‘chirish: reply qilib `/delsticker`"
    )
    rows: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text="🤖 Aqlli qo'shish (Stiker to'plam / GIF)", callback_data="admin:st_add:__auto__")]
    ]
    current_row: list[InlineKeyboardButton] = []
    for tag, label in STICKER_PRESET_TAGS:
        cnt = tags_map.get(tag, 0)
        btn_text = f"{label} ({cnt})" if cnt else label
        current_row.append(InlineKeyboardButton(text=btn_text, callback_data=f"admin:st_add:{tag}"))
        if len(current_row) == 2:
            rows.append(current_row)
            current_row = []
    if current_row:
        rows.append(current_row)
    rows.append(
        [
            InlineKeyboardButton(text="🗑 O'chirish / Tozalash", callback_data="admin:st_clear_menu"),
            InlineKeyboardButton(text="◀️ Orqaga", callback_data="admin:stats"),
        ]
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def _is_group_chat(message: Message) -> bool:
    return message.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP}


def _should_reply_in_group(
    message: Message,
    bot_id: int,
    bot_username: str,
    is_managed_group: bool = False,
    is_active_thread: bool = False,
) -> bool:
    if not _is_group_chat(message):
        return True
    if (
        message.reply_to_message
        and message.reply_to_message.from_user
        and message.reply_to_message.from_user.id == bot_id
    ):
        return True
    content = (message.text or message.caption or "").lower()
    if "jishuka" in content or "жишука" in content:
        return True
    if bot_username and f"@{bot_username}" in content:
        return True
    has_media = any(
        getattr(message, attr, None) is not None
        for attr in ("photo", "video", "video_note", "animation", "voice", "audio", "sticker")
    )
    if has_media and (
        is_managed_group
        or is_active_thread
        or (message.reply_to_message is not None and bool(message.reply_to_message.is_automatic_forward))
    ):
        return True
    if (
        is_active_thread
        and message.reply_to_message is not None
        and bool(message.reply_to_message.is_automatic_forward)
    ):
        return True
    return False


_MAX_MEDIA_BYTES = 20 * 1024 * 1024
_ALLOWED_VIDEO_MIMES = {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "image/gif"}
_TEXT_DOC_EXTS = (".py", ".js", ".ts", ".json", ".txt", ".md", ".csv", ".html", ".css", ".sql", ".xml")


async def _download_tg_bytes(bot: Bot, file_obj: Any, label: str) -> bytes | None:
    try:
        buf = io.BytesIO()
        await bot.download(file_obj, destination=buf)
        raw = buf.getvalue()
        return raw if raw else None
    except Exception as err:
        logger.warning("%s download failed: %s", label, err)
        return None


async def _extract_message_media(bot: Bot, message: Message) -> tuple[bytes | None, str | None, str, str]:
    """Download supported Telegram media (photo, GIF, video, video_note, voice, audio, sticker, doc)."""
    if message.photo:
        raw = await _download_tg_bytes(bot, message.photo[-1], "Photo")
        return (raw, "image/jpeg" if raw else None, "photo", "")

    if message.animation is not None:
        anim = message.animation
        if (anim.file_size or 0) > _MAX_MEDIA_BYTES:
            return (None, None, "gif", "too_large")
        mime = str(getattr(anim, "mime_type", "") or "").lower().strip()
        media_mime = mime if mime in _ALLOWED_VIDEO_MIMES else "video/mp4"
        raw = await _download_tg_bytes(bot, anim, "GIF")
        return (raw, media_mime if raw else None, "gif", "")

    if message.video is not None or message.video_note is not None:
        is_note = message.video_note is not None
        vobj = message.video_note if is_note else message.video
        kind = "video_note" if is_note else "video"
        assert vobj is not None
        if (vobj.file_size or 0) > _MAX_MEDIA_BYTES:
            return (None, None, kind, "too_large")
        mime = str(getattr(vobj, "mime_type", "") or "").lower().strip()
        media_mime = mime if mime in _ALLOWED_VIDEO_MIMES else "video/mp4"
        raw = await _download_tg_bytes(bot, vobj, kind)
        return (raw, media_mime if raw else None, kind, "")

    if message.voice is not None:
        if (message.voice.file_size or 0) > _MAX_MEDIA_BYTES:
            return (None, None, "voice", "too_large")
        raw = await _download_tg_bytes(bot, message.voice, "Voice")
        return (raw, "audio/ogg" if raw else None, "voice", "")

    if message.audio is not None:
        aud = message.audio
        if (aud.file_size or 0) > _MAX_MEDIA_BYTES:
            return (None, None, "audio", "too_large")
        mime = str(getattr(aud, "mime_type", "") or "").lower().strip()
        media_mime = mime if mime.startswith("audio/") else "audio/mpeg"
        meta = " — ".join(p for p in (getattr(aud, "performer", "") or "", getattr(aud, "title", "") or "") if p)
        raw = await _download_tg_bytes(bot, aud, "Audio")
        return (raw, media_mime if raw else None, "audio", meta)

    if message.sticker is not None:
        st = message.sticker
        emoji = st.emoji or "😊"
        set_name = st.set_name or ""
        extra = f"emoji: {emoji}" + (f", to'plam: {set_name}" if set_name else "")
        if st.is_video and (st.file_size or 0) <= 4 * 1024 * 1024:
            raw = await _download_tg_bytes(bot, st, "Video sticker")
            if raw:
                return (raw, "video/webm", "sticker", extra)
        if not st.is_animated and not st.is_video:
            raw = await _download_tg_bytes(bot, st, "Static sticker")
            if raw:
                return (raw, "image/webp", "sticker", extra)
        thumb = getattr(st, "thumbnail", None) or getattr(st, "thumb", None)
        if thumb is not None:
            raw = await _download_tg_bytes(bot, thumb, "Sticker thumbnail")
            if raw:
                return (raw, "image/jpeg", "sticker", extra)
        return (None, None, "sticker", extra)

    if message.document is not None:
        doc = message.document
        fname = (doc.file_name or "fayl").strip()
        mime = (doc.mime_type or "").lower()
        fsize = doc.file_size or 0
        is_pdf = mime == "application/pdf" or fname.lower().endswith(".pdf")
        is_text_file = mime.startswith("text/") or fname.lower().endswith(_TEXT_DOC_EXTS)
        if is_pdf and fsize <= 10 * 1024 * 1024:
            raw = await _download_tg_bytes(bot, doc, "PDF")
            return (raw, "application/pdf" if raw else None, "pdf", fname)
        if is_text_file and fsize <= 2 * 1024 * 1024:
            raw = await _download_tg_bytes(bot, doc, "Text doc")
            decoded = raw.decode("utf-8", errors="ignore")[:4000] if raw else ""
            extra = f"Fayl: {fname}\n{decoded}".strip() if decoded else fname
            return (None, None, "document", extra)

    return (None, None, "", "")


_GROUP_ANONYMOUS_BOT_ID = 1087968824


def _sniff_media_mime(raw: bytes, fallback_kind: str = "sticker") -> str | None:
    """Detect Telegram sticker/GIF MIME type from raw magic bytes (returns None for gzipped .tgs)."""
    if not raw:
        return None
    if raw.startswith(b"\x1f\x8b"):
        return None  # Animated .tgs Lottie JSON cannot be passed directly to Vision
    if raw.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        return "video/mp4"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"RIFF") and len(raw) >= 12 and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG"):
        return "image/png"
    return "video/mp4" if fallback_kind in {"gif", "animation"} else "image/webp"


def _extract_reply_context(
    message: Message,
    bot_id: int,
    sticker_lookup: Any = None,
) -> str:
    """Summarize the message being replied to so the LLM keeps exact conversational context."""
    rep = message.reply_to_message
    if rep is None:
        return ""
    is_bot_msg = bool(rep.from_user and rep.from_user.id == bot_id)
    if getattr(rep, "is_automatic_forward", False) and rep.sender_chat:
        who = f"Kanal posti ({rep.sender_chat.title or 'kanal'})"
    elif is_bot_msg:
        who = "SEN O'ZING (Jishuka)"
    elif rep.from_user:
        who = rep.from_user.first_name or "Foydalanuvchi"
    elif rep.sender_chat:
        who = rep.sender_chat.title or "Chat"
    else:
        who = "Xabar"

    body = (rep.text or rep.caption or "").strip()
    media_label = ""
    if rep.photo:
        media_label = "[Rasm]"
    elif rep.animation or rep.sticker:
        is_anim = rep.animation is not None
        kind_uz = "GIF" if is_anim else "stiker"
        emoji = (rep.sticker.emoji or "") if rep.sticker else ""
        meta = sticker_lookup(message.chat.id, rep) if sticker_lookup else None
        if meta and (meta.get("is_self_sent") or is_bot_msg):
            parts = [f"kayfiyat: {meta['tag']}"] if meta.get("tag") else []
            if meta.get("description"):
                parts.append(f"ichida: {meta['description']}")
            detail = f" ({', '.join(parts)})" if parts else ""
            emo_part = f" {emoji}" if emoji else ""
            return f"SEN O'ZING (Jishuka) yuborgan {kind_uz}{emo_part}{detail}"
        if meta and meta.get("description"):
            emo_part = f" {emoji}" if emoji else ""
            media_label = f"[{kind_uz.capitalize()}{emo_part} | ichida: {meta['description']}]"
        else:
            media_label = f"[{kind_uz.capitalize()} {emoji}]".strip()
    elif rep.video_note:
        media_label = "[Video xabar]"
    elif rep.video:
        media_label = "[Video]"
    elif rep.voice:
        media_label = "[Ovozli xabar]"
    elif rep.audio:
        media_label = "[Audio]"
    elif rep.document:
        media_label = f"[Fayl: {rep.document.file_name or 'hujjat'}]"

    combined = f"{media_label} {body}".strip()
    if not combined:
        return ""
    return f"{who}: {combined[:380]}"


def _resolve_effective_user(message: Message, engine: JishukaEngine) -> tuple[int, str]:
    """Map GroupAnonymousBot (1087968824) in a managed group back to the owner who added it."""
    if message.from_user and message.from_user.id == _GROUP_ANONYMOUS_BOT_ID and message.sender_chat:
        ch = engine.get_managed_channel(message.sender_chat.id)
        if ch and ch.get("added_by"):
            owner_id = int(ch["added_by"])
            fallback_name = message.sender_chat.title or "Admin"
            prof = engine.memory.get_or_create_user(owner_id, fallback_name)
            display = str(prof.get("custom_name") or prof.get("tg_name") or fallback_name)
            return owner_id, display
    if message.from_user:
        return message.from_user.id, (message.from_user.first_name or "Do'stim")
    return 0, "Admin"


async def _check_access(message: Message, engine: JishukaEngine) -> bool:
    """Enforce admin-only access, including anonymous admins in their own managed groups/channels."""
    if not message.from_user:
        return False
    if (
        message.from_user.id == _GROUP_ANONYMOUS_BOT_ID
        and message.sender_chat is not None
        and await asyncio.to_thread(engine.is_managed_channel, message.sender_chat.id, False)
    ):
        return True
    is_adm = await asyncio.to_thread(engine.is_admin, message.from_user.id)
    if is_adm:
        return True
    if not _is_group_chat(message):
        await message.answer("🔒 Kechirasiz, bu bot faqat adminlar uchun ishlaydi.")
    return False


def _is_voice_enabled(engine: JishukaEngine, has_tts: bool) -> bool:
    if not has_tts:
        return False
    return engine.get_setting("voice_enabled", "on") == "on"


def _format_stats_text(engine: JishukaEngine, has_tts: bool, default_provider: str, default_voice_mode: str) -> str:
    stats = engine.get_stats()
    mode = engine.get_ai_provider()
    label = engine.get_ai_mode_label()
    if mode in {"auto", "gemini"} and engine.gemini:
        kp = engine.gemini.key_pool_stats()
        ai_mode = f"{label} [rejim: {mode}, Keys: {kp['healthy']}/{kp['total']}]"
    else:
        ai_mode = f"{label} [rejim: {mode}]"
    provider = engine.get_setting("tts_provider", default_provider)
    provider_labels = {
        "gemini": "Gemini TTS",
        "elevenlabs": "ElevenLabs v4",
        "kotib": "Kotib AI (Laylo)",
        "fish": "Fish Audio S1",
    }
    provider_label = provider_labels.get(provider, provider)
    voice_mode = engine.get_setting("voice_mode", default_voice_mode)
    voice_state = f"Yoqilgan ({provider_label}, rejim: {voice_mode})" if _is_voice_enabled(engine, has_tts) else "O'chirilgan"
    return (
        "📊 **Jishuka Bot Statistikasi:**\n\n"
        f"• Jami foydalanuvchilar: **{stats['total_users']}**\n"
        f"• Jami xabarlar: **{stats['total_messages']}**\n"
        f"• Oxirgi 24 soatdagi xabarlar: **{stats['messages_24h']}**\n"
        f"• `/teach` orqali o‘rgatilganlar: **{stats['total_learned']}**\n"
        f"• Ma'lumotlar bazasi: **{stats['db_backend']}**\n"
        f"• AI rejimi: **{ai_mode}**\n"
        f"• Ovozli javob: **{voice_state}**"
    )


def _format_admins_text(engine: JishukaEngine) -> str:
    admins = engine.list_admins()
    root_lines = (
        "\n".join(
            f"  • `{uid}` ({'Asosiy egasi / 1-admin' if engine.is_primary_owner(uid) else 'Qo‘shimcha admin'})"
            for uid in admins["root"]
        )
        or "  (yo'q)"
    )
    added_lines = "\n".join(f"  • `{uid}`" for uid in admins["added"]) or "  (qo'shilgan adminlar yo'q)"
    return (
        "👥 **Adminlar ro'yxati:**\n\n"
        f"👑 **Asosiy adminlar (ADMIN_IDS):**\n{root_lines}\n\n"
        f"🛡 **Qo'shilgan adminlar:**\n{added_lines}\n\n"
        "Qo'shish: `/addadmin ID`\nO'chirish: `/deladmin ID`"
    )


async def _keep_chat_action(bot: Bot, chat_id: int, action: ChatAction, stop_event: asyncio.Event) -> None:
    """Continuously refresh Telegram chat action every 4s until stop_event is set."""
    while not stop_event.is_set():
        with suppress(Exception):
            await bot.send_chat_action(chat_id=chat_id, action=action)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=4.0)
        except asyncio.TimeoutError:
            continue


async def main() -> None:
    cfg = load_config()
    if not cfg.bot_token or cfg.bot_token == "your_telegram_bot_token_here":
        print(
            "XATOLIK: BOT_TOKEN topilmadi yoki hali o'zgartirilmagan!\n"
            ".env faylini yarating (namuna: .env.example) va @BotFather dan olingan tokenni kiriting.",
            file=sys.stderr,
        )
        sys.exit(1)

    engine = JishukaEngine(
        cfg.db_path,
        gemini_api_key=cfg.gemini_api_key,
        gemini_model=cfg.gemini_model,
        database_url=cfg.database_url,
        owner_ids=cfg.admin_ids,
        timezone=cfg.timezone,
        gemini_api_keys=cfg.gemini_api_keys,
        zanslab_api_key=cfg.zanslab_api_key,
        zanslab_base_url=cfg.zanslab_base_url,
        zanslab_model=cfg.zanslab_model,
        default_ai_provider=cfg.ai_provider,
        primary_owner_id=cfg.primary_owner_id,
    )
    tts_keys = cfg.gemini_api_keys or ([cfg.gemini_api_key] if cfg.gemini_api_key else [])
    gemini_tts = GeminiTTS(tts_keys, cfg.gemini_tts_voice) if tts_keys else None
    eleven_tts = (
        ElevenLabsTTS(cfg.elevenlabs_api_key, cfg.elevenlabs_voice_id, cfg.elevenlabs_model)
        if cfg.elevenlabs_api_key
        else None
    )
    kotib_tts = KotibTTS(cfg.kotib_api_key, cfg.kotib_voice) if cfg.kotib_api_key else None
    fish_tts = FishAudioTTS(cfg.fish_api_key, cfg.fish_voice_id) if cfg.fish_api_key else None
    has_tts = any(p is not None for p in (gemini_tts, eleven_tts, kotib_tts, fish_tts))
    gemini_voice_names = {name.lower(): name for name, _ in GEMINI_VOICES}
    kotib_voice_names = {name.lower(): name for name, _ in KOTIB_VOICES}

    bot = Bot(token=cfg.bot_token)
    dp = Dispatcher()
    proactive = ProactiveEngine(
        engine, bot, gemini_tts, eleven_tts, cfg, kotib_tts=kotib_tts, fish_tts=fish_tts
    )

    bot_me = await bot.get_me()
    bot_id = bot_me.id
    bot_username = (bot_me.username or "").lower()
    logger.info("Bot authenticated as @%s (id=%s)", bot_username, bot_id)

    # Per-(chat_id, user_id) 2.0s debounce state for rapid multi-line text messages
    debounce_buffers: dict[tuple[int, int], list[Message]] = {}
    debounce_tasks: dict[tuple[int, int], asyncio.Task[Any]] = {}
    pending_sticker_tag: dict[int, str] = {}
    last_reaction_by_chat: dict[int, str] = {}
    sticker_cooldown_by_chat: dict[int, int] = {}
    turns_since_sticker_by_chat: dict[int, int] = {}
    last_voice_sent_by_chat: dict[int, bool] = {}
    sent_stickers_by_msg: dict[tuple[int, int], dict[str, Any]] = {}
    last_sent_sticker_by_chat: dict[int, dict[str, Any]] = {}
    recent_bot_active_threads: dict[tuple[int, int], float] = {}
    _ACTIVE_THREAD_TTL = 300.0

    def _lookup_sticker_meta(chat_id: int, rep: Message) -> dict[str, Any] | None:
        cached = sent_stickers_by_msg.get((chat_id, rep.message_id))
        if cached:
            return dict(cached)
        fid = ""
        mtype = "sticker"
        if rep.sticker:
            fid = rep.sticker.file_id
            mtype = "sticker"
        elif rep.animation:
            fid = rep.animation.file_id
            mtype = "animation"
        if not fid:
            return None
        row = engine.get_sticker_by_file_id(fid)
        is_self = bool(rep.from_user and rep.from_user.id == bot_id)
        if row:
            return {**row, "is_self_sent": is_self}
        if is_self:
            return {"file_id": fid, "media_type": mtype, "tag": "", "description": "", "is_self_sent": True}
        return None

    def _thread_key(message: Message) -> tuple[int, int]:
        tid = getattr(message, "message_thread_id", None) or 0
        if not tid and message.reply_to_message and getattr(message.reply_to_message, "is_automatic_forward", False):
            tid = message.reply_to_message.message_id
        elif not tid and getattr(message, "is_automatic_forward", False):
            tid = message.message_id
        return (message.chat.id, int(tid))

    def _mark_bot_active(message: Message) -> None:
        if _is_group_chat(message):
            recent_bot_active_threads[_thread_key(message)] = time.monotonic()

    def _is_thread_active(message: Message) -> bool:
        if not _is_group_chat(message):
            return False
        ts = recent_bot_active_threads.get(_thread_key(message))
        if ts is None:
            return False
        if time.monotonic() - ts > _ACTIVE_THREAD_TTL:
            recent_bot_active_threads.pop(_thread_key(message), None)
            return False
        return True

    async def _should_reply_group_msg(message: Message) -> bool:
        if not _is_group_chat(message):
            return True
        is_managed = await asyncio.to_thread(engine.is_managed_channel, message.chat.id, False)
        return _should_reply_in_group(
            message,
            bot_id,
            bot_username,
            is_managed_group=is_managed,
            is_active_thread=_is_thread_active(message),
        )

    async def _send_text_bubbles(message: Message, result: ReplyResult, is_group: bool) -> None:
        bubbles = result.bubbles or [result.text]
        first = bubbles[0]
        await message.reply(first) if is_group else await message.answer(first)
        if len(bubbles) > 1:
            with suppress(Exception):
                await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
            await asyncio.sleep(0.9)
            await message.reply(bubbles[1]) if is_group else await message.answer(bubbles[1])

    async def _synthesize_voice(result: ReplyResult, provider: str) -> tuple[bytes | None, str, str]:
        g_voice = engine.get_setting("gemini_voice", "") or cfg.gemini_tts_voice
        e_voice = engine.get_setting("voice_id", "") or cfg.elevenlabs_voice_id
        k_voice = engine.get_setting("kotib_voice", "") or cfg.kotib_voice
        f_voice = engine.get_setting("fish_voice_id", "") or cfg.fish_voice_id
        voice_by_prov = {
            "kotib": k_voice,
            "fish": f_voice,
            "elevenlabs": e_voice,
            "gemini": g_voice,
        }

        order = [provider] + [p for p in ("kotib", "fish", "elevenlabs", "gemini") if p != provider]
        for prov in order:
            audio: bytes | None = None
            if prov == "kotib" and kotib_tts is not None:
                audio = await asyncio.to_thread(
                    kotib_tts.synthesize, result.voice_script, k_voice, result.mood
                )
            elif prov == "fish" and fish_tts is not None:
                audio = await asyncio.to_thread(
                    fish_tts.synthesize, result.voice_script, f_voice, result.mood
                )
            elif prov == "elevenlabs" and eleven_tts is not None:
                audio = await asyncio.to_thread(
                    eleven_tts.synthesize, result.voice_script, e_voice, result.mood
                )
            elif prov == "gemini" and gemini_tts is not None:
                audio = await asyncio.to_thread(
                    gemini_tts.synthesize,
                    result.voice_script,
                    g_voice,
                    result.mood,
                    result.is_owner,
                    result.user_name,
                    result.energy_note,
                    result.tension,
                )
            if audio:
                return audio, prov, voice_by_prov.get(prov, e_voice)
        return None, "", ""

    async def _send_jishuka_reply(
        message: Message,
        result: ReplyResult,
        is_group: bool,
        eff_user_id: int | None = None,
        allow_bg_memory: bool = True,
    ) -> None:
        chat_id = message.chat.id
        if result.reaction:
            if result.reaction == last_reaction_by_chat.get(chat_id):
                last_reaction_by_chat.pop(chat_id, None)
            else:
                with suppress(Exception):
                    await bot.set_message_reaction(
                        chat_id=chat_id,
                        message_id=message.message_id,
                        reaction=[ReactionTypeEmoji(emoji=result.reaction)],
                    )
                last_reaction_by_chat[chat_id] = result.reaction
        else:
            last_reaction_by_chat.pop(chat_id, None)

        sent_voice_ok = False
        voice_on = _is_voice_enabled(engine, has_tts)
        if voice_on and result.send_voice:
            provider = engine.get_setting("tts_provider", cfg.tts_provider)
            g_voice = engine.get_setting("gemini_voice", "") or cfg.gemini_tts_voice
            e_voice = engine.get_setting("voice_id", "") or cfg.elevenlabs_voice_id
            k_voice = engine.get_setting("kotib_voice", "") or cfg.kotib_voice
            f_voice = engine.get_setting("fish_voice_id", "") or cfg.fish_voice_id
            voice_by_prov = {
                "elevenlabs": e_voice,
                "gemini": g_voice,
                "kotib": k_voice,
                "fish": f_voice,
            }
            active_voice = voice_by_prov.get(provider, e_voice)
            cache_key = make_voice_cache_key(provider, active_voice, result.mood, result.voice_script)

            cached_fid = await asyncio.to_thread(engine.get_cached_voice, cache_key)
            if cached_fid:
                try:
                    if is_group:
                        await message.reply_voice(cached_fid)
                    else:
                        await message.answer_voice(cached_fid)
                    sent_voice_ok = True
                except Exception as err:
                    logger.warning("Cached voice send failed (%s); regenerating", err)

            if not sent_voice_ok:
                stop_action = asyncio.Event()
                action_task = asyncio.create_task(
                    _keep_chat_action(bot, message.chat.id, ChatAction.RECORD_VOICE, stop_action)
                )
                audio_bytes: bytes | None = None
                used_prov = provider
                used_voice = active_voice
                try:
                    audio_bytes, used_prov, used_voice = await _synthesize_voice(result, provider)
                finally:
                    stop_action.set()
                    with suppress(Exception):
                        await action_task

                if audio_bytes:
                    voice_file = BufferedInputFile(audio_bytes, filename="jishuka.ogg")
                    save_cache_key = make_voice_cache_key(
                        used_prov or provider,
                        used_voice or active_voice,
                        result.mood,
                        result.voice_script,
                    )
                    try:
                        sent_msg = (
                            await message.reply_voice(voice_file)
                            if is_group
                            else await message.answer_voice(voice_file)
                        )
                        sent_voice_ok = True
                        if sent_msg.voice and sent_msg.voice.file_id:
                            asyncio.create_task(
                                asyncio.to_thread(
                                    engine.set_cached_voice, save_cache_key, sent_msg.voice.file_id
                                )
                            )
                    except Exception as err:
                        logger.warning("answer_voice failed (%s); falling back to text", err)

        if not sent_voice_ok:
            await _send_text_bubbles(message, result, is_group)

        last_voice_sent_by_chat[chat_id] = sent_voice_ok
        bg_uid = eff_user_id or (message.from_user.id if message.from_user else None)
        sent_sticker_now = False
        st_cool = sticker_cooldown_by_chat.get(chat_id, 0)
        can_send_sticker = bool(result.sticker_tag) and (result.user_asked_sticker or st_cool == 0)
        if can_send_sticker and result.sticker_tag:
            sticker_item = await asyncio.to_thread(engine.get_random_sticker_item, result.sticker_tag)
            if sticker_item:
                mtype = str(sticker_item.get("media_type") or "sticker")
                try:
                    sent_st_msg: Message | None = None
                    if mtype == "animation":
                        sent_st_msg = (
                            await message.reply_animation(sticker_item["file_id"])
                            if is_group
                            else await message.answer_animation(sticker_item["file_id"])
                        )
                    else:
                        sent_st_msg = (
                            await message.reply_sticker(sticker_item["file_id"])
                            if is_group
                            else await message.answer_sticker(sticker_item["file_id"])
                        )
                    sent_sticker_now = True
                    st_desc = str(sticker_item.get("description") or "")
                    thumb_fid = ""
                    if sent_st_msg and sent_st_msg.sticker:
                        st_thumb = getattr(sent_st_msg.sticker, "thumbnail", None) or getattr(sent_st_msg.sticker, "thumb", None)
                        if st_thumb and getattr(st_thumb, "file_id", None):
                            thumb_fid = str(st_thumb.file_id)
                    sent_meta: dict[str, Any] = {
                        "file_id": str(sticker_item["file_id"]),
                        "thumb_file_id": thumb_fid,
                        "media_type": mtype,
                        "tag": str(result.sticker_tag),
                        "description": st_desc,
                        "is_self_sent": True,
                        "ts": time.monotonic(),
                        "message_id": sent_st_msg.message_id if sent_st_msg else 0,
                    }
                    last_sent_sticker_by_chat[chat_id] = sent_meta
                    if sent_st_msg and sent_st_msg.message_id:
                        sent_stickers_by_msg[(chat_id, sent_st_msg.message_id)] = sent_meta
                        if len(sent_stickers_by_msg) > 250:
                            oldest_key = next(iter(sent_stickers_by_msg))
                            sent_stickers_by_msg.pop(oldest_key, None)
                    if allow_bg_memory and bg_uid:
                        await asyncio.to_thread(
                            engine.record_sent_sticker,
                            bg_uid,
                            chat_id,
                            result.sticker_tag,
                            mtype,
                            st_desc,
                        )
                except Exception as err:
                    logger.warning(
                        "Sticker/GIF send failed (type=%s, tag=%s): %s",
                        mtype,
                        result.sticker_tag,
                        err,
                    )
        # Human pacing: explicit requests bypass cooldown; spontaneous sends only rest 1 reply (no spam, no robotic 3-turn lock)
        sticker_cooldown_by_chat[chat_id] = 1 if sent_sticker_now else max(0, st_cool - 1)
        turns_since_sticker_by_chat[chat_id] = 0 if sent_sticker_now else turns_since_sticker_by_chat.get(chat_id, 0) + 1
        _mark_bot_active(message)

        # Run deep memory extraction strictly AFTER reply delivery so TTS never competes for CPU/API
        should_refresh = result.should_refresh_memory or (
            result.message_count > 0 and result.message_count % 6 == 0
        )
        if allow_bg_memory and should_refresh and bg_uid:
            asyncio.create_task(
                asyncio.to_thread(engine.refresh_memory_background, bg_uid, message.chat.id)
            )

    async def _flush_debounced_text(key: tuple[int, int], delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        messages = debounce_buffers.pop(key, [])
        debounce_tasks.pop(key, None)
        if not messages:
            return
        last_msg = messages[-1]
        if not last_msg.from_user:
            return

        combined_text = "\n".join(m.text.strip() for m in messages if m.text).strip()
        if not combined_text:
            return

        eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, last_msg, engine)
        is_group = _is_group_chat(last_msg)
        voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
        reply_ctx = ""
        reply_media_bytes: bytes | None = None
        reply_media_mime: str | None = None
        reply_media_kind = ""
        reply_media_self_sent = False
        reply_media_file_id = ""
        asking_media = is_asking_about_sent_media(combined_text)

        replied_media_msg: Message | None = None
        for msg_item in reversed(messages):
            candidate = await asyncio.to_thread(
                _extract_reply_context, msg_item, bot_id, _lookup_sticker_meta
            )
            rep_item = msg_item.reply_to_message
            if rep_item is not None and (rep_item.sticker is not None or rep_item.animation is not None):
                replied_media_msg = rep_item
                if candidate:
                    reply_ctx = candidate
                break
            if candidate and not reply_ctx:
                reply_ctx = candidate

        if replied_media_msg is not None:
            rm_meta = await asyncio.to_thread(_lookup_sticker_meta, last_msg.chat.id, replied_media_msg)
            reply_media_self_sent = bool(
                (replied_media_msg.from_user and replied_media_msg.from_user.id == bot_id)
                or (rm_meta and rm_meta.get("is_self_sent"))
            )
            reply_media_kind = "gif" if replied_media_msg.animation is not None else "sticker"
            reply_media_file_id = (
                replied_media_msg.animation.file_id
                if replied_media_msg.animation is not None
                else (replied_media_msg.sticker.file_id if replied_media_msg.sticker is not None else "")
            )
            if not (rm_meta and rm_meta.get("description")) or asking_media:
                mb, mm, _, _ = await _extract_message_media(bot, replied_media_msg)
                if mb and mm:
                    reply_media_bytes = mb
                    reply_media_mime = mm
        elif asking_media:
            last_st = last_sent_sticker_by_chat.get(last_msg.chat.id)
            if (
                last_st
                and (time.monotonic() - float(last_st.get("ts") or 0.0)) <= 600.0
                and turns_since_sticker_by_chat.get(last_msg.chat.id, 99) <= 2
            ):
                reply_media_self_sent = True
                reply_media_kind = "gif" if last_st.get("media_type") == "animation" else "sticker"
                reply_media_file_id = str(last_st.get("file_id") or "")
                kind_uz = "GIF" if reply_media_kind == "gif" else "stiker"
                parts = [f"kayfiyat: {last_st['tag']}"] if last_st.get("tag") else []
                if last_st.get("description"):
                    parts.append(f"ichida: {last_st['description']}")
                detail = f" ({', '.join(parts)})" if parts else ""
                if not reply_ctx:
                    reply_ctx = f"SEN O'ZING (Jishuka) hozirgina yuborgan {kind_uz}{detail}"
                if reply_media_file_id:
                    raw_last = await _download_tg_bytes(bot, reply_media_file_id, "LastSentMedia")
                    sniffed = _sniff_media_mime(raw_last, reply_media_kind) if raw_last else None
                    if not sniffed and last_st.get("thumb_file_id"):
                        raw_last = await _download_tg_bytes(bot, str(last_st["thumb_file_id"]), "LastSentThumb")
                        sniffed = _sniff_media_mime(raw_last, "sticker") if raw_last else None
                    if raw_last and sniffed:
                        reply_media_bytes = raw_last
                        reply_media_mime = sniffed

        try:
            stop_typing = asyncio.Event()
            typing_task = asyncio.create_task(
                _keep_chat_action(bot, last_msg.chat.id, ChatAction.TYPING, stop_typing)
            )
            try:
                result = await asyncio.to_thread(
                    engine.reply_rich,
                    eff_uid,
                    tg_name,
                    combined_text,
                    last_msg.chat.id,
                    is_group,
                    voice_mode,
                    reply_ctx,
                    last_voice_sent_by_chat.get(last_msg.chat.id, False),
                    turns_since_sticker_by_chat.get(last_msg.chat.id, 0),
                    reply_media_bytes,
                    reply_media_mime,
                    reply_media_kind,
                    reply_media_self_sent,
                    reply_media_file_id,
                )
            finally:
                stop_typing.set()
                with suppress(Exception):
                    await typing_task

            if result.reply_media_note and reply_media_file_id:
                last_st = last_sent_sticker_by_chat.get(last_msg.chat.id)
                if last_st and last_st.get("file_id") == reply_media_file_id:
                    last_st["description"] = result.reply_media_note
                if replied_media_msg is not None:
                    cached_st = sent_stickers_by_msg.get((last_msg.chat.id, replied_media_msg.message_id))
                    if cached_st:
                        cached_st["description"] = result.reply_media_note

            await _send_jishuka_reply(last_msg, result, is_group, eff_user_id=eff_uid)
        except Exception:
            logger.exception("Unhandled error while replying to user %s", eff_uid)
            with suppress(Exception):
                await last_msg.answer("Voy, bir zum uzilish bo'ldi shekilli, yana bir yoz-chi 😅")

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        tg_name = message.from_user.first_name or "Azizim"
        profile = await asyncio.to_thread(engine.get_profile, message.from_user.id, tg_name)
        if profile["is_owner"]:
            await message.answer(
                f"Nihoyat keldingmi, {profile['name']}. Kutilganidan ozgina kechikding... lekin mayli ❤️\n"
                "Matn, rasm yoki ovoz yubor — hammasini ko'raman. Buyruqlar: /help",
            )
            return
        await message.answer(
            f"Salom, {profile['name']}. Men Jishukaman. Qolganini vaqt ko'rsatadi.\n"
            "Buyruqlar ro'yxati uchun /help yoz.",
        )

    @dp.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer(
            "🌸 **Jishuka Bot buyruqlari:**\n\n"
            "• `/start` — Suhbatni boshlash\n"
            "• `/profile` — Profiling, baza va ovoz holati\n"
            "• `/memories` — 3 qatlamli xotira (faktlar, xulosa, voqealar)\n"
            "• `/mood` — Jishuka kayfiyatini o'zgartirish\n"
            "• `/aimode auto|gemini|zanslab|local` — AI rejimini tanlash\n"
            "• `/voice` — Ovozli javoblarni yoqish/o'chirish\n"
            "• `/voicemode auto|on|off` — Aqlli ovoz rejimi\n"
            "• `/voices` — Mavjud ovozlar ro'yxati\n"
            "• `/setvoice NOM_YOKI_ID` — Ovozni almashtirish\n"
            "• `/draw tavsif` (`/rasm`) — AI rasm chizish yoki tahrirlash\n"
            "• `/search so'z` (`/qidir`) — Xotiradan eski gaplarni topish\n"
            "• `/dashboard` — Web Admin Panel havolasi\n"
            "• `/proactive` — O'zi birinchi yozishini yoqish/o'chirish\n"
            "• `/admin` — Admin boshqaruv paneli\n"
            "• `/addadmin ID` / `/deladmin ID` / `/admins` — Adminlar\n"
            "• `/stats` — Statistika\n"
            "• `/teach savol | javob` — Yangi javob o'rgatish\n"
            "• `/unknowns` — Tushunilmagan xabarlar\n"
            "• `/broadcast matn` — Xabar tarqatish\n"
            "• `/reset` — Suhbat xotirasini tozalash",
            parse_mode="Markdown",
        )

    @dp.message(Command("profile"))
    async def cmd_profile(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        prof = await asyncio.to_thread(engine.get_profile, message.from_user.id, tg_name)
        facts: dict[str, str] = prof["facts"]
        facts_lines = "\n".join(f"  - {k}: {v}" for k, v in facts.items()) if facts else "  (hali saqlangan fakt yo'q)"
        rank_display = "Sevgilisi & Asosiy Admin ❤️" if prof["is_owner"] else "Admin 🛡"
        v_mode = engine.get_setting("voice_mode", cfg.voice_mode)
        voice_status = f"Yoqilgan ({v_mode}) 🎙️" if _is_voice_enabled(engine, has_tts) else "O'chirilgan 🔇"
        await message.answer(
            f"🌸 **Profiling:**\n"
            f"• Ism: {prof['name']}\n"
            f"• Maqom: {rank_display}\n"
            f"• Kayfiyat: {prof['mood_label']}\n"
            f"• AI rejimi: {prof['ai_mode']}\n"
            f"• Ovozli javob: {voice_status}\n"
            f"• Baza: {prof['db_backend']}\n"
            f"• Jami xabarlar: {prof['message_count']}\n"
            f"• Eslab qolingan faktlar:\n{facts_lines}",
            parse_mode="Markdown",
        )

    @dp.message(Command("memories"))
    async def cmd_memories(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        mem = await asyncio.to_thread(engine.get_memories_overview, message.from_user.id, tg_name)
        facts_str = "\n".join(f"  • {k}: {v}" for k, v in mem["facts"].items()) or "  (yo'q)"
        summary_str = mem["summary"] or "(hali yig'ilmagan — har 6 xabarda yangilanadi)"
        episodic_str = (
            "\n".join(f"  • {e['event_text']}" for e in mem["episodic"])
            if mem["episodic"]
            else "  (faol reja/voqea yo'q)"
        )
        await message.answer(
            "🧠 **3-Qatlamli Xotira:**\n\n"
            f"1️⃣ **Faktlar:**\n{facts_str}\n\n"
            f"2️⃣ **Suhbat xulosasi:**\n  {summary_str}\n\n"
            f"3️⃣ **Faol voqealar / rejalar:**\n{episodic_str}",
            parse_mode="Markdown",
        )

    @dp.message(Command("voicemode"))
    async def cmd_voicemode(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        arg = message.text.partition(" ")[2].strip().lower()
        if arg not in {"auto", "on", "off"}:
            curr = engine.get_setting("voice_mode", cfg.voice_mode)
            await message.answer(
                f"Hozirgi ovoz rejimi: **{curr}**\n"
                "O'zgartirish: `/voicemode auto`, `/voicemode on`, yoki `/voicemode off`\n"
                "• `auto` — qisqa gapda tez matn, hissiyotli/uzun/ovozli paytda voice\n"
                "• `on` — doim voice\n"
                "• `off` — faqat matn",
                parse_mode="Markdown",
            )
            return
        engine.set_setting("voice_mode", arg)
        await message.answer(f"✅ Ovoz rejimi o'zgartirildi: **{arg}**", parse_mode="Markdown")

    @dp.message(Command("proactive"))
    async def cmd_proactive(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        default_val = "on" if cfg.proactive_enabled else "off"
        currently_on = engine.get_setting("proactive_enabled", default_val) == "on"
        new_val = "off" if currently_on else "on"
        engine.set_setting("proactive_enabled", new_val)
        if new_val == "on":
            await message.answer("💌 O'zi birinchi bo'lib yozish (Proactive AI) **yoqildi**!", parse_mode="Markdown")
        else:
            await message.answer("🔕 O'zi birinchi bo'lib yozish **o'chirildi**.", parse_mode="Markdown")

    @dp.message(Command("mood"))
    async def cmd_mood(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer("Qaysi kayfiyatda gaplashaylik? Tanla:", reply_markup=_build_mood_keyboard())

    @dp.callback_query(F.data.startswith("mood:"))
    async def cb_mood(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        if not await asyncio.to_thread(engine.is_admin, callback.from_user.id):
            await callback.answer("Ruxsat yo'q!", show_alert=True)
            return
        mood_key = callback.data.split(":", 1)[1]
        tg_name = callback.from_user.first_name or "Do'stim"
        if await asyncio.to_thread(engine.set_mood, callback.from_user.id, mood_key, tg_name):
            label = MOODS[mood_key]["label"]
            await callback.answer("Kayfiyat yangilandi!")
            if callback.message:
                await callback.message.edit_text(f"Kelishdik. Endi kayfiyatim: **{label}**", parse_mode="Markdown")
        else:
            await callback.answer("Noma'lum kayfiyat.", show_alert=True)

    @dp.message(Command("voice"))
    async def cmd_voice(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        if not has_tts:
            await message.answer("TTS API kaliti (`GEMINI_API_KEY` yoki `ELEVENLABS_API_KEY`) hali sozlanmagan.")
            return
        currently_on = engine.get_setting("voice_enabled", "on") == "on"
        new_state = "off" if currently_on else "on"
        engine.set_setting("voice_enabled", new_state)
        if new_state == "on":
            await message.answer("🎙️ Ovozli javoblar **yoqildi**. Kerak paytda ovozimni eshitasan.", parse_mode="Markdown")
        else:
            await message.answer("🔇 Ovozli javoblar **o'chirildi** (faqat matn yuboraman).", parse_mode="Markdown")

    @dp.message(Command("voices"))
    async def cmd_voices(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        if not has_tts:
            await message.answer("TTS API kaliti sozlanmagan.")
            return
        provider = engine.get_setting("tts_provider", cfg.tts_provider)
        active_gemini = engine.get_setting("gemini_voice", "") or cfg.gemini_tts_voice
        active_eleven = engine.get_setting("voice_id", "") or cfg.elevenlabs_voice_id
        active_kotib = engine.get_setting("kotib_voice", "") or cfg.kotib_voice
        active_fish = engine.get_setting("fish_voice_id", "") or cfg.fish_voice_id

        sections: list[str] = []
        if kotib_tts is not None:
            k_lines = []
            for v in kotib_tts.list_voices():
                mark = "✅ " if provider == "kotib" and v["voice_id"] == active_kotib else "• "
                k_lines.append(f"{mark}**{v['name']}**\n  `kotib:{v['voice_id']}`")
            sections.append("🇺🇿 **Kotib AI ovozlari (100% o'zbekcha):**\n" + "\n".join(k_lines))

        if gemini_tts is not None:
            g_lines = []
            for v in gemini_tts.list_voices():
                mark = "✅ " if provider == "gemini" and v["voice_id"] == active_gemini else "• "
                g_lines.append(f"{mark}**{v['name']}**\n  `{v['voice_id']}`")
            sections.append("🎙️ **Gemini TTS ovozlari:**\n" + "\n".join(g_lines))

        if eleven_tts is not None:
            e_voices = await asyncio.to_thread(eleven_tts.list_voices, 10)
            if e_voices:
                e_lines = []
                for v in e_voices:
                    mark = "✅ " if provider == "elevenlabs" and v["voice_id"] == active_eleven else "• "
                    gender = f" ({v['gender']})" if v["gender"] else ""
                    e_lines.append(f"{mark}**{v['name']}**{gender}\n  `{v['voice_id']}`")
                sections.append("🎧 **ElevenLabs ovozlari:**\n" + "\n".join(e_lines))

        if fish_tts is not None:
            f_mark = "✅ " if provider == "fish" else "• "
            sections.append(
                f"🐟 **Fish Audio S1:**\n{f_mark}Faol Reference ID: `{active_fish or 'sozlanmagan'}` (`fish:ID`)"
            )

        await message.answer(
            "\n\n".join(sections) + "\n\nAlmashtirish: `/setvoice OVOZ_NOMI_YOKI_ID`",
            parse_mode="Markdown",
        )

    @dp.message(Command("setvoice"))
    async def cmd_setvoice(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        voice_arg = message.text.partition(" ")[2].strip()
        if not voice_arg or " " in voice_arg:
            await message.answer("Format: `/setvoice OVOZ_NOMI_YOKI_ID`\nAvval `/voices` orqali ko'ring.", parse_mode="Markdown")
            return
        lowered = voice_arg.lower()
        if lowered.startswith("kotib:") or lowered in kotib_voice_names:
            raw_k = voice_arg.split(":", 1)[1] if ":" in voice_arg else voice_arg
            canonical = kotib_voice_names.get(raw_k.lower(), raw_k)
            engine.set_setting("tts_provider", "kotib")
            engine.set_setting("kotib_voice", canonical)
            await message.answer(f"✅ Kotib AI ovozi tanlandi: **{canonical}** 🇺🇿", parse_mode="Markdown")
        elif lowered.startswith("fish:"):
            fid = voice_arg.split(":", 1)[1].strip()
            engine.set_setting("tts_provider", "fish")
            engine.set_setting("fish_voice_id", fid)
            await message.answer(f"✅ Fish Audio ovozi saqlandi: `{fid}` 🐟", parse_mode="Markdown")
        elif lowered in gemini_voice_names:
            canonical = gemini_voice_names[lowered]
            engine.set_setting("tts_provider", "gemini")
            engine.set_setting("gemini_voice", canonical)
            await message.answer(f"✅ Gemini TTS ovozi tanlandi: **{canonical}** 🎙️", parse_mode="Markdown")
        else:
            engine.set_setting("tts_provider", "elevenlabs")
            engine.set_setting("voice_id", voice_arg)
            await message.answer(f"✅ ElevenLabs ovozi saqlandi: `{voice_arg}` 🎧", parse_mode="Markdown")

    @dp.message(Command("addadmin"))
    async def cmd_addadmin(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        raw_id = message.text.partition(" ")[2].strip()
        if not raw_id.isdigit():
            await message.answer("Format: `/addadmin TELEGRAM_ID`\nMasalan: `/addadmin 123456789`", parse_mode="Markdown")
            return
        target_id = int(raw_id)
        await asyncio.to_thread(engine.add_admin, target_id, message.from_user.id)
        await message.answer(f"✅ Yangi admin qo'shildi: `{target_id}`", parse_mode="Markdown")

    @dp.message(Command("deladmin"))
    async def cmd_deladmin(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        raw_id = message.text.partition(" ")[2].strip()
        if not raw_id.isdigit():
            await message.answer("Format: `/deladmin TELEGRAM_ID`", parse_mode="Markdown")
            return
        target_id = int(raw_id)
        if engine.is_root_owner(target_id):
            await message.answer("👑 Asosiy adminni o'chirib bo'lmaydi!")
            return
        if await asyncio.to_thread(engine.remove_admin, target_id):
            await message.answer(f"🗑 Admin o'chirildi: `{target_id}`", parse_mode="Markdown")
        else:
            await message.answer(f"Bunday qo'shilgan admin topilmadi: `{target_id}`", parse_mode="Markdown")

    @dp.message(Command("admins"))
    async def cmd_admins(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer(_format_admins_text(engine), parse_mode="Markdown")

    @dp.message(Command("admin"))
    async def cmd_admin(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer(
            _format_stats_text(engine, has_tts, cfg.tts_provider, cfg.voice_mode) + "\n\nKerakli bo'limni tanlang:",
            reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
            parse_mode="Markdown",
        )

    @dp.callback_query(F.data.startswith("admin:"))
    async def cb_admin(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        if not await asyncio.to_thread(engine.is_admin, callback.from_user.id):
            await callback.answer("Ruxsat yo'q!", show_alert=True)
            return
        action = callback.data.split(":", 1)[1]
        if not callback.message:
            await callback.answer()
            return

        if action in {"stats", "refresh"}:
            await callback.answer("Yangilandi!" if action == "refresh" else None)
            await callback.message.edit_text(
                _format_stats_text(engine, has_tts, cfg.tts_provider, cfg.voice_mode) + "\n\nKerakli bo'limni tanlang:",
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        elif action == "admins":
            await callback.answer()
            await callback.message.edit_text(
                _format_admins_text(engine),
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        elif action == "ai_mode":
            await callback.answer()
            ai_text, ai_markup = await asyncio.to_thread(_build_ai_mode_menu, engine)
            await callback.message.edit_text(ai_text, reply_markup=ai_markup)
        elif action.startswith("set_ai:"):
            chosen = action.split(":", 1)[1].strip().lower()
            try:
                new_mode = await asyncio.to_thread(engine.set_ai_provider, chosen)
            except ValueError:
                await callback.answer("Noto'g'ri rejim!", show_alert=True)
                return
            await callback.answer(f"AI rejimi: {new_mode}")
            ai_text, ai_markup = await asyncio.to_thread(_build_ai_mode_menu, engine)
            await callback.message.edit_text(ai_text, reply_markup=ai_markup)
        elif action == "toggle_voice":
            if not has_tts:
                await callback.answer("TTS API kaliti yo'q!", show_alert=True)
                return
            currently_on = engine.get_setting("voice_enabled", "on") == "on"
            new_state = "off" if currently_on else "on"
            engine.set_setting("voice_enabled", new_state)
            await callback.answer("Ovoz yoqildi!" if new_state == "on" else "Ovoz o'chirildi!")
            await callback.message.edit_text(
                _format_stats_text(engine, has_tts, cfg.tts_provider, cfg.voice_mode) + "\n\nKerakli bo'limni tanlang:",
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        elif action == "unknowns":
            await callback.answer()
            rows = await asyncio.to_thread(engine.get_recent_unknowns, 10)
            if not rows:
                txt = "🎯 Hozircha tushunilmagan xabarlar yo'q!"
            else:
                lines = [f"• `[{r['user_id']}]` {r['text']}" for r in rows]
                txt = "❓ **Oxirgi tushunilmagan xabarlar:**\n\n" + "\n".join(lines)
            await callback.message.edit_text(
                txt,
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        elif action == "stickers":
            await callback.answer()
            pending_sticker_tag.pop(callback.from_user.id, None)
            st_text, st_markup = await asyncio.to_thread(_build_stickers_menu, engine)
            await callback.message.edit_text(st_text, reply_markup=st_markup, parse_mode="Markdown")
        elif action.startswith("st_add:"):
            tag = action.split(":", 1)[1].strip().lower()
            pending_sticker_tag[callback.from_user.id] = tag
            done_markup = InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="✅ Tugatish", callback_data="admin:st_done")]]
            )
            if tag == "__auto__":
                await callback.answer("Aqlli rejim yoqildi!")
                await callback.message.edit_text(
                    "🤖 Aqlli stiker/GIF qo'shish rejimi yoqildi!\n\n"
                    "• Oddiy stiker tashlasangiz — butun to'plamni yuklab, har birini kayfiyatiga qarab o'zi teglaydi.\n"
                    "• GIF tashlasangiz — o'zi ko'rib mos kayfiyatga saqlaydi.\n\n"
                    "Tugatgach pastdagi tugmani bosing 👇",
                    reply_markup=done_markup,
                )
            else:
                await callback.answer(f"'{tag}' uchun stiker/GIF kutyapman")
                await callback.message.edit_text(
                    f"📥 Endi menga `{tag}` kayfiyati uchun **stiker** (oddiy/animatsiyali) yoki **GIF** yuboring!\n"
                    "Bir nechta ketma-ket tashlashingiz mumkin. Tugatgach pastdagi tugmani bosing 👇",
                    reply_markup=done_markup,
                    parse_mode="Markdown",
                )
        elif action == "st_done":
            pending_sticker_tag.pop(callback.from_user.id, None)
            await callback.answer("Saqlandi!")
            st_text, st_markup = await asyncio.to_thread(_build_stickers_menu, engine)
            await callback.message.edit_text(st_text, reply_markup=st_markup, parse_mode="Markdown")
        elif action == "st_clear_menu":
            tags_map = await asyncio.to_thread(engine.list_sticker_tags)
            packs = await asyncio.to_thread(engine.list_sticker_packs)
            if not tags_map and not packs:
                await callback.answer("O'chirish uchun saqlangan stiker yo'q!", show_alert=True)
                return
            await callback.answer()
            del_rows: list[list[InlineKeyboardButton]] = []
            for p in packs[:12]:
                pname = str(p["set_name"])
                pcnt = int(p["count"])
                del_rows.append(
                    [
                        InlineKeyboardButton(
                            text=f"📦 {pname[:24]} ({pcnt})",
                            callback_data=f"admin:st_pdel:{_pack_short_id(pname)}",
                        )
                    ]
                )
            curr: list[InlineKeyboardButton] = []
            for t, cnt in tags_map.items():
                curr.append(InlineKeyboardButton(text=f"🏷 {t} ({cnt})", callback_data=f"admin:st_del:{t}"))
                if len(curr) == 2:
                    del_rows.append(curr)
                    curr = []
            if curr:
                del_rows.append(curr)
            total_cnt = sum(tags_map.values())
            if total_cnt > 0:
                del_rows.append(
                    [InlineKeyboardButton(text=f"🔥 Hammasini o'chirish ({total_cnt})", callback_data="admin:st_del_all_ask")]
                )
            del_rows.append([InlineKeyboardButton(text="◀️ Orqaga", callback_data="admin:stickers")])
            pack_note = (
                "• **📦** — butun stiker to'plamini o'chirish\n"
                if packs
                else "• _(Eski to'plamni o'chirish uchun stikerga reply qilib `/delpack` yozing)_\n"
            )
            await callback.message.edit_text(
                "🗑 **Stiker / GIF o'chirish:**\n\n"
                f"{pack_note}"
                "• **🏷** — teg bo'yicha o'chirish\n"
                "• Bitta stiker/GIF uchun reply qilib `/delsticker` yozing",
                reply_markup=InlineKeyboardMarkup(inline_keyboard=del_rows),
                parse_mode="Markdown",
            )
        elif action.startswith("st_pdel:"):
            pid = action.split(":", 1)[1].strip()
            packs = await asyncio.to_thread(engine.list_sticker_packs)
            target_name = next((str(p["set_name"]) for p in packs if _pack_short_id(str(p["set_name"])) == pid), "")
            if not target_name:
                await callback.answer("To'plam topilmadi!", show_alert=True)
                return
            deleted = await asyncio.to_thread(engine.delete_stickers_by_pack, target_name)
            await callback.answer(f"📦 '{target_name}' dan {deleted} ta o'chirildi!")
            st_text, st_markup = await asyncio.to_thread(_build_stickers_menu, engine)
            await callback.message.edit_text(st_text, reply_markup=st_markup, parse_mode="Markdown")
        elif action == "st_del_all_ask":
            await callback.answer()
            confirm_kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [InlineKeyboardButton(text="✅ Ha, hammasini o'chir", callback_data="admin:st_del_all_yes")],
                    [InlineKeyboardButton(text="❌ Bekor qilish", callback_data="admin:st_clear_menu")],
                ]
            )
            await callback.message.edit_text(
                "⚠️ **Barcha saqlangan stiker va GIF’lar o'chirilsinmi?**\nBu amalni qaytarib bo'lmaydi.",
                reply_markup=confirm_kb,
                parse_mode="Markdown",
            )
        elif action == "st_del_all_yes":
            deleted = await asyncio.to_thread(engine.delete_all_stickers)
            await callback.answer(f"🗑 Jami {deleted} ta stiker/GIF o'chirildi!")
            st_text, st_markup = await asyncio.to_thread(_build_stickers_menu, engine)
            await callback.message.edit_text(st_text, reply_markup=st_markup, parse_mode="Markdown")
        elif action.startswith("st_del:"):
            tag = action.split(":", 1)[1].strip().lower()
            deleted = await asyncio.to_thread(engine.delete_stickers_by_tag, tag)
            await callback.answer(f"🗑 '{tag}' dan {deleted} ta o'chirildi!")
            st_text, st_markup = await asyncio.to_thread(_build_stickers_menu, engine)
            await callback.message.edit_text(st_text, reply_markup=st_markup, parse_mode="Markdown")
        elif action == "channels":
            await callback.answer()
            ch_text, ch_markup = await asyncio.to_thread(_build_channels_menu, engine)
            await callback.message.edit_text(ch_text, reply_markup=ch_markup, parse_mode="Markdown")
        elif action.startswith("ch_toggle_comment:"):
            cid = int(action.split(":", 1)[1])
            ch = await asyncio.to_thread(engine.get_managed_channel, cid)
            if not ch:
                await callback.answer("Kanal topilmadi!", show_alert=True)
                return
            new_val = 0 if int(ch.get("auto_comment", 1)) == 1 else 1
            await asyncio.to_thread(engine.update_managed_channel_flags, cid, auto_comment=new_val)
            await callback.answer("Avto-kament: ON" if new_val else "Avto-kament: OFF")
            ch_text, ch_markup = await asyncio.to_thread(_build_channels_menu, engine)
            await callback.message.edit_text(ch_text, reply_markup=ch_markup, parse_mode="Markdown")
        elif action.startswith("ch_toggle_news:"):
            cid = int(action.split(":", 1)[1])
            ch = await asyncio.to_thread(engine.get_managed_channel, cid)
            if not ch:
                await callback.answer("Kanal topilmadi!", show_alert=True)
                return
            new_val = 0 if int(ch.get("news_enabled", 1)) == 1 else 1
            await asyncio.to_thread(engine.update_managed_channel_flags, cid, news_enabled=new_val)
            await callback.answer("23:59 AI yangilik: ON" if new_val else "23:59 AI yangilik: OFF")
            ch_text, ch_markup = await asyncio.to_thread(_build_channels_menu, engine)
            await callback.message.edit_text(ch_text, reply_markup=ch_markup, parse_mode="Markdown")
        elif action == "send_ainews":
            await callback.answer("AI yangiliklari qidirilmoqda...", show_alert=False)
            sent, total, _ = await proactive.publish_ai_news_now()
            if total == 0:
                await callback.message.answer("Avval kamida bitta kanal ulang (`/setchannel @kanal`).", parse_mode="Markdown")
            elif sent > 0:
                await callback.message.answer(f"🚀 Kunlik Google/Antigravity/AI yangiliklari {sent}/{total} ta kanalga yuborildi!")
            else:
                await callback.message.answer("Voy, hozir yangiliklarni yuborib bo'lmadi — bot kanalda admin ekanini tekshiring.")
        elif action == "broadcast_help":
            await callback.answer()
            await callback.message.edit_text(
                "📢 **Barcha foydalanuvchilarga xabar yuborish:**\n\n"
                "Buyruqni quyidagicha yozing:\n"
                "`/broadcast Hammaga salom! Bugun botimizda yangiliklar bor.`",
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        else:
            await callback.answer()

    @dp.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer(
            _format_stats_text(engine, has_tts, cfg.tts_provider, cfg.voice_mode),
            parse_mode="Markdown",
        )

    @dp.message(Command("broadcast"))
    async def cmd_broadcast(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        text_to_send = message.text.partition(" ")[2].strip()
        if not text_to_send:
            await message.answer("Format: `/broadcast Yuboriladigan matn`", parse_mode="Markdown")
            return

        user_ids = await asyncio.to_thread(engine.get_all_user_ids)
        sent = 0
        failed = 0
        status_msg = await message.answer(f"📢 {len(user_ids)} ta foydalanuvchiga yuborilmoqda...")
        for uid in user_ids:
            try:
                await bot.send_message(chat_id=uid, text=text_to_send)
                sent += 1
            except Exception:
                failed += 1
            await asyncio.sleep(0.05)

        await status_msg.edit_text(f"✅ E'lon yuborish tugadi!\n• Yuborildi: {sent}\n• Yetib bormadi: {failed}")

    @dp.message(Command("teach"))
    async def cmd_teach(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        payload = message.text.partition(" ")[2].strip()
        if "|" not in payload:
            await message.answer(
                "Format: `/teach savol | javob`\nMasalan: `/teach kim eng zo'r | Albatta sen!`",
                parse_mode="Markdown",
            )
            return

        pattern, response = [part.strip() for part in payload.split("|", 1)]
        if not pattern or not response:
            await message.answer("Savol ham, javob ham bo'sh bo'lmasligi kerak.")
            return

        await asyncio.to_thread(engine.teach, pattern, response, message.from_user.id)
        await message.answer(
            f"Ajoyib! Yangi bilim xotiramga yozildi ✨\n• Savol: _{pattern}_\n• Javob: {response}",
            parse_mode="Markdown",
        )

    @dp.message(Command("unknowns"))
    async def cmd_unknowns(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        rows = await asyncio.to_thread(engine.get_recent_unknowns, 10)
        if not rows:
            await message.answer("Hozircha tushunilmagan xabarlar yo'q! 🎯")
            return
        lines = [f"• [{r['user_id']}] {r['text']}" for r in rows]
        await message.answer("Tushunilmagan oxirgi xabarlar (bularni `/teach` bilan o'rgatishingiz mumkin):\n\n" + "\n".join(lines))

    @dp.message(Command("addsticker"))
    async def cmd_addsticker(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        tag = message.text.partition(" ")[2].strip().lower()
        replied = message.reply_to_message
        replied_fid = ""
        replied_type = "sticker"
        if replied and replied.sticker:
            replied_fid = replied.sticker.file_id
            replied_type = "sticker"
        elif replied and replied.animation:
            replied_fid = replied.animation.file_id
            replied_type = "animation"
        if not tag or not replied_fid:
            tags_map = await asyncio.to_thread(engine.list_sticker_tags)
            existing = ", ".join(f"`{t}` ({c})" for t, c in tags_map.items()) or "hali yo'q"
            await message.answer(
                "Stiker yoki GIF’ga **reply** qilib `/addsticker teg` deb yozing (yoki `/admin` -> 🎭 Stikerlar dan foydalaning).\n"
                "Masalan: `/addsticker love` yoki `/addsticker blush` yoki `/addsticker laugh`\n"
                f"Mavjud teglar: {existing}",
                parse_mode="Markdown",
            )
            return
        await asyncio.to_thread(engine.add_sticker, tag, replied_fid, message.from_user.id, replied_type)
        kind_label = "GIF stiker" if replied_type == "animation" else "Stiker"
        await message.answer(
            f"✅ {kind_label} saqlandi (`{tag}`)! Endi Jishuka uni o'rni kelganda ishlatadi 😉",
            parse_mode="Markdown",
        )

    @dp.message(Command("retagstickers"))
    async def cmd_retagstickers(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        rows = await asyncio.to_thread(engine.list_all_stickers)
        if not rows:
            await message.answer("Bazada hali saqlangan stiker/GIF yo'q.")
            return
        status_msg = await message.answer(
            f"⏳ Bazadagi {len(rows)} ta stiker/GIF rasmi AI Vision orqali qayta tahlil qilinmoqda..."
        )
        sem = asyncio.Semaphore(6)

        async def _dl_saved(idx: int, row: dict[str, str]) -> tuple[int, bytes | None, str]:
            async with sem:
                raw = await _download_tg_bytes(bot, row["file_id"], f"SavedSticker#{idx}")
                return (idx, raw, "")

        downloaded = await asyncio.gather(*(_dl_saved(i, r) for i, r in enumerate(rows)))
        assigned = await asyncio.to_thread(
            engine.classify_sticker_pack_vision_rich,
            "Mavjud stiker bazasi",
            list(downloaded),
        )
        counts: dict[str, int] = {}
        updated = 0
        described = 0
        batch_updates: list[tuple[str, str, int, str, str, str]] = []
        for i, row in enumerate(rows):
            pair = assigned.get(i)
            new_tag = pair[0] if pair else row["tag"]
            new_desc = pair[1] if pair else row.get("description", "")
            if new_tag != row["tag"]:
                updated += 1
            if new_desc:
                described += 1
            batch_updates.append(
                (
                    new_tag,
                    row["file_id"],
                    message.from_user.id,
                    row["media_type"],
                    row.get("set_name", ""),
                    new_desc,
                )
            )
            counts[new_tag] = counts.get(new_tag, 0) + 1
        await asyncio.to_thread(engine.batch_upsert_stickers, batch_updates)
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        await status_msg.edit_text(
            f"✅ Qayta tahlil tugadi!\n"
            f"• Jami: {len(rows)} ta (o'zgardi: {updated} ta, tavsifli: {described} ta)\n"
            f"• Yangi taqsimot: {summary}"
        )

    @dp.message(Command("delpack"))
    async def cmd_delpack(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        arg = (message.text or "").partition(" ")[2].strip()
        replied = message.reply_to_message
        target_set = arg
        if not target_set and replied and replied.sticker and replied.sticker.set_name:
            target_set = replied.sticker.set_name
        if not target_set:
            packs = await asyncio.to_thread(engine.list_sticker_packs)
            if packs:
                lines = "\n".join(f"• `{p['set_name']}` ({p['count']} ta)" for p in packs[:20])
                await message.answer(
                    "O'chirish uchun to'plamdagi **istalgan stikerga reply** qilib `/delpack` yozing yoki `/delpack TOPLAM_NOMI` kiriting.\n\n"
                    f"Saqlangan to'plamlar:\n{lines}",
                    parse_mode="Markdown",
                )
            else:
                await message.answer(
                    "O'chirish uchun to'plamdagi **istalgan stikerga reply** qilib `/delpack` yozing "
                    "(yoki `/admin → 🎭 Stikerlar → 🗑 O'chirish / Tozalash` dan foydalaning).",
                    parse_mode="Markdown",
                )
            return

        deleted = await asyncio.to_thread(engine.delete_stickers_by_pack, target_set)
        # Also fetch live Telegram pack file_ids so legacy packs (saved before set_name column) are deleted too!
        try:
            ss = await bot.get_sticker_set(target_set)
            fids = [st.file_id for st in (ss.stickers or []) if st.file_id]
            if fids:
                deleted += await asyncio.to_thread(engine.delete_stickers_by_file_ids, fids)
        except Exception as err:
            logger.debug("get_sticker_set during /delpack skipped (%s): %s", target_set, err)
        if deleted > 0:
            await message.answer(f"🗑 `{target_set}` to'plamidan **{deleted}** ta stiker o'chirildi!", parse_mode="Markdown")
        else:
            await message.answer(f"`{target_set}` to'plamidan bazada stiker topilmadi.", parse_mode="Markdown")

    @dp.message(Command("delsticker"))
    async def cmd_delsticker(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        replied = message.reply_to_message
        fid = ""
        if replied and replied.sticker:
            fid = replied.sticker.file_id
        elif replied and replied.animation:
            fid = replied.animation.file_id
        if not fid:
            await message.answer("O'chirmoqchi bo'lgan **stiker yoki GIF’ga reply** qilib `/delsticker` yozing.", parse_mode="Markdown")
            return
        removed = await asyncio.to_thread(engine.delete_sticker_by_file_id, fid)
        if removed:
            await message.answer("🗑 Stiker/GIF bazadan o'chirildi!")
        else:
            await message.answer("Bu stiker/GIF bazada topilmadi.")

    @dp.message(Command("aimode"))
    async def cmd_aimode(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        if not await asyncio.to_thread(engine.is_admin, message.from_user.id):
            await message.answer("Bu buyruq faqat adminlar uchun.")
            return
        arg = message.text.partition(" ")[2].strip().lower()
        if arg:
            try:
                new_mode = await asyncio.to_thread(engine.set_ai_provider, arg)
                await message.answer(
                    f"✅ AI rejimi o'zgartirildi: {new_mode} ({engine.get_ai_mode_label()})"
                )
            except ValueError:
                await message.answer("Ruxsat etilgan qiymatlar: auto, gemini, zanslab, local")
            return
        ai_text, ai_markup = await asyncio.to_thread(_build_ai_mode_menu, engine)
        await message.answer(ai_text, reply_markup=ai_markup)

    @dp.message(Command("reset"))
    async def cmd_reset(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        await asyncio.to_thread(engine.reset, message.from_user.id)
        await message.answer("Xotiram tozalandi. Boshidan boshlaymiz... salom.")

    async def _run_draw_command(message: Message, prompt_text: str, ref_photo_obj: Any = None) -> None:
        if not prompt_text.strip():
            await message.answer("Format: `/draw quyosh botayotgan Toshkent` (yoki rasmga reply qilib `/draw anime uslubida qil`) 🎨", parse_mode="Markdown")
            return
        stop_upload = asyncio.Event()
        upload_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.UPLOAD_PHOTO, stop_upload)
        )
        try:
            ref_bytes: bytes | None = None
            if ref_photo_obj is not None:
                buf = io.BytesIO()
                await bot.download(ref_photo_obj, destination=buf)
                ref_bytes = buf.getvalue()
            img_bytes, cap = await asyncio.to_thread(
                engine.generate_image, prompt_text.strip(), ref_bytes, "image/jpeg"
            )
        finally:
            stop_upload.set()
            with suppress(Exception):
                await upload_task

        if img_bytes:
            photo_file = BufferedInputFile(img_bytes, filename="jishuka_art.png")
            await message.answer_photo(photo_file, caption=(cap[:900] if cap else "Mana, tayyor! 🎨"))
        else:
            await message.answer("Voy, hozir rasm chizib bo'lmadi — bir ozdan keyin qayta urinib ko'r-chi 🎨")

    @dp.message(Command("draw", "rasm"))
    async def cmd_draw(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        prompt_text = message.text.partition(" ")[2].strip()
        ref_photo = (
            message.reply_to_message.photo[-1]
            if message.reply_to_message and message.reply_to_message.photo
            else None
        )
        await _run_draw_command(message, prompt_text, ref_photo)

    @dp.message(Command("search", "qidir"))
    async def cmd_search(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        query = message.text.partition(" ")[2].strip()
        if not query:
            await message.answer("Format: `/search kalit so'z` (eski gaplardan qidirish)", parse_mode="Markdown")
            return
        hits = await asyncio.to_thread(engine.search_memory, query, message.from_user.id, 8)
        if not hits:
            await message.answer(f"`{query}` bo'yicha eski suhbatlarda hech narsa topilmadi 🔍", parse_mode="Markdown")
            return
        lines = []
        for h in hits:
            dt = str(h.get("created_at") or "")[:16].replace("T", " ")
            who = "Sen" if h.get("role") == "user" else "Jishuka"
            snippet = str(h.get("text") or "").replace("\n", " ")[:120]
            lines.append(f"• `{dt}` **{who}:** {snippet}")
        await message.answer("🔍 **Xotiradan topilganlar:**\n\n" + "\n".join(lines), parse_mode="Markdown")

    @dp.message(Command("dashboard"))
    async def cmd_dashboard(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        dash_token = get_dashboard_token(cfg)
        base_url = cfg.webhook_url or f"http://localhost:{cfg.port or 10000}"
        full_url = f"{base_url}/dashboard?token={dash_token}"
        await message.answer(
            f"📊 **Jishuka Web Admin Dashboard:**\n\n{full_url}\n\n"
            "_(Bu havolani faqat o'zing ishlat — ichida kirish tokeni bor 🔒)_",
            parse_mode="Markdown",
        )

    @dp.message(Command("channels"))
    async def cmd_channels(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        ch_text, ch_markup = await asyncio.to_thread(_build_channels_menu, engine)
        await message.answer(ch_text, reply_markup=ch_markup, parse_mode="Markdown")

    @dp.message(Command("setchannel"))
    async def cmd_setchannel(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        arg = (message.text or "").partition(" ")[2].strip()
        replied = message.reply_to_message
        target_chat: Any = None
        fwd_origin_chat = getattr(getattr(replied, "forward_origin", None), "chat", None) if replied else None
        if replied and fwd_origin_chat:
            target_chat = fwd_origin_chat
        elif replied and getattr(replied, "forward_from_chat", None):
            target_chat = replied.forward_from_chat
        elif replied and replied.sender_chat and replied.sender_chat.type == ChatType.CHANNEL:
            target_chat = replied.sender_chat
        elif arg:
            try:
                lookup = int(arg) if arg.lstrip("-").isdigit() else (arg if arg.startswith("@") else f"@{arg}")
                target_chat = await bot.get_chat(lookup)
            except Exception as err:
                await message.answer(
                    f"❌ Kanal topilmadi (`{err}`).\nBotni avval kanalga admin qilib qo'shing, keyin `/setchannel @kanal_nomi` yozing.",
                    parse_mode="Markdown",
                )
                return

        if target_chat is None:
            await message.answer(
                "Format: `/setchannel @kanal_nomi` (yoki `/setchannel -1001234567890` yoxud kanaldagi postga reply qilib `/setchannel`).",
                parse_mode="Markdown",
            )
            return

        ctype_str = str(getattr(target_chat, "type", "channel") or "channel").lower()
        ctype = "channel" if "channel" in ctype_str else "group"
        title = str(getattr(target_chat, "title", "") or target_chat.id)
        username = str(getattr(target_chat, "username", "") or "")
        await asyncio.to_thread(
            engine.add_managed_channel, target_chat.id, title, username, ctype, message.from_user.id
        )
        await message.answer(
            f"✅ Ulandi: **{title}** (`{target_chat.id}`, turi: `{ctype}`)\n"
            "• Yangi postlarga birinchilardan bo'lib komment yozadi;\n"
            "• Har kuni 23:59 da Google/Antigravity/AI yangiliklarini tashlaydi!",
            parse_mode="Markdown",
        )

    @dp.message(Command("delchannel"))
    async def cmd_delchannel(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        raw_id = message.text.partition(" ")[2].strip()
        if not raw_id.lstrip("-").isdigit():
            await message.answer("Format: `/delchannel -1001234567890`", parse_mode="Markdown")
            return
        removed = await asyncio.to_thread(engine.remove_managed_channel, int(raw_id))
        if removed:
            await message.answer(f"🗑 Kanal/guruh ro'yxatdan o'chirildi: `{raw_id}`", parse_mode="Markdown")
        else:
            await message.answer(f"Ro'yxatda topilmadi: `{raw_id}`", parse_mode="Markdown")

    @dp.message(Command("ainews"))
    async def cmd_ainews(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        wait_msg = await message.answer("🌐 Bugungi Google, Antigravity va AI yangiliklari yig'ilmoqda...")
        sent, total, _ = await proactive.publish_ai_news_now()
        if total == 0:
            await wait_msg.edit_text("Hali hech qanday kanal ulanmagan! Botni kanalingizga qo'shing yoki `/setchannel @kanal` yozing.", parse_mode="Markdown")
        elif sent > 0:
            await wait_msg.edit_text(f"✅ Kunlik AI yangiliklari {sent}/{total} ta kanalga yuborildi! 🚀")
        else:
            await wait_msg.edit_text("❌ Yangilik yuborishda xatolik bo'ldi — bot kanalda post yozish huquqiga ega admin ekanini tekshiring.")

    @dp.my_chat_member()
    async def handle_my_chat_member(event: ChatMemberUpdated) -> None:
        if event.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP, ChatType.CHANNEL}:
            return
        new_status = str(event.new_chat_member.status)
        if new_status in {"member", "administrator"}:
            actor = event.from_user
            actor_id = actor.id if actor else None
            authorized_id: int | None = None
            if actor_id is not None and await asyncio.to_thread(engine.is_admin, actor_id):
                authorized_id = actor_id
            elif actor_id == _GROUP_ANONYMOUS_BOT_ID and event.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP}:
                try:
                    chat_admins = await bot.get_chat_administrators(event.chat.id)
                    for member in chat_admins:
                        if await asyncio.to_thread(engine.is_admin, member.user.id):
                            authorized_id = member.user.id
                            break
                except Exception as err:
                    logger.warning("Failed to inspect admins for anonymous add (%s): %s", event.chat.id, err)

            if authorized_id is None:
                logger.warning("Unauthorized user (%s) added bot to %s (%s); leaving.", actor_id, event.chat.id, event.chat.title)
                with suppress(Exception):
                    await bot.leave_chat(event.chat.id)
                return
            ctype = "channel" if event.chat.type == ChatType.CHANNEL else "group"
            await asyncio.to_thread(
                engine.add_managed_channel,
                event.chat.id,
                event.chat.title or "",
                event.chat.username or "",
                ctype,
                authorized_id,
            )
            if ctype == "channel":
                with suppress(Exception):
                    await bot.send_message(
                        chat_id=authorized_id,
                        text=(
                            f"✅ **{event.chat.title or event.chat.id}** kanali muvaffaqiyatli ulandi!\n"
                            "• Avto-kament ishlashi uchun botni kanalga **bog'langan kommentariya guruhiga** ham qo'shib qo'ying;\n"
                            "• Har kuni kechqurun **23:59** da Google / Antigravity / AI yangiliklari avtomatik joylanadi 🚀"
                        ),
                        parse_mode="Markdown",
                    )
        elif new_status in {"left", "kicked"}:
            await asyncio.to_thread(engine.remove_managed_channel, event.chat.id)

    @dp.message(F.is_automatic_forward == True)
    async def handle_channel_auto_forward(message: Message) -> None:
        sender_chat = message.sender_chat
        if sender_chat is None:
            return
        if not await asyncio.to_thread(engine.is_managed_channel, sender_chat.id, True):
            return
        post_text = (message.text or message.caption or "").strip()
        media_bytes, media_mime, media_kind, extra_ctx = await _extract_message_media(bot, message)
        if extra_ctx and extra_ctx != "too_large":
            post_text = f"{post_text}\n[{extra_ctx}]".strip() if post_text else f"[{extra_ctx}]"
        if not post_text and not (media_bytes and media_mime):
            return
        voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
        result = await asyncio.to_thread(
            engine.generate_channel_comment_rich,
            post_text,
            sender_chat.title or "",
            media_bytes,
            media_mime,
            media_kind,
            voice_mode,
        )
        if result:
            with suppress(Exception):
                await _send_jishuka_reply(
                    message,
                    result,
                    is_group=True,
                    eff_user_id=None,
                    allow_bg_memory=False,
                )

    @dp.message(F.new_chat_members)
    async def handle_new_members(message: Message) -> None:
        if not message.from_user or not await asyncio.to_thread(engine.is_admin, message.from_user.id):
            return
        if not message.new_chat_members:
            return
        names = [m.first_name for m in message.new_chat_members if not m.is_bot]
        if not names:
            return
        joined_str = ", ".join(names)
        await message.answer(
            f"Xush kelibsan, {joined_str}. Men Jishukaman. Kerak bo'lsam, ismimni aytarsan."
        )

    @dp.message(F.photo)
    async def handle_photo(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.photo:
            return
        caption = (message.caption or "").strip()
        if caption.lower().startswith(("/draw ", "/rasm ")):
            draw_prompt = caption.partition(" ")[2].strip()
            await _run_draw_command(message, draw_prompt, message.photo[-1])
            return
        if not await _should_reply_group_msg(message):
            return
        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.TYPING, stop_typing)
        )
        try:
            media_bytes, media_mime, media_kind, _ = await _extract_message_media(bot, message)
            if not media_bytes or not media_mime:
                await message.answer("Voy, rasmni yuklab olib bo'lmadi — qayta yuborib ko'r-chi 🖼️")
                return
            eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, message, engine)
            is_group = _is_group_chat(message)
            voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
            result = await asyncio.to_thread(
                engine.reply_media_rich,
                eff_uid,
                tg_name,
                media_bytes,
                media_mime,
                caption,
                message.chat.id,
                is_group,
                voice_mode,
                media_kind,
                _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                last_voice_sent_by_chat.get(message.chat.id, False),
                turns_since_sticker_by_chat.get(message.chat.id, 0),
            )
        finally:
            stop_typing.set()
            with suppress(Exception):
                await typing_task
        await _send_jishuka_reply(message, result, is_group, eff_user_id=eff_uid)

    @dp.message(F.video | F.video_note | F.animation)
    async def handle_video(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        if message.animation is not None and message.from_user.id in pending_sticker_tag:
            tag = pending_sticker_tag[message.from_user.id]
            done_markup = InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="✅ Tugatish", callback_data="admin:st_done")]]
            )
            reason_note = ""
            gif_desc = ""
            if tag == "__auto__":
                media_bytes, media_mime, _, _ = await _extract_message_media(bot, message)
                tag, reason = await asyncio.to_thread(
                    engine.classify_sticker_media,
                    media_bytes,
                    media_mime,
                    "",
                    "",
                    True,
                )
                reason_note = f" ({reason})"
                if reason and reason != "standart" and not reason.startswith("emoji ("):
                    gif_desc = reason
            await asyncio.to_thread(
                engine.add_sticker, tag, message.animation.file_id, message.from_user.id, "animation", "", gif_desc
            )
            tags_map = await asyncio.to_thread(engine.list_sticker_tags)
            cnt = tags_map.get(tag, 1)
            await message.answer(
                f"✅ GIF saqlandi -> {tag}{reason_note} (jami {cnt} ta). Yana tashlashingiz yoki tugatishingiz mumkin:",
                reply_markup=done_markup,
            )
            return
        if not await _should_reply_group_msg(message):
            return
        media_obj = message.video or message.video_note or message.animation
        if media_obj is None:
            return
        if (media_obj.file_size or 0) > _MAX_MEDIA_BYTES:
            await message.answer("Video juda katta ekan (Telegram 20 MB gacha videolarni yuklashga ruxsat beradi) 🎬")
            return

        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.TYPING, stop_typing)
        )
        eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, message, engine)
        is_group = _is_group_chat(message)
        voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
        caption = (message.caption or "").strip()
        try:
            media_bytes, media_mime, media_kind, extra_ctx = await _extract_message_media(bot, message)
            if extra_ctx == "too_large":
                await message.answer("Video juda katta ekan (Telegram 20 MB gacha videolarni yuklashga ruxsat beradi) 🎬")
                return
            if not media_bytes or not media_mime:
                await message.answer("Voy, videoni Telegramdan yuklab olib bo'lmadi — qayta yuborib ko'r-chi 🎬")
                return
            result = await asyncio.to_thread(
                engine.reply_media_rich,
                eff_uid,
                tg_name,
                media_bytes,
                media_mime,
                caption,
                message.chat.id,
                is_group,
                voice_mode,
                media_kind,
                _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                last_voice_sent_by_chat.get(message.chat.id, False),
                turns_since_sticker_by_chat.get(message.chat.id, 0),
            )
        finally:
            stop_typing.set()
            with suppress(Exception):
                await typing_task
        await _send_jishuka_reply(message, result, is_group, eff_user_id=eff_uid)

    @dp.message(F.voice | F.audio)
    async def handle_voice(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        media_obj = message.voice or message.audio
        if media_obj is None:
            return
        if not await _should_reply_group_msg(message):
            return
        if (media_obj.file_size or 0) > _MAX_MEDIA_BYTES:
            await message.answer("Audio biroz katta ekan (20 MB gacha qabul qilaman) 🎧")
            return
        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.TYPING, stop_typing)
        )
        try:
            media_bytes, media_mime, media_kind, extra_ctx = await _extract_message_media(bot, message)
            if extra_ctx == "too_large":
                await message.answer("Audio biroz katta ekan (20 MB gacha qabul qilaman) 🎧")
                return
            if not media_bytes or not media_mime:
                await message.answer("Voy, audioni yuklab olib bo'lmadi — qayta yuborib ko'r-chi 🎧")
                return
            eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, message, engine)
            is_group = _is_group_chat(message)
            voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
            caption = (message.caption or "").strip()
            if extra_ctx and not caption:
                caption = extra_ctx
            elif extra_ctx and caption:
                caption = f"{caption} ({extra_ctx})"
            result = await asyncio.to_thread(
                engine.reply_media_rich,
                eff_uid,
                tg_name,
                media_bytes,
                media_mime,
                caption,
                message.chat.id,
                is_group,
                voice_mode,
                media_kind,
                _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                last_voice_sent_by_chat.get(message.chat.id, False),
                turns_since_sticker_by_chat.get(message.chat.id, 0),
            )
        finally:
            stop_typing.set()
            with suppress(Exception):
                await typing_task
        await _send_jishuka_reply(message, result, is_group, eff_user_id=eff_uid)

    @dp.message(F.sticker)
    async def handle_sticker(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.sticker:
            return
        if message.from_user.id in pending_sticker_tag:
            tag = pending_sticker_tag[message.from_user.id]
            done_markup = InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text="✅ Tugatish", callback_data="admin:st_done")]]
            )
            if tag == "__auto__":
                if message.sticker.set_name:
                    status_msg = await message.answer(
                        "⏳ Stiker to'plami yuklanmoqda va har bir stiker rasmi AI Vision orqali tahlil qilinmoqda..."
                    )
                    try:
                        sticker_set = await bot.get_sticker_set(message.sticker.set_name)
                        stickers = sticker_set.stickers or []
                        sem = asyncio.Semaphore(6)

                        async def _dl_pack_item(idx: int, st_obj: Any) -> tuple[int, bytes | None, str]:
                            async with sem:
                                thumb = getattr(st_obj, "thumbnail", None) or getattr(st_obj, "thumb", None)
                                raw: bytes | None = None
                                if thumb is not None:
                                    raw = await _download_tg_bytes(bot, thumb, f"PackThumb#{idx}")
                                if not raw and not getattr(st_obj, "is_animated", False):
                                    if (getattr(st_obj, "file_size", 0) or 0) <= 2 * 1024 * 1024:
                                        raw = await _download_tg_bytes(bot, st_obj, f"PackSticker#{idx}")
                                return (idx, raw, st_obj.emoji or "")

                        downloaded = await asyncio.gather(
                            *(_dl_pack_item(i, st) for i, st in enumerate(stickers))
                        )
                        assigned = await asyncio.to_thread(
                            engine.classify_sticker_pack_vision_rich,
                            sticker_set.title or message.sticker.set_name,
                            list(downloaded),
                        )
                        counts: dict[str, int] = {}
                        pack_updates: list[tuple[str, str, int, str, str, str]] = []
                        pack_name = message.sticker.set_name or ""
                        for idx, st in enumerate(stickers):
                            pair = assigned.get(idx)
                            st_tag = (pair[0] if pair else None) or classify_sticker_emoji(st.emoji or "") or "tease"
                            st_desc = pair[1] if pair else ""
                            pack_updates.append((st_tag, st.file_id, message.from_user.id, "sticker", pack_name, st_desc))
                            counts[st_tag] = counts.get(st_tag, 0) + 1
                        await asyncio.to_thread(engine.batch_upsert_stickers, pack_updates)
                        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
                        await status_msg.edit_text(
                            f"✅ To'plam rasmlari tahlil qilinib saqlandi: {sticker_set.title}\n"
                            f"• Jami: {len(stickers)} ta stiker\n"
                            f"• Taqsimot: {summary}\n\n"
                            "Yana stiker/GIF tashlashingiz yoki tugatishingiz mumkin:",
                            reply_markup=done_markup,
                        )
                    except Exception as err:
                        logger.warning("Sticker set import failed (%s): %s", message.sticker.set_name, err)
                        media_bytes, media_mime, _, _ = await _extract_message_media(bot, message)
                        st_tag, reason = await asyncio.to_thread(
                            engine.classify_sticker_media,
                            media_bytes,
                            media_mime,
                            message.sticker.emoji or "",
                            message.sticker.set_name or "",
                            False,
                        )
                        st_desc = (
                            reason
                            if reason and reason != "standart" and not reason.startswith("emoji (")
                            else ""
                        )
                        await asyncio.to_thread(
                            engine.add_sticker,
                            st_tag,
                            message.sticker.file_id,
                            message.from_user.id,
                            "sticker",
                            message.sticker.set_name or "",
                            st_desc,
                        )
                        await status_msg.edit_text(
                            f"⚠️ Butun to'plamni olib bo'lmadi, bitta stiker saqlandi -> {st_tag} ({reason}).",
                            reply_markup=done_markup,
                        )
                    return

                media_bytes, media_mime, _, _ = await _extract_message_media(bot, message)
                st_tag, reason = await asyncio.to_thread(
                    engine.classify_sticker_media,
                    media_bytes,
                    media_mime,
                    message.sticker.emoji or "",
                    "",
                    False,
                )
                st_desc = (
                    reason
                    if reason and reason != "standart" and not reason.startswith("emoji (")
                    else ""
                )
                await asyncio.to_thread(
                    engine.add_sticker,
                    st_tag,
                    message.sticker.file_id,
                    message.from_user.id,
                    "sticker",
                    message.sticker.set_name or "",
                    st_desc,
                )
                tags_map = await asyncio.to_thread(engine.list_sticker_tags)
                cnt = tags_map.get(st_tag, 1)
                await message.answer(
                    f"✅ Stiker saqlandi -> {st_tag} ({reason}) (jami {cnt} ta). Yana tashlashingiz yoki tugatishingiz mumkin:",
                    reply_markup=done_markup,
                )
                return

            await asyncio.to_thread(
                engine.add_sticker,
                tag,
                message.sticker.file_id,
                message.from_user.id,
                "sticker",
                message.sticker.set_name or "",
            )
            tags_map = await asyncio.to_thread(engine.list_sticker_tags)
            cnt = tags_map.get(tag, 1)
            await message.answer(
                f"✅ Stiker saqlandi ({tag}: jami {cnt} ta). Yana tashlashingiz yoki tugatishingiz mumkin:",
                reply_markup=done_markup,
            )
            return
        if not await _should_reply_group_msg(message):
            return
        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.TYPING, stop_typing)
        )
        is_group = _is_group_chat(message)
        emoji = message.sticker.emoji or "😊"
        try:
            eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, message, engine)
            voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
            media_bytes, media_mime, _, extra_ctx = await _extract_message_media(bot, message)
            if media_bytes and media_mime:
                result = await asyncio.to_thread(
                    engine.reply_media_rich,
                    eff_uid,
                    tg_name,
                    media_bytes,
                    media_mime,
                    extra_ctx,
                    message.chat.id,
                    is_group,
                    voice_mode,
                    "sticker",
                    _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                    last_voice_sent_by_chat.get(message.chat.id, False),
                    turns_since_sticker_by_chat.get(message.chat.id, 0),
                )
            else:
                result = await asyncio.to_thread(
                    engine.reply_rich,
                    eff_uid,
                    tg_name,
                    f"[Foydalanuvchi senga {emoji} stiker yubordi ({extra_ctx})]",
                    message.chat.id,
                    is_group,
                    voice_mode,
                    _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                    last_voice_sent_by_chat.get(message.chat.id, False),
                    turns_since_sticker_by_chat.get(message.chat.id, 0),
                )
        finally:
            stop_typing.set()
            with suppress(Exception):
                await typing_task
        await _send_jishuka_reply(message, result, is_group, eff_user_id=eff_uid)

    @dp.message(F.document & ~F.animation & ~F.video & ~F.video_note & ~F.sticker & ~F.audio & ~F.voice)
    async def handle_document(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.document:
            return
        if not await _should_reply_group_msg(message):
            return
        doc = message.document
        fname = (doc.file_name or "fayl").strip()
        mime = (doc.mime_type or "").lower()
        fsize = doc.file_size or 0
        is_pdf = mime == "application/pdf" or fname.lower().endswith(".pdf")
        is_text_file = mime.startswith("text/") or fname.lower().endswith(_TEXT_DOC_EXTS)

        if not is_pdf and not is_text_file:
            await message.answer("Hozircha faqat PDF va matn/kod fayllarini (.py, .txt, .json, .md...) o'qiy olaman 📄")
            return
        max_bytes = 10 * 1024 * 1024 if is_pdf else 2 * 1024 * 1024
        if fsize > max_bytes:
            await message.answer("Fayl biroz katta ekan — kichikroq fayl yubor-chi 😅")
            return

        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(
            _keep_chat_action(bot, message.chat.id, ChatAction.TYPING, stop_typing)
        )
        eff_uid, tg_name = await asyncio.to_thread(_resolve_effective_user, message, engine)
        is_group = _is_group_chat(message)
        voice_mode = engine.get_setting("voice_mode", cfg.voice_mode)
        caption = (message.caption or "").strip()
        try:
            raw_bytes = await _download_tg_bytes(bot, doc, "Document")
            if not raw_bytes:
                await message.answer("Voy, faylni yuklab olib bo'lmadi — qayta yuborib ko'r-chi 📄")
                return
            if is_pdf:
                result = await asyncio.to_thread(
                    engine.reply_media_rich,
                    eff_uid,
                    tg_name,
                    raw_bytes,
                    "application/pdf",
                    caption or f"Fayl: {fname}",
                    message.chat.id,
                    is_group,
                    voice_mode,
                    "pdf",
                    _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                    last_voice_sent_by_chat.get(message.chat.id, False),
                    turns_since_sticker_by_chat.get(message.chat.id, 0),
                )
            else:
                decoded = raw_bytes.decode("utf-8", errors="ignore")[:12000]
                combined = (
                    f"[Fayl: {fname}]\n{caption}\n\nFayl mazmuni:\n{decoded}".strip()
                    if caption
                    else f"[Fayl: {fname}]\nFayl mazmunini o'qib fikringni ayt:\n{decoded}"
                )
                result = await asyncio.to_thread(
                    engine.reply_rich,
                    eff_uid,
                    tg_name,
                    combined,
                    message.chat.id,
                    is_group,
                    voice_mode,
                    _extract_reply_context(message, bot_id, sticker_lookup=_lookup_sticker_meta),
                    last_voice_sent_by_chat.get(message.chat.id, False),
                    turns_since_sticker_by_chat.get(message.chat.id, 0),
                )
        finally:
            stop_typing.set()
            with suppress(Exception):
                await typing_task
        await _send_jishuka_reply(message, result, is_group, eff_user_id=eff_uid)

    @dp.message(F.text)
    async def handle_text(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        if not await _should_reply_group_msg(message):
            return

        txt = message.text.strip()
        delay = 0.5 if (txt.endswith((".", "?", "!")) or len(txt) >= 28) else 1.35

        key = (message.chat.id, message.from_user.id)
        debounce_buffers.setdefault(key, []).append(message)
        prev_task = debounce_tasks.get(key)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
        debounce_tasks[key] = asyncio.create_task(_flush_debounced_text(key, delay))

    # Build aiohttp app for /, /ping (+ lazy proactive check), and optional /webhook
    app = web.Application()

    async def handle_root(_request: web.Request) -> web.Response:
        return web.Response(text="Jishuka Bot is running!")

    async def handle_ping(_request: web.Request) -> web.Response:
        asyncio.create_task(proactive.check_and_send_once())
        return web.Response(text="ok")

    app.router.add_get("/", handle_root)
    app.router.add_get("/ping", handle_ping)
    register_dashboard_routes(app, engine, bot, cfg, has_tts)

    proactive_task = asyncio.create_task(proactive.run_loop(300))
    runner: web.AppRunner | None = None

    try:
        if cfg.webhook_url:
            if cfg.port is None:
                logger.warning("WEBHOOK_URL set without PORT; defaulting HTTP server port to 10000")
            listen_port = cfg.port or 10000
            webhook_handler = SimpleRequestHandler(
                dispatcher=dp,
                bot=bot,
                handle_in_background=True,
                secret_token=cfg.webhook_secret or None,
            )
            webhook_handler.register(app, path="/webhook")
            setup_application(app, dp, bot=bot)

            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, cfg.host, listen_port)
            await site.start()

            full_webhook = f"{cfg.webhook_url}/webhook"
            await bot.set_webhook(
                url=full_webhook,
                secret_token=cfg.webhook_secret or None,
                allowed_updates=dp.resolve_used_update_types(),
                drop_pending_updates=False,
            )
            logger.info("Jishuka Webhook mode active at %s (%s:%s)", full_webhook, cfg.host, listen_port)
            await asyncio.Event().wait()
        else:
            if cfg.port is not None:
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, cfg.host, cfg.port)
                await site.start()
                logger.info("Healthcheck HTTP server running on %s:%s", cfg.host, cfg.port)

            with suppress(Exception):
                await bot.delete_webhook(drop_pending_updates=False)
            logger.info("Jishuka AI bot ishga tushmoqda (Polling mode)...")
            await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        proactive_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await proactive_task
        for t in list(debounce_tasks.values()):
            t.cancel()
        if runner is not None:
            await runner.cleanup()
        if gemini_tts is not None:
            gemini_tts.close()
        if eleven_tts is not None:
            eleven_tts.close()
        if kotib_tts is not None:
            kotib_tts.close()
        if fish_tts is not None:
            fish_tts.close()
        engine.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
