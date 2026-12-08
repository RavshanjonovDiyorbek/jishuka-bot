"""Telegram bot entrypoint for Jishuka AI Bot (Admin-Only, ElevenLabs TTS, Vision/Voice, Group Mode, Neon DB)."""

from __future__ import annotations

import asyncio
import io
import logging
import sys

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction, ChatType
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from aiohttp import web

from ai_engine import JishukaEngine
from ai_engine.knowledge import MOODS
from ai_engine.tts import GEMINI_VOICES, ElevenLabsTTS, GeminiTTS
from config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("jishuka-bot")


def _build_mood_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text=str(info["label"]), callback_data=f"mood:{key}")]
        for key, info in MOODS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def _build_admin_keyboard(voice_on: bool) -> InlineKeyboardMarkup:
    voice_label = "🎙️ Ovoz: ON" if voice_on else "🔇 Ovoz: OFF"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="📊 Statistika", callback_data="admin:stats"),
                InlineKeyboardButton(text="👥 Adminlar", callback_data="admin:admins"),
            ],
            [
                InlineKeyboardButton(text="❓ Tushunilmaganlar", callback_data="admin:unknowns"),
                InlineKeyboardButton(text=voice_label, callback_data="admin:toggle_voice"),
            ],
            [
                InlineKeyboardButton(text="📢 E'lon yuborish", callback_data="admin:broadcast_help"),
                InlineKeyboardButton(text="🔄 Yangilash", callback_data="admin:refresh"),
            ],
        ]
    )


def _is_group_chat(message: Message) -> bool:
    return message.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP}


def _should_reply_in_group(message: Message, bot_id: int, bot_username: str) -> bool:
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
    return False


async def _check_access(message: Message, engine: JishukaEngine) -> bool:
    """Enforce admin-only access; notify politely in private chats, stay silent in groups."""
    if not message.from_user:
        return False
    if engine.is_admin(message.from_user.id):
        return True
    if not _is_group_chat(message):
        await message.answer("🔒 Kechirasiz, bu bot faqat adminlar uchun ishlaydi.")
    return False


def _is_voice_enabled(engine: JishukaEngine, has_tts: bool) -> bool:
    if not has_tts:
        return False
    return engine.get_setting("voice_enabled", "on") == "on"


def _format_stats_text(engine: JishukaEngine, has_tts: bool, default_provider: str) -> str:
    stats = engine.get_stats()
    ai_mode = f"Gemini ({engine.gemini.model})" if engine.gemini else "Lokal NLP"
    provider = engine.get_setting("tts_provider", default_provider)
    provider_label = "Gemini TTS" if provider == "gemini" else "ElevenLabs v4"
    voice_state = f"Yoqilgan ({provider_label})" if _is_voice_enabled(engine, has_tts) else "O'chirilgan"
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
    root_lines = "\n".join(f"  • `{uid}` (Asosiy egasi)" for uid in admins["root"]) or "  (yo'q)"
    added_lines = "\n".join(f"  • `{uid}`" for uid in admins["added"]) or "  (qo'shilgan adminlar yo'q)"
    return (
        "👥 **Adminlar ro'yxati:**\n\n"
        f"👑 **Asosiy admin:**\n{root_lines}\n\n"
        f"🛡 **Qo'shilgan adminlar:**\n{added_lines}\n\n"
        "Qo'shish: `/addadmin ID`\nO'chirish: `/deladmin ID`"
    )


async def _start_health_server(port: int) -> web.AppRunner:
    """Start HTTP healthcheck + keep-alive /ping endpoints for Render Web Services."""
    app = web.Application()

    async def handle_root(_request: web.Request) -> web.Response:
        return web.Response(text="Jishuka Bot is running!")

    async def handle_ping(_request: web.Request) -> web.Response:
        return web.Response(text="ok")

    app.router.add_get("/", handle_root)
    app.router.add_get("/ping", handle_ping)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logger.info("Healthcheck HTTP server running on 0.0.0.0:%s", port)
    return runner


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
    )
    gemini_tts = GeminiTTS(cfg.gemini_api_key, cfg.gemini_tts_voice) if cfg.gemini_api_key else None
    eleven_tts = (
        ElevenLabsTTS(cfg.elevenlabs_api_key, cfg.elevenlabs_voice_id, cfg.elevenlabs_model)
        if cfg.elevenlabs_api_key
        else None
    )
    has_tts = (gemini_tts is not None) or (eleven_tts is not None)
    gemini_voice_names = {name.lower(): name for name, _ in GEMINI_VOICES}

    bot = Bot(token=cfg.bot_token)
    dp = Dispatcher()

    bot_me = await bot.get_me()
    bot_id = bot_me.id
    bot_username = (bot_me.username or "").lower()
    logger.info("Bot authenticated as @%s (id=%s)", bot_username, bot_id)

    async def _send_jishuka_reply(message: Message, reply_text: str, is_group: bool) -> None:
        tts_text = engine.pop_tts_text(message.from_user.id, reply_text) if message.from_user else reply_text
        if _is_voice_enabled(engine, has_tts):
            await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.RECORD_VOICE)
            current_mood = "playful"
            is_owner = False
            if message.from_user:
                tg_name = message.from_user.first_name or "Do'stim"
                prof = await asyncio.to_thread(engine.get_profile, message.from_user.id, tg_name)
                current_mood = str(prof.get("mood", "playful"))
                is_owner = bool(prof.get("is_owner", False))

            provider = engine.get_setting("tts_provider", cfg.tts_provider)
            g_voice = engine.get_setting("gemini_voice", "") or cfg.gemini_tts_voice
            e_voice = engine.get_setting("voice_id", "") or cfg.elevenlabs_voice_id

            audio_bytes: bytes | None = None
            if provider == "elevenlabs":
                if eleven_tts is not None:
                    audio_bytes = await asyncio.to_thread(eleven_tts.synthesize, tts_text, e_voice, current_mood)
                if audio_bytes is None and gemini_tts is not None:
                    audio_bytes = await asyncio.to_thread(gemini_tts.synthesize, tts_text, g_voice, current_mood, is_owner)
            else:
                if gemini_tts is not None:
                    audio_bytes = await asyncio.to_thread(gemini_tts.synthesize, tts_text, g_voice, current_mood, is_owner)
                if audio_bytes is None and eleven_tts is not None:
                    audio_bytes = await asyncio.to_thread(eleven_tts.synthesize, tts_text, e_voice, current_mood)

            if audio_bytes:
                voice_file = BufferedInputFile(audio_bytes, filename="jishuka.ogg")
                caption = reply_text[:1024]
                if is_group:
                    await message.reply_voice(voice_file, caption=caption)
                else:
                    await message.answer_voice(voice_file, caption=caption)
                return

        await message.reply(reply_text) if is_group else await message.answer(reply_text)

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        tg_name = message.from_user.first_name or "Azizim"
        profile = engine.get_profile(message.from_user.id, tg_name)
        if profile["is_owner"]:
            await message.answer(
                f"Voy, keldingmi, {profile['name']}? ❤️ Men seni kutib o'tirgandim-ku!\n"
                "Matn, rasm yoki ovozli xabar yuborsang hammasini tushunaman. Ovozli javobni boshqarish uchun /voice yoz.",
            )
            return
        await message.answer(
            f"Salom, {profile['name']}! Men Jishukaman 😉\n"
            "Buyruqlar ro'yxati uchun /help yoz.",
        )

    @dp.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer(
            "🏹 **Jishuka Bot buyruqlari (Admin-Only):**\n\n"
            "• `/start` — Suhbatni boshlash\n"
            "• `/profile` — Profiling, baza va ovoz holati\n"
            "• `/mood` — Jishuka kayfiyatini o'zgartirish\n"
            "• `/voice` — ElevenLabs ovozli javobni yoqish/o'chirish\n"
            "• `/voices` — ElevenLabs'dagi ovozlar ro'yxati\n"
            "• `/setvoice ID` — Boshqa ovozni (Voice ID) tanlash\n"
            "• `/admin` — Admin boshqaruv paneli\n"
            "• `/addadmin ID` — Yangi admin qo'shish\n"
            "• `/deladmin ID` — Adminni o'chirish\n"
            "• `/admins` — Adminlar ro'yxati\n"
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
        prof = engine.get_profile(message.from_user.id, tg_name)
        facts: dict[str, str] = prof["facts"]
        facts_lines = "\n".join(f"  - {k}: {v}" for k, v in facts.items()) if facts else "  (hali saqlangan fakt yo'q)"
        rank_display = "Sevgilisi & Asosiy Admin ❤️" if prof["is_owner"] else "Admin 🛡"
        voice_status = "Yoqilgan 🎙️" if _is_voice_enabled(engine, has_tts) else "O'chirilgan 🔇"
        await message.answer(
            f"🏹 **Profiling:**\n"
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

    @dp.message(Command("mood"))
    async def cmd_mood(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        await message.answer("Qaysi kayfiyatda gaplashaylik? Tanla:", reply_markup=_build_mood_keyboard())

    @dp.callback_query(F.data.startswith("mood:"))
    async def cb_mood(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        if not engine.is_admin(callback.from_user.id):
            await callback.answer("Ruxsat yo'q!", show_alert=True)
            return
        mood_key = callback.data.split(":", 1)[1]
        tg_name = callback.from_user.first_name or "Do'stim"
        if engine.set_mood(callback.from_user.id, mood_key, tg_name):
            label = MOODS[mood_key]["label"]
            await callback.answer("Kayfiyat yangilandi!")
            if callback.message:
                await callback.message.edit_text(f"Xo'p bo'ladi! Endi kayfiyatim: **{label}** 🏹", parse_mode="Markdown")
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
            await message.answer("🎙️ Ovozli javoblar **yoqildi**! Endi senga ovozim bilan javob beraman~", parse_mode="Markdown")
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

        sections: list[str] = []
        if gemini_tts is not None:
            g_lines = []
            for v in gemini_tts.list_voices():
                mark = "✅ " if provider == "gemini" and v["voice_id"] == active_gemini else "• "
                g_lines.append(f"{mark}**{v['name']}**\n  `{v['voice_id']}`")
            sections.append("🎙️ **Gemini TTS ovozlari (tavsiya etilgan, tabiiy hissiyot):**\n" + "\n".join(g_lines))

        if eleven_tts is not None:
            e_voices = await asyncio.to_thread(eleven_tts.list_voices, 10)
            if e_voices:
                e_lines = []
                for v in e_voices:
                    mark = "✅ " if provider == "elevenlabs" and v["voice_id"] == active_eleven else "• "
                    gender = f" ({v['gender']})" if v["gender"] else ""
                    e_lines.append(f"{mark}**{v['name']}**{gender}\n  `{v['voice_id']}`")
                sections.append("🎧 **ElevenLabs ovozlari:**\n" + "\n".join(e_lines))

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
        if voice_arg.lower() in gemini_voice_names:
            canonical = gemini_voice_names[voice_arg.lower()]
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
        engine.add_admin(target_id, message.from_user.id)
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
        if engine.remove_admin(target_id):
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
            _format_stats_text(engine, has_tts, cfg.tts_provider) + "\n\nKerakli bo'limni tanlang:",
            reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
            parse_mode="Markdown",
        )

    @dp.callback_query(F.data.startswith("admin:"))
    async def cb_admin(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        if not engine.is_admin(callback.from_user.id):
            await callback.answer("Ruxsat yo'q!", show_alert=True)
            return
        action = callback.data.split(":", 1)[1]
        if not callback.message:
            await callback.answer()
            return

        if action in {"stats", "refresh"}:
            await callback.answer("Yangilandi!" if action == "refresh" else None)
            await callback.message.edit_text(
                _format_stats_text(engine, has_tts, cfg.tts_provider) + "\n\nKerakli bo'limni tanlang:",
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
        elif action == "toggle_voice":
            if not has_tts:
                await callback.answer("TTS API kaliti yo'q!", show_alert=True)
                return
            currently_on = engine.get_setting("voice_enabled", "on") == "on"
            new_state = "off" if currently_on else "on"
            engine.set_setting("voice_enabled", new_state)
            await callback.answer("Ovoz yoqildi!" if new_state == "on" else "Ovoz o'chirildi!")
            await callback.message.edit_text(
                _format_stats_text(engine, has_tts, cfg.tts_provider) + "\n\nKerakli bo'limni tanlang:",
                reply_markup=_build_admin_keyboard(_is_voice_enabled(engine, has_tts)),
                parse_mode="Markdown",
            )
        elif action == "unknowns":
            await callback.answer()
            rows = engine.get_recent_unknowns(limit=10)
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
        await message.answer(_format_stats_text(engine, has_tts, cfg.tts_provider), parse_mode="Markdown")

    @dp.message(Command("broadcast"))
    async def cmd_broadcast(message: Message) -> None:
        if not await _check_access(message, engine) or not message.text:
            return
        text_to_send = message.text.partition(" ")[2].strip()
        if not text_to_send:
            await message.answer("Format: `/broadcast Yuboriladigan matn`", parse_mode="Markdown")
            return

        user_ids = engine.get_all_user_ids()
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

        engine.teach(pattern, response, message.from_user.id)
        await message.answer(
            f"Ajoyib! Yangi bilim xotiramga yozildi ✨\n• Savol: _{pattern}_\n• Javob: {response}",
            parse_mode="Markdown",
        )

    @dp.message(Command("unknowns"))
    async def cmd_unknowns(message: Message) -> None:
        if not await _check_access(message, engine):
            return
        rows = engine.get_recent_unknowns(limit=10)
        if not rows:
            await message.answer("Hozircha tushunilmagan xabarlar yo'q! 🎯")
            return
        lines = [f"• [{r['user_id']}] {r['text']}" for r in rows]
        await message.answer("Tushunilmagan oxirgi xabarlar (bularni `/teach` bilan o'rgatishingiz mumkin):\n\n" + "\n".join(lines))

    @dp.message(Command("reset"))
    async def cmd_reset(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user:
            return
        engine.reset(message.from_user.id)
        await message.answer("Xotiram tozalandi! Qani, boshidan tanishamiz — salom! 🏹")

    @dp.message(F.new_chat_members)
    async def handle_new_members(message: Message) -> None:
        if not message.from_user or not engine.is_admin(message.from_user.id):
            return
        if not message.new_chat_members:
            return
        names = [m.first_name for m in message.new_chat_members if not m.is_bot]
        if not names:
            return
        joined_str = ", ".join(names)
        await message.answer(
            f"Xush kelibsan, {joined_str}! 👋 Men Jishukaman. Gaplashmoqchi bo'lsang ismimni aytaver 😉"
        )

    @dp.message(F.photo)
    async def handle_photo(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.photo:
            return
        if not _should_reply_in_group(message, bot_id, bot_username):
            return
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        buf = io.BytesIO()
        await bot.download(message.photo[-1], destination=buf)
        tg_name = message.from_user.first_name or "Do'stim"
        caption = message.caption or ""
        is_group = _is_group_chat(message)
        reply_text = await asyncio.to_thread(
            engine.reply_media,
            message.from_user.id,
            tg_name,
            buf.getvalue(),
            "image/jpeg",
            caption,
            is_group,
        )
        await _send_jishuka_reply(message, reply_text, is_group)

    @dp.message(F.voice)
    async def handle_voice(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.voice:
            return
        if not _should_reply_in_group(message, bot_id, bot_username):
            return
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        buf = io.BytesIO()
        await bot.download(message.voice, destination=buf)
        tg_name = message.from_user.first_name or "Do'stim"
        is_group = _is_group_chat(message)
        reply_text = await asyncio.to_thread(
            engine.reply_media,
            message.from_user.id,
            tg_name,
            buf.getvalue(),
            "audio/ogg",
            "",
            is_group,
        )
        await _send_jishuka_reply(message, reply_text, is_group)

    @dp.message(F.text)
    async def handle_text(message: Message) -> None:
        if not await _check_access(message, engine) or not message.from_user or not message.text:
            return
        if not _should_reply_in_group(message, bot_id, bot_username):
            return
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        tg_name = message.from_user.first_name or "Do'stim"
        is_group = _is_group_chat(message)
        reply_text = await asyncio.to_thread(
            engine.reply,
            message.from_user.id,
            tg_name,
            message.text,
            is_group,
        )
        await _send_jishuka_reply(message, reply_text, is_group)

    runner: web.AppRunner | None = None
    if cfg.port is not None:
        runner = await _start_health_server(cfg.port)

    logger.info("Jishuka AI bot ishga tushmoqda...")
    try:
        await dp.start_polling(bot)
    finally:
        if runner is not None:
            await runner.cleanup()
        engine.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
