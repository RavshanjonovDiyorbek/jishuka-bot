"""Telegram bot entrypoint for Jishuka AI Roleplay Bot (aiogram v3, Multimodal, Group Mode, Admin Panel)."""

from __future__ import annotations

import asyncio
import io
import logging
import sys

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction, ChatType
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiohttp import web

from ai_engine import JishukaEngine
from ai_engine.knowledge import MOODS
from config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("jishuka-bot")


def _build_mood_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [InlineKeyboardButton(text=str(info["label"]), callback_data=f"mood:{key}")]
        for key, info in MOODS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def _build_admin_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="📊 Statistika", callback_data="admin:stats"),
                InlineKeyboardButton(text="❓ Tushunilmagan xabarlar", callback_data="admin:unknowns"),
            ],
            [
                InlineKeyboardButton(text="📢 E'lon yuborish (Broadcast)", callback_data="admin:broadcast_help"),
            ],
            [
                InlineKeyboardButton(text="🔄 Yangilash", callback_data="admin:refresh"),
            ],
        ]
    )


def _is_admin(user_id: int, admin_ids: set[int]) -> bool:
    return not admin_ids or user_id in admin_ids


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


def _format_stats_text(engine: JishukaEngine) -> str:
    stats = engine.get_stats()
    ai_mode = f"Gemini ({engine.gemini.model})" if engine.gemini else "Lokal NLP"
    return (
        "📊 **Jishuka Bot Statistikasi:**\n\n"
        f"• Jami foydalanuvchilar: **{stats['total_users']}**\n"
        f"• Jami xabarlar: **{stats['total_messages']}**\n"
        f"• Oxirgi 24 soatdagi xabarlar: **{stats['messages_24h']}**\n"
        f"• `/teach` orqali o‘rgatilganlar: **{stats['total_learned']}**\n"
        f"• Ma'lumotlar bazasi: **{stats['db_backend']}**\n"
        f"• AI rejimi: **{ai_mode}**"
    )


async def _start_health_server(port: int) -> web.AppRunner:
    """Start a lightweight HTTP healthcheck endpoint for Render Web Services."""
    app = web.Application()

    async def handle_root(_request: web.Request) -> web.Response:
        return web.Response(text="Jishuka Bot is running!")

    app.router.add_get("/", handle_root)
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
    bot = Bot(token=cfg.bot_token)
    dp = Dispatcher()

    bot_me = await bot.get_me()
    bot_id = bot_me.id
    bot_username = (bot_me.username or "").lower()
    logger.info("Bot authenticated as @%s (id=%s)", bot_username, bot_id)

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        profile = engine.get_profile(message.from_user.id, tg_name)
        if profile["is_owner"]:
            await message.answer(
                f"Voy, keldingmi, {profile['name']}? ❤️ Men seni kutib o'tirgandim-ku!\n"
                "Menga matn, rasm yoki ovozli xabar yuborsang ham hammasini tushunaman. Qani, nima gaplar?",
            )
            return
        await message.answer(
            f"Salom, {profile['name']}! Men Jishukaman 😉\n"
            "Menga oddiy yozishing, rasm tashlashing yoki ovozli xabar yuborishing mumkin — hammasiga javob beraman.\n\n"
            "Buyruqlar ro'yxati uchun /help yoz.",
        )

    @dp.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        text = (
            "🏹 **Jishuka Bot buyruqlari:**\n\n"
            "• `/start` — Suhbatni boshlash\n"
            "• `/profile` — Profiling, maqom va xotiradagi faktlar\n"
            "• `/mood` — Jishuka kayfiyatini o'zgartirish\n"
            "• `/reset` — Suhbat xotirasini tozalash\n\n"
            "💡 **Imkoniyatlar:** Matn, rasm (Vision) va ovozli xabarlarni (Voice) tushunadi. "
            "Guruhlarda esa `Jishuka` deb chaqirsangiz yoki xabariga reply qilsangiz javob beradi."
        )
        if message.from_user and _is_admin(message.from_user.id, cfg.admin_ids):
            text += (
                "\n\n🛡 **Admin buyruqlari:**\n"
                "• `/admin` — Admin boshqaruv paneli\n"
                "• `/stats` — Statistika\n"
                "• `/teach savol | javob` — Yangi javob o'rgatish\n"
                "• `/unknowns` — Tushunilmagan xabarlar\n"
                "• `/broadcast matn` — Hamma foydalanuvchiga xabar yuborish"
            )
        await message.answer(text, parse_mode="Markdown")

    @dp.message(Command("profile"))
    async def cmd_profile(message: Message) -> None:
        if not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        prof = engine.get_profile(message.from_user.id, tg_name)
        facts: dict[str, str] = prof["facts"]
        facts_lines = "\n".join(f"  - {k}: {v}" for k, v in facts.items()) if facts else "  (hali saqlangan fakt yo'q)"
        rank_display = "Sevgilisi & Admin ❤️" if prof["is_owner"] else f"{prof['rank']} ({prof['affinity']}/100)"
        await message.answer(
            f"🏹 **Profiling:**\n"
            f"• Ism: {prof['name']}\n"
            f"• Maqom: {rank_display}\n"
            f"• Kayfiyat: {prof['mood_label']}\n"
            f"• AI rejimi: {prof['ai_mode']}\n"
            f"• Baza: {prof['db_backend']}\n"
            f"• Jami xabarlar: {prof['message_count']}\n"
            f"• Eslab qolingan faktlar:\n{facts_lines}",
            parse_mode="Markdown",
        )

    @dp.message(Command("mood"))
    async def cmd_mood(message: Message) -> None:
        await message.answer("Qaysi kayfiyatda gaplashaylik? Tanla:", reply_markup=_build_mood_keyboard())

    @dp.callback_query(F.data.startswith("mood:"))
    async def cb_mood(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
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

    @dp.message(Command("admin"))
    async def cmd_admin(message: Message) -> None:
        if not message.from_user or not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Bu bo'lim faqat admin uchun 🔒")
            return
        await message.answer(
            _format_stats_text(engine) + "\n\nKerakli bo'limni tanlang:",
            reply_markup=_build_admin_keyboard(),
            parse_mode="Markdown",
        )

    @dp.callback_query(F.data.startswith("admin:"))
    async def cb_admin(callback: CallbackQuery) -> None:
        if not callback.from_user or not callback.data:
            return
        if not _is_admin(callback.from_user.id, cfg.admin_ids):
            await callback.answer("Ruxsat yo'q!", show_alert=True)
            return
        action = callback.data.split(":", 1)[1]
        if not callback.message:
            await callback.answer()
            return

        if action in {"stats", "refresh"}:
            await callback.answer("Yangilandi!" if action == "refresh" else None)
            await callback.message.edit_text(
                _format_stats_text(engine) + "\n\nKerakli bo'limni tanlang:",
                reply_markup=_build_admin_keyboard(),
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
            await callback.message.edit_text(txt, reply_markup=_build_admin_keyboard(), parse_mode="Markdown")
        elif action == "broadcast_help":
            await callback.answer()
            await callback.message.edit_text(
                "📢 **Barcha foydalanuvchilarga xabar yuborish:**\n\n"
                "Buyruqni quyidagicha yozing:\n"
                "`/broadcast Hammaga salom! Bugun botimizda yangiliklar bor.`",
                reply_markup=_build_admin_keyboard(),
                parse_mode="Markdown",
            )
        else:
            await callback.answer()

    @dp.message(Command("stats"))
    async def cmd_stats(message: Message) -> None:
        if not message.from_user or not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Bu buyruq faqat admin uchun 🔒")
            return
        await message.answer(_format_stats_text(engine), parse_mode="Markdown")

    @dp.message(Command("broadcast"))
    async def cmd_broadcast(message: Message) -> None:
        if not message.from_user or not message.text:
            return
        if not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Bu buyruq faqat admin uchun 🔒")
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
        if not message.from_user or not message.text:
            return
        if not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Kechirasiz, yangi javob o'rgatish faqat adminlar uchun ruxsat etilgan 🏹")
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
        if not message.from_user:
            return
        if not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Bu buyruq faqat adminlar uchun.")
            return
        rows = engine.get_recent_unknowns(limit=10)
        if not rows:
            await message.answer("Hozircha tushunilmagan xabarlar yo'q! 🎯")
            return
        lines = [f"• [{r['user_id']}] {r['text']}" for r in rows]
        await message.answer("Tushunilmagan oxirgi xabarlar (bularni `/teach` bilan o'rgatishingiz mumkin):\n\n" + "\n".join(lines))

    @dp.message(Command("reset"))
    async def cmd_reset(message: Message) -> None:
        if not message.from_user:
            return
        engine.reset(message.from_user.id)
        await message.answer("Xotiram tozalandi! Qani, boshidan tanishamiz — salom! 🏹")

    @dp.message(F.new_chat_members)
    async def handle_new_members(message: Message) -> None:
        if not message.new_chat_members:
            return
        names = [m.first_name for m in message.new_chat_members if not m.is_bot]
        if not names:
            return
        joined_str = ", ".join(names)
        await message.answer(
            f"Xush kelibsan, {joined_str}! 👋 Men Jishukaman. Guruhda zerikmaysan deb umid qilaman — gaplashmoqchi bo'lsang ismimni aytaver 😉"
        )

    @dp.message(F.photo)
    async def handle_photo(message: Message) -> None:
        if not message.from_user or not message.photo:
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
        await message.reply(reply_text) if is_group else await message.answer(reply_text)

    @dp.message(F.voice)
    async def handle_voice(message: Message) -> None:
        if not message.from_user or not message.voice:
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
        await message.reply(reply_text) if is_group else await message.answer(reply_text)

    @dp.message(F.text)
    async def handle_text(message: Message) -> None:
        if not message.from_user or not message.text:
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
        await message.reply(reply_text) if is_group else await message.answer(reply_text)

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
