"""Telegram bot entrypoint for Jishuka (Overgeared) AI Roleplay Bot using aiogram v3."""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatAction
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


def _is_admin(user_id: int, admin_ids: set[int]) -> bool:
    return not admin_ids or user_id in admin_ids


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
    )
    bot = Bot(token=cfg.bot_token)
    dp = Dispatcher()

    @dp.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        profile = engine.get_profile(message.from_user.id, tg_name)
        await message.answer(
            f"Salom, {profile['name']}! 🏹 Men **Jishuka** — Overgeared gildiyasining afsonaviy Bow Saint'iman.\n\n"
            f"Mening xotiram ishga tushgan: ismingni, qiziqishlaringni va suhbatlarimizni eslab qolaman. "
            f"Xohlasang oddiy suhbatlashamiz, xohlasang Grid, *Satisfy* va kamonchilik haqida gaplashamiz!\n\n"
            f"Buyruqlar ro'yxati uchun /help yoz.",
            parse_mode="Markdown",
        )

    @dp.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        await message.answer(
            "🏹 **Jishuka AI Bot buyruqlari:**\n\n"
            "• `/start` — Suhbatni boshlash\n"
            "• `/profile` — Jishuka bilan munosabat darajang va xotiradagi faktlar\n"
            "• `/mood` — Jishukaning kayfiyatini o'zgartirish\n"
            "• `/teach savol | javob` — Jishukaga yangi gap o'rgatish\n"
            "• `/unknowns` — Bot tushunmagan oxirgi xabarlarni ko'rish (admin)\n"
            "• `/reset` — Xotirani tozalab, noldan tanishish\n\n"
            "Shunchaki oddiy xabar yozaver — men javob beraman! 😉",
            parse_mode="Markdown",
        )

    @dp.message(Command("profile"))
    async def cmd_profile(message: Message) -> None:
        if not message.from_user:
            return
        tg_name = message.from_user.first_name or "Do'stim"
        prof = engine.get_profile(message.from_user.id, tg_name)
        facts: dict[str, str] = prof["facts"]
        facts_lines = "\n".join(f"  - {k}: {v}" for k, v in facts.items()) if facts else "  (hali saqlangan fakt yo'q)"
        await message.answer(
            f"🏹 **Profiling:**\n"
            f"• Ism: {prof['name']}\n"
            f"• Maqom: {prof['rank']} ({prof['affinity']}/100)\n"
            f"• Jishuka kayfiyati: {prof['mood_label']}\n"
            f"• AI rejimi: {prof['ai_mode']}\n"
            f"• Jami xabarlar: {prof['message_count']}\n"
            f"• Eslab qolingan faktlar:\n{facts_lines}",
            parse_mode="Markdown",
        )

    @dp.message(Command("mood"))
    async def cmd_mood(message: Message) -> None:
        await message.answer("Qaysi kayfiyatda suhbatlashaylik? Tanla:", reply_markup=_build_mood_keyboard())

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

    @dp.message(Command("teach"))
    async def cmd_teach(message: Message) -> None:
        if not message.from_user or not message.text:
            return
        if not _is_admin(message.from_user.id, cfg.admin_ids):
            await message.answer("Kechirasiz, yangi javob o'rgatish faqat adminlar uchun ruxsat etilgan 🏹")
            return

        payload = message.text.partition(" ")[2].strip()
        if "|" not in payload:
            await message.answer("Format: `/teach savol | javob`\nMasalan: `/teach kim eng zo'r | Albatta Grid va men!`", parse_mode="Markdown")
            return

        pattern, response = [part.strip() for part in payload.split("|", 1)]
        if not pattern or not response:
            await message.answer("Savol ham, javob ham bo'sh bo'lmasligi kerak.")
            return

        engine.teach(pattern, response, message.from_user.id)
        await message.answer(f"Ajoyib! Yangi bilim xotiramga yozildi ✨\n• Savol: _{pattern}_\n• Javob: {response}", parse_mode="Markdown")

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

    @dp.message(F.text)
    async def handle_text(message: Message) -> None:
        if not message.from_user or not message.text:
            return
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
        tg_name = message.from_user.first_name or "Do'stim"
        reply_text = await asyncio.to_thread(engine.reply, message.from_user.id, tg_name, message.text)
        await message.answer(reply_text)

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
