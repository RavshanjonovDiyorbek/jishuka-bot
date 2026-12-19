"""Unit tests for admin-only managed channels, auto-commenter, and daily 23:59 AI news."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

from ai_engine import JishukaEngine
from ai_engine.proactive import ProactiveEngine
from ai_engine.web_tools import _parse_rss_items
from config import Config


class ChannelsAndNewsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="jishuka_ch_test_")
        self.db_path = os.path.join(self.tmp_dir, "test.db")
        self.engine = JishukaEngine(self.db_path, owner_ids={8822727448}, timezone="Asia/Tashkent")

    def tearDown(self) -> None:
        self.engine.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_managed_channels_crud_and_flags(self) -> None:
        self.assertEqual(self.engine.list_managed_channels(), [])
        self.assertFalse(self.engine.is_managed_channel(-100111222333))

        self.engine.add_managed_channel(
            chat_id=-100111222333,
            title="Zeno AI Kanal",
            username="zeno_ai",
            chat_type="channel",
            added_by=8822727448,
        )
        self.engine.add_managed_channel(
            chat_id=-100444555666,
            title="Zeno Guruh",
            username="",
            chat_type="group",
            added_by=8822727448,
        )

        self.assertTrue(self.engine.is_managed_channel(-100111222333, require_auto_comment=True))
        channels_only = self.engine.list_managed_channels("channel")
        self.assertEqual(len(channels_only), 1)
        self.assertEqual(channels_only[0]["title"], "Zeno AI Kanal")

        # Toggle auto_comment off -> require_auto_comment=True returns False, require_auto_comment=False returns True
        self.engine.update_managed_channel_flags(-100111222333, auto_comment=0, news_enabled=0)
        self.assertFalse(self.engine.is_managed_channel(-100111222333, require_auto_comment=True))
        self.assertTrue(self.engine.is_managed_channel(-100111222333, require_auto_comment=False))
        ch = self.engine.get_managed_channel(-100111222333)
        self.assertIsNotNone(ch)
        assert ch is not None
        self.assertEqual(int(ch["news_enabled"]), 0)

        self.assertTrue(self.engine.remove_managed_channel(-100111222333))
        self.assertFalse(self.engine.remove_managed_channel(-100111222333))

    def test_generate_channel_comment_strips_tags(self) -> None:
        stub = MagicMock()
        stub.generate_reply.return_value = (
            "[mood:playful] [react:🔥] Zo'r fikr ekan! <voice>Zo'r fikr ekan-ku!</voice>"
        )
        self.engine.gemini = stub

        comment = self.engine.generate_channel_comment("Bugun Gemini 3.5 chiqdi!", channel_title="Tech Kanal")
        self.assertEqual(comment, "Zo'r fikr ekan!")
        stub.generate_reply.assert_called_once()

    def test_generate_channel_comment_rich_multimodal_and_sticker(self) -> None:
        self.engine.add_sticker("laugh", "CAACAgIAAxkBAAI_gif", 8822727448, media_type="animation")
        stub = MagicMock()
        stub.generate_reply.return_value = (
            "[mood:playful] [react:😂] [sticker:laugh] Voy, bu GIF rosa kulgili chiqibdi-ku!\n"
            "<voice>Voooy, bu GIF rosa kulgili chiqibdi-ku!</voice>"
        )
        self.engine.gemini = stub

        res = self.engine.generate_channel_comment_rich(
            post_text="",
            channel_title="Zeno Kanal",
            media_bytes=b"fake-gif",
            media_mime="video/mp4",
            media_kind="gif",
            voice_mode="on",
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.mood, "playful")
        self.assertEqual(res.reaction, "😂")
        self.assertEqual(res.sticker_tag, "laugh")
        self.assertTrue(res.send_voice)
        self.assertIn("GIF rosa kulgili", res.text)
        _, _, user_prompt = stub.generate_reply.call_args.args[:3]
        self.assertIn("GIF animatsiya", user_prompt)
        self.assertEqual(stub.generate_reply.call_args.kwargs.get("media_bytes"), b"fake-gif")
        self.assertEqual(stub.generate_reply.call_args.kwargs.get("media_mime"), "video/mp4")

    def test_generate_daily_ai_news_uses_grounded_text(self) -> None:
        stub = MagicMock()
        stub.generate_grounded_text.return_value = (
            "🚀 Kunlik AI & Google Yangiliklari — 2026-12-09\n\n"
            "🌐 Google & Antigravity: yangi yangilanish!\n"
            "🤖 AI olami: yangi modellar!"
        )
        self.engine.gemini = stub

        fake_headlines = [
            {
                "section": "Google & Antigravity",
                "title": "Google Antigravity 2.0 release",
                "pub_date": "Wed, 09 Dec 2026",
                "source": "Google Blog",
                "link": "https://blog.google",
            }
        ]
        with patch("ai_engine.engine.fetch_daily_ai_news_headlines", return_value=fake_headlines):
            digest = self.engine.generate_daily_ai_news("2026-12-09")

        self.assertIsNotNone(digest)
        assert digest is not None
        self.assertIn("2026-12-09", digest)
        self.assertIn("Antigravity", digest)
        stub.generate_grounded_text.assert_called_once()
        _, user_prompt = stub.generate_grounded_text.call_args.args[:2]
        self.assertIn("2026-12-09", user_prompt)
        self.assertIn("Google Antigravity 2.0 release", user_prompt)
        self.assertFalse(stub.generate_grounded_text.call_args.kwargs.get("use_search_tool", True))

    def test_parse_rss_items_extracts_titles_and_handles_invalid_xml(self) -> None:
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>Google Gemini 3.5 Flash launched</title>
            <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate>
            <source>Google AI</source>
            <link>https://blog.google/ai</link>
          </item>
        </channel></rss>"""
        items = _parse_rss_items(sample_xml, "Google & Antigravity")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Google Gemini 3.5 Flash launched")
        self.assertEqual(items[0]["source"], "Google AI")
        self.assertEqual(_parse_rss_items("<broken", "Test"), [])

    def test_daily_news_scheduler_2359_and_no_double_post(self) -> None:
        self.engine.add_managed_channel(
            chat_id=-100999888777,
            title="Mening Kanalim",
            username="mening_kanalim",
            chat_type="channel",
            added_by=8822727448,
        )
        stub = MagicMock()
        stub.generate_grounded_text.return_value = "🚀 Kunlik AI yangiliklari tayyor!"
        self.engine.gemini = stub

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        cfg = Config(
            bot_token="fake",
            admin_ids={8822727448},
            db_path=self.db_path,
            database_url="",
            gemini_api_key="fake",
            gemini_api_keys=("fake",),
            gemini_model="gemini-3.5-flash",
            tts_provider="gemini",
            gemini_tts_voice="Aoede",
            elevenlabs_api_key="",
            elevenlabs_voice_id="",
            elevenlabs_model="",
            kotib_api_key="",
            kotib_voice="",
            fish_api_key="",
            fish_voice_id="",
            dashboard_token="",
            webhook_url="",
            webhook_secret="",
            timezone="Asia/Tashkent",
            voice_mode="auto",
            proactive_enabled=True,
            port=None,
        )
        proactive = ProactiveEngine(self.engine, mock_bot, None, None, cfg)
        tz = ZoneInfo("Asia/Tashkent")

        async def _run() -> None:
            # 22:00 local -> should NOT publish
            dt_2200 = datetime(2026, 12, 9, 22, 0, tzinfo=tz)
            sent_22 = await proactive._check_daily_news_unlocked(dt_2200)
            self.assertEqual(sent_22, 0)
            mock_bot.send_message.assert_not_called()

            # 23:59 local -> should publish once
            dt_2359 = datetime(2026, 12, 9, 23, 59, tzinfo=tz)
            sent_2359 = await proactive._check_daily_news_unlocked(dt_2359)
            self.assertEqual(sent_2359, 1)
            mock_bot.send_message.assert_called_once()
            self.assertEqual(self.engine.get_setting("last_ai_news_date"), "2026-12-09")

            # Running again at 00:02 next day -> already published for 2026-12-09, no duplicate
            dt_0002 = datetime(2026, 12, 10, 0, 2, tzinfo=tz)
            sent_0002 = await proactive._check_daily_news_unlocked(dt_0002)
            self.assertEqual(sent_0002, 0)
            self.assertEqual(mock_bot.send_message.call_count, 1)

            # Manual /ainews on 2026-12-10 must NOT block the scheduled 23:59 post for 2026-12-10
            sent_manual, total_manual, _ = await proactive.publish_ai_news_now()
            self.assertEqual((sent_manual, total_manual), (1, 1))
            self.assertEqual(self.engine.get_setting("last_ai_news_date"), "2026-12-09")

            # Late wake-up at 00:15 on 2026-12-11 (inside 00:30 grace window) -> publishes 2026-12-10 once
            dt_0015 = datetime(2026, 12, 11, 0, 15, tzinfo=tz)
            sent_0015 = await proactive._check_daily_news_unlocked(dt_0015)
            self.assertEqual(sent_0015, 1)
            self.assertEqual(self.engine.get_setting("last_ai_news_date"), "2026-12-10")

            # Calling again at 00:20 -> no duplicate
            dt_0020 = datetime(2026, 12, 11, 0, 20, tzinfo=tz)
            sent_0020 = await proactive._check_daily_news_unlocked(dt_0020)
            self.assertEqual(sent_0020, 0)

            # Late wake-up at 01:30 on 2026-12-12 (inside < 02:00 catch-up window) -> publishes 2026-12-11 once
            dt_0130 = datetime(2026, 12, 12, 1, 30, tzinfo=tz)
            sent_0130 = await proactive._check_daily_news_unlocked(dt_0130)
            self.assertEqual(sent_0130, 1)
            self.assertEqual(self.engine.get_setting("last_ai_news_date"), "2026-12-11")

            # Outside catch-up window at 02:05 on 2026-12-13 -> should NOT publish
            dt_0205 = datetime(2026, 12, 13, 2, 5, tzinfo=tz)
            sent_0205 = await proactive._check_daily_news_unlocked(dt_0205)
            self.assertEqual(sent_0205, 0)
            self.assertEqual(self.engine.get_setting("last_ai_news_date"), "2026-12-11")

        with patch("ai_engine.engine.fetch_daily_ai_news_headlines", return_value=[]):
            asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
