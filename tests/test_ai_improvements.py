"""Unit tests verifying P0/P1/P2 AI quality improvements across engine, clients, memory, guard, NLP, and news."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx

from ai_engine import JishukaEngine
from ai_engine.emotion import is_night_time
from ai_engine.gemini_client import GeminiClient, build_system_prompt
from ai_engine.guard import dedupe_opener, sanitize_uzbek_reply
from ai_engine.nlp import analyze_sentiment, deep_stem_uz, extract_facts
from ai_engine.tts import GeminiTTS, to_tashkent_spoken
from ai_engine.web_tools import _parse_rss_items, filter_fresh_headlines, headline_dedup_key, needs_web_search
from ai_engine.zanslab_client import ZanslabClient
from tests.eval_persona import run_offline_eval


class AIImprovementsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="jishuka_ai_imp_")
        self.db_path = os.path.join(self.tmp_dir, "test.db")
        self.engine = JishukaEngine(self.db_path, owner_ids={8822727448}, timezone="Asia/Tashkent")

    def tearDown(self) -> None:
        self.engine.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_zanslab_memory_schema_and_engine_compat(self) -> None:
        client = ZanslabClient("sk-test")
        captured_prompts: list[str] = []

        def fake_post(messages, **kwargs):
            captured_prompts.append(messages[0]["content"])
            return json.dumps(
                {
                    "facts": {"job": "dasturchi"},
                    "events": [{"event_text": "Ertaga intervyu", "follow_up_at": None}],
                    "inside_jokes": [{"trigger": "lagmon,kofe", "lore": "Kofe o'rniga lag'mon buyurtma qilgan"}],
                    "summary": "Suhbat iliq o'tdi.",
                }
            )

        try:
            with patch.object(client, "_post_chat_completions", side_effect=fake_post):
                delta = client.extract_memory_delta(
                    [{"role": "user", "text": "Ertaga intervyum bor"}], {}, ""
                )
            self.assertIsNotNone(delta)
            assert delta is not None
            self.assertIn("events", delta)
            self.assertIn("inside_jokes", delta)
            self.assertIn('"events"', captured_prompts[0])
            self.assertIn('"inside_jokes"', captured_prompts[0])
        finally:
            client.close()

        # Engine must accept both canonical 'events' and legacy 'episodic_events'
        stub = MagicMock()
        stub.model = "mock"
        stub.embed_text.return_value = None
        stub.extract_memory_delta.return_value = {
            "facts": {"city": "Toshkent"},
            "episodic_events": [{"event": "Shanba kuni futbol", "follow_up_at": None}],
            "inside_jokes": [{"trigger": "choy,osh", "lore": "Choyni unutib qo'ydi"}],
            "summary": "Qisqa xulosa",
        }
        self.engine.gemini = stub
        self.engine.memory.add_message(1, "user", "Shanba kuni futbolga boraman", "gemini", chat_id=1)
        self.engine.refresh_memory_background(1, chat_id=1)
        overview = self.engine.get_memories_overview(1)
        self.assertEqual(overview["facts"].get("city"), "Toshkent")
        self.assertEqual(overview["summary"], "Qisqa xulosa")
        self.assertTrue(any("futbol" in e["event_text"] for e in overview["episodic"]))
        self.assertEqual(len(self.engine.memory.get_relevant_lore(1, "bugun choy ichamizmi")), 1)

    def test_search_keywords_precision_and_no_cooldown_wipe(self) -> None:
        self.assertFalse(needs_web_search("Bugun kayfiyatim juda zo'r!"))
        self.assertFalse(needs_web_search("Kecha kech uxlab qoldim"))
        self.assertTrue(needs_web_search("Bugun Toshkentda ob-havo qanday?"))
        self.assertTrue(needs_web_search("Dollar kursi necha pul?"))
        self.assertTrue(needs_web_search("Internetdan yangi telefon narxini qidir"))

        client = GeminiClient(["key1", "key2"], model="gemini-3.5-flash-lite")
        mock_http = MagicMock()
        call_count = {"n": 0}

        def fake_post(url: str, **kwargs):
            call_count["n"] += 1
            payload = kwargs.get("json") or {}
            if payload.get("tools"):
                return MagicMock(status_code=429, text="quota exceeded", json=lambda: {})
            return MagicMock(
                status_code=200,
                text="ok",
                json=lambda: {"candidates": [{"content": {"parts": [{"text": "Salom!"}]}}]},
            )

        mock_http.post.side_effect = fake_post
        client._client.close()
        client._client = mock_http
        try:
            reply = client.generate_reply("sys", [], "ob-havo qanday?", use_google_search=True)
            self.assertEqual(reply, "Salom!")
            # Both keys hit 429 during grounded call; cooldowns must NOT be wiped
            self.assertEqual(client.key_pool_stats()["healthy"], 0)
        finally:
            client.close()

    def test_tts_buggy_swap_removed_and_sentence_truncation(self) -> None:
        spoken = to_tashkent_spoken("ozgina shirin so'zlarim bilan kayfiyatingni ko'taraman")
        self.assertIn("shirin so'zlarim", spoken.lower())
        self.assertNotEqual(spoken.strip().lower(), "hozi kayfiyatingni ko'taraman")

        gtts = GeminiTTS("fake-key", "Aoede")
        try:
            long_text = (
                "Rostanmi, bugun judayam chiroyli kun bo'ldi-ku a! "
                "Man ertalabdan beri kofe ichib, musiqa eshitib, hamma ishlani bitirib qo'ydim. "
                + "Bu juda uzun davom etadigan qo'shimcha jumla bo'lib, ovoz limiti ichiga sig'masligi kerak va oxiri kesilishi shart. " * 2
            )
            prompt = gtts._prepare_prompt(long_text, "playful", is_owner=True)
            transcript_part = prompt.split("#### TRANSCRIPT\n", 1)[1].strip()
            self.assertLessEqual(len(transcript_part), 240)
            self.assertTrue(transcript_part.endswith((".", "!", "?")))
            self.assertFalse(transcript_part.endswith("..."))
        finally:
            gtts.close()

    def test_history_skips_gemini_unavailable_and_formats_group_speaker(self) -> None:
        client = GeminiClient("key1", model="gemini-3.5-flash-lite")
        captured: dict = {}

        def fake_post(url: str, **kwargs):
            captured["contents"] = kwargs["json"]["contents"]
            return MagicMock(
                status_code=200,
                text="ok",
                json=lambda: {"candidates": [{"content": {"parts": [{"text": "Salom!"}]}}]},
            )

        client._client.close()
        client._client = MagicMock(post=MagicMock(side_effect=fake_post))
        try:
            history = [
                {"role": "user", "text": "Birinchi xabar", "intent": "gemini", "speaker": "Ali"},
                {"role": "user", "text": "Xatoga tushgan xabar", "intent": "gemini_unavailable", "speaker": "Ali"},
                {"role": "bot", "text": "Salom Ali!", "intent": "gemini"},
                {"role": "user", "text": "Ikkinchi xabar", "intent": "gemini", "speaker": "Vali"},
            ]
            client.generate_reply("sys", history, "Nima gap?")
            contents = captured["contents"]
            joined = json.dumps(contents, ensure_ascii=False)
            self.assertNotIn("Xatoga tushgan xabar", joined)
            self.assertIn("Ali: Birinchi xabar", joined)
            self.assertIn("Vali: Ikkinchi xabar", joined)
        finally:
            client.close()

    def test_reply_media_rich_parity_and_caption_sentiment(self) -> None:
        self.engine.memory.add_shared_lore(10, "mushuk", "Kofeni mushuk to'kkan edi")
        self.engine.memory.add_message(10, "user", "Oldin mushukim bilan parkda yuruvdim", "gemini", chat_id=10)
        self.engine.memory.add_message(10, "bot", "Voy, qanaqa shirin!", "gemini", chat_id=10)

        captured_sys: list[str] = []
        stub = MagicMock()
        stub.model = "gemini-3.5-flash-lite"

        def fake_gen(sys_p, history, user_t, **kwargs):
            captured_sys.append(sys_p)
            return "[mood:annoyed] Voy, nimaga asab bo'lding?"

        stub.generate_reply.side_effect = fake_gen
        self.engine.gemini = stub

        before = self.engine.memory.get_or_create_user(10, "Tester")
        old_val = float(before.get("valence") if before.get("valence") is not None else 0.3)

        res = self.engine.reply_media_rich(
            10,
            "Tester",
            b"img",
            "image/jpeg",
            caption="Bu mushuk juda yomon, eslaysanmi oldin parkda?",
            chat_id=10,
            reply_context="Jishuka: Bugun qanday o'tdi?",
        )
        # Opener "Voy," matches previous bot reply "Voy, qanaqa shirin!" -> deduped
        self.assertFalse(res.text.startswith("Voy,"))
        self.assertIn("Kofeni mushuk to'kkan edi", captured_sys[0])
        self.assertIn("parkda yuruvdim", captured_sys[0])
        self.assertIn("Bugun qanday o'tdi?", captured_sys[0])
        self.assertIn("Asia/Tashkent", captured_sys[0])
        # Negative caption must lower valence (not hardcode positive!)
        after = self.engine.memory.get_or_create_user(10, "Tester")
        self.assertLess(float(after["valence"]), old_val)

    def test_voice_anti_streak_night_and_code_guard(self) -> None:
        self.assertFalse(
            self.engine.should_send_voice("```python\nprint(1)\n```" + " x" * 20, "warm", False, "auto")
        )
        with patch("ai_engine.engine.random.random", return_value=0.9):
            self.assertFalse(
                self.engine.should_send_voice(
                    "Seni juda sog'inib ketdim-ku jonim!", "flirty", False, "auto", recent_was_voice=True
                )
            )
            self.assertFalse(
                self.engine.should_send_voice(
                    "Seni juda sog'inib ketdim-ku jonim!", "flirty", False, "auto", is_night=True
                )
            )
        from datetime import datetime, timezone

        night = datetime(2026, 12, 25, 20, 30, tzinfo=timezone.utc)  # 01:30 Tashkent
        day = datetime(2026, 12, 25, 9, 30, tzinfo=timezone.utc)  # 14:30 Tashkent
        self.assertTrue(is_night_time("Asia/Tashkent", night))
        self.assertFalse(is_night_time("Asia/Tashkent", day))

    def test_guard_and_nlp_improvements(self) -> None:
        cleaned = sanitize_uzbek_reply("Asalim, nimani etvopsan? [giggles] Nega qulyapsanmi? O'zım yaxshıman.")
        self.assertFalse(cleaned.lower().startswith("asalim"))
        self.assertIn("etvossan", cleaned)
        self.assertIn("kulyapsanmi", cleaned)
        self.assertNotIn("ı", cleaned)
        self.assertNotIn("[giggles]", cleaned)

        self.assertEqual(
            dedupe_opener("Albatta, manimcha ham shunaqa zo'r fikr!", ["Albatta, tayyorman!"]),
            "Manimcha ham shunaqa zo'r fikr!",
        )

        # Negation + Cyrillic + slang sentiment
        self.assertEqual(analyze_sentiment("Yaxshi emas, menga yoqmayapti")[0], "negative")
        self.assertEqual(analyze_sentiment("Xafa emasman va charchamadim")[0], "neutral")
        self.assertEqual(analyze_sentiment("Sen yomon emassan")[0], "neutral")
        self.assertEqual(analyze_sentiment("Жоним, сени соғиндим")[0], "flirty")
        self.assertEqual(analyze_sentiment("Bomba chiqibdi, gap yo'q!")[0], "positive")
        self.assertEqual(extract_facts("Менинг исмим Диёр, ёшим 21"), {"name": "Диёр", "age": "21"})
        self.assertEqual(deep_stem_uz("kofemizni"), "kofe")

    def test_group_history_stemmed_search_semantic_recall_and_urgent_refresh(self) -> None:
        self.engine.memory.get_or_create_user(1, "Ali")
        self.engine.memory.get_or_create_user(2, "Vali")
        self.engine.memory.add_message(1, "user", "Salom hamma", "gemini", chat_id=-10055)
        self.engine.memory.add_message(2, "user", "Bugun kofemizni birga ichamizmi?", "gemini", chat_id=-10055)

        group_hist = self.engine.memory.get_recent_group_messages(-10055, limit=10)
        self.assertEqual(len(group_hist), 2)
        self.assertEqual(group_hist[0]["speaker"], "Ali")
        self.assertEqual(group_hist[1]["speaker"], "Vali")

        # Agglutinative Uzbek stem recall: 'kofe' matches 'kofemizni'
        hits = self.engine.search_memory("kofe", user_id=2, limit=5)
        self.assertEqual(len(hits), 1)
        self.assertIn("kofemizni", hits[0]["text"])

        # Semantic embedding recall
        rows = self.engine.memory.get_recent_messages_with_ids(2, limit=5, chat_id=-10055)
        mid = int(rows[-1]["id"])
        self.engine.memory.upsert_message_vector(2, mid, [0.9, 0.1, 0.0])
        sem = self.engine.memory.semantic_search_messages(2, [0.88, 0.12, 0.0], limit=3)
        self.assertEqual(len(sem), 1)
        self.assertEqual(int(sem[0]["id"]), mid)

        # reset_user clears vectors too
        self.engine.reset(2)
        self.assertEqual(self.engine.memory.semantic_search_messages(2, [0.9, 0.1, 0.0], limit=3), [])

        # Urgent memory refresh triggers before message_count % 6
        self.assertTrue(self.engine.needs_memory_refresh("Ertaga imtihonim bor", 1))
        self.assertFalse(self.engine.needs_memory_refresh("Hahaha zo'r ekan", 1))
        self.assertTrue(self.engine.needs_memory_refresh("odd", 6))

    def test_rss_snippet_and_news_dedup_commit(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>Google Gemini 4 Preview</title>
            <description><![CDATA[<p>Faster <b>multimodal</b> reasoning and long context updates.</p>]]></description>
            <pubDate>Fri, 25 Dec 2026 10:00:00 GMT</pubDate>
            <source>Google Blog</source>
            <link>https://blog.google/gemini-4</link>
          </item>
        </channel></rss>"""
        parsed = _parse_rss_items(xml, "Google & Antigravity")
        self.assertEqual(len(parsed), 1)
        self.assertIn("multimodal", parsed[0]["snippet"])
        self.assertNotIn("<p>", parsed[0]["snippet"])

        fresh = filter_fresh_headlines(parsed, {headline_dedup_key(parsed[0])})
        self.assertEqual(fresh, [])

        stub = MagicMock()
        stub.generate_grounded_text.return_value = "🚀 Test digest"
        self.engine.gemini = stub

        second = [
            {
                "section": "Global AI",
                "title": "New Open Source Agent Framework",
                "snippet": "Lightweight Python orchestration.",
                "pub_date": "Fri, 25 Dec 2026",
                "source": "AI News",
                "link": "https://example.com/agent",
            }
        ]
        with patch("ai_engine.engine.fetch_daily_ai_news_headlines", return_value=parsed):
            self.engine.generate_daily_ai_news("2026-12-25")
            # Not committed yet until Telegram send succeeds
            self.assertEqual(self.engine.get_setting("recent_ai_news_keys", ""), "")
            self.engine.commit_last_news_keys("2026-12-25")
            self.assertIn("google gemini 4 preview", self.engine.get_setting("recent_ai_news_keys", ""))

        with patch("ai_engine.engine.fetch_daily_ai_news_headlines", return_value=parsed + second):
            # Next day, previously posted headline is filtered out and only fresh item goes into prompt
            self.engine.generate_daily_ai_news("2026-12-26")
            _, user_prompt = stub.generate_grounded_text.call_args.args[:2]
            self.assertNotIn("Google Gemini 4 Preview", user_prompt)
            self.assertIn("New Open Source Agent Framework", user_prompt)
            self.assertIn("Lightweight Python orchestration.", user_prompt)

    def test_offline_persona_eval_passes(self) -> None:
        passed, total = run_offline_eval()
        self.assertEqual(passed, total)

    def test_live_bug_regressions(self) -> None:
        # 1. No Pink Elephant 'kompas' example in system prompt + sticker real-send awareness
        prompt = build_system_prompt(
            user_name="Diyor",
            rank="Eng yaqin inson",
            affinity=90,
            mood_label="Sho'x",
            facts={},
            is_owner=True,
            sticker_tags=["laugh", "tease"],
        )
        self.assertNotIn("kompas", prompt.lower())
        self.assertNotIn("sho'xvorstansan", prompt.lower())
        self.assertIn("o'zi yuboradi", prompt.lower())
        self.assertIn("apostrofni so'zga yopishtirib", prompt.lower())

        # Explicit sticker request ('ha stiker tawa') sets user_asked_sticker and picks a mood fallback if LLM forgot [sticker:...]
        from ai_engine.engine import is_explicit_sticker_request

        self.assertTrue(is_explicit_sticker_request("ha stiker tawa"))
        self.assertTrue(is_explicit_sticker_request("bitta gif yuborchi"))
        self.assertFalse(is_explicit_sticker_request("salom qalesan"))
        self.engine.add_sticker("tease", "fid_tease_1", 1, media_type="animation")
        stub_st = MagicMock()
        stub_st.model = "gemini-3.5-flash-lite"
        stub_st.generate_reply.return_value = "[mood:playful] Mana, ushla!"
        self.engine.gemini = stub_st
        res_st = self.engine.reply_rich(57, "Diyor", "ha stiker tawa", chat_id=57)
        self.assertTrue(res_st.user_asked_sticker)
        self.assertEqual(res_st.sticker_tag, "tease")

    def test_sticker_pack_vision_grid_and_parser(self) -> None:
        import subprocess
        import imageio_ffmpeg
        from ai_engine.sticker_ai import build_sticker_grid_jpeg, parse_grid_classification

        # Parse Vision grid output with synonyms and bounds guard
        parsed = parse_grid_classification("1:laugh|kulmoqda\n2:mad\n3:shock\n99:love\n0:sad", count=3)
        self.assertEqual(parsed, {1: "laugh", 2: "angry", 3: "shock"})

        # Build a real 4-tile JPEG grid via ffmpeg from tiny synthetic PNGs
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        tiles: list[bytes] = []
        for color in ("red", "green", "blue", "yellow"):
            proc = subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", f"color=c={color}:s=128x128", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            tiles.append(proc.stdout)

        grid = build_sticker_grid_jpeg(tiles, cols=2)
        self.assertIsNotNone(grid)
        assert grid is not None
        self.assertTrue(grid.startswith(b"\xff\xd8"))
        self.assertGreater(len(grid), 1000)

        # classify_sticker_pack_vision batches in chunks of 12 and falls back to emoji on missing items
        items = [(i, tiles[i % 4], "😊") for i in range(14)] + [(14, None, "😂")]
        captured_calls: list[int] = []

        stub = MagicMock()
        stub.model = "gemini-3.5-flash-lite"

        def fake_gen(sys_p, hist, user_p, media_bytes=None, media_mime=None, **kwargs):
            self.assertEqual(media_mime, "image/jpeg")
            if "jami 12 ta" in user_p:
                captured_calls.append(12)
                return "\n".join(f"{k}:angry" if k % 2 == 0 else f"{k}:laugh" for k in range(1, 13))
            captured_calls.append(2)
            return "1:shock"

        stub.generate_reply.side_effect = fake_gen
        self.engine.gemini = stub
        assigned = self.engine.classify_sticker_pack_vision("Test Pack", items)
        self.assertEqual(captured_calls, [12, 2])
        self.assertEqual(assigned[0], "laugh")
        self.assertEqual(assigned[1], "angry")
        self.assertEqual(assigned[12], "shock")
        self.assertEqual(assigned[13], "blush")  # omitted by Vision -> emoji 😊 fallback
        self.assertEqual(assigned[14], "laugh")  # no bytes -> emoji 😂 fallback

        # list_all_stickers & batch_upsert_stickers work cleanly
        self.engine.add_sticker("blush", "fid_a", 1, "sticker")
        self.engine.batch_upsert_stickers([("laugh", "fid_a", 1, "sticker"), ("shock", "fid_b", 1, "animation")])
        all_rows = self.engine.list_all_stickers()
        self.assertEqual(len(all_rows), 2)
        tags_by_id = {r["file_id"]: r["tag"] for r in all_rows}
        self.assertEqual(tags_by_id, {"fid_a": "laugh", "fid_b": "shock"})

        # After 4 consecutive turns without a sticker, engine naturally attaches a mood-matched sticker
        stub_auto = MagicMock()
        stub_auto.model = "gemini-3.5-flash-lite"
        stub_auto.generate_reply.return_value = "[mood:warm] Xo'p, tushundim!"
        self.engine.gemini = stub_auto
        res_auto = self.engine.reply_rich(58, "Diyor", "yaxshi", chat_id=58, turns_since_sticker=4)
        self.assertIsNotNone(res_auto.sticker_tag)
        self.assertIn(res_auto.sticker_tag, {"laugh", "shock"})

        # Minor Uzbek spacing typos caught cleanly
        self.assertEqual(sanitize_uzbek_reply("ishonmas ang, ketasan mi"), "ishonmasang, ketasanmi")

    def test_sticker_pack_tracking_and_deletion(self) -> None:
        self.engine.add_sticker("laugh", "fid_p1_a", 1, "sticker", set_name="pack_one")
        self.engine.add_sticker("angry", "fid_p1_b", 1, "sticker", set_name="pack_one")
        self.engine.add_sticker("love", "fid_p2_a", 1, "sticker", set_name="pack_two")
        self.engine.add_sticker("cool", "fid_gif_1", 1, "animation")

        # Re-tagging with empty set_name must preserve existing set_name
        self.engine.batch_upsert_stickers([("shock", "fid_p1_a", 1, "sticker", "")])
        packs = self.engine.list_sticker_packs()
        self.assertEqual(packs, [{"set_name": "pack_one", "count": 2}, {"set_name": "pack_two", "count": 1}])

        # Delete pack_one across all mood tags without affecting pack_two or GIF
        self.assertEqual(self.engine.delete_stickers_by_pack("pack_one"), 2)
        self.assertEqual(self.engine.list_sticker_packs(), [{"set_name": "pack_two", "count": 1}])
        self.assertIsNotNone(self.engine.get_random_sticker_item("cool"))

        # Delete single sticker by file_id
        self.assertTrue(self.engine.delete_sticker_by_file_id("fid_gif_1"))
        self.assertIsNone(self.engine.get_random_sticker_item("cool"))

        # Delete all remaining stickers
        self.assertEqual(self.engine.delete_all_stickers(), 1)
        self.assertEqual(self.engine.list_sticker_tags(), {})

    def test_sticker_visual_description_persistence_and_logging(self) -> None:
        from ai_engine.sticker_ai import parse_grid_classification_rich

        rich = parse_grid_classification_rich("1:laugh|mushuk qattiq kulyapti\n2:mad|qiz jahl qilyapti\n99:love|skip", count=2)
        self.assertEqual(rich, {1: ("laugh", "mushuk qattiq kulyapti"), 2: ("angry", "qiz jahl qilyapti")})

        # Empty description omitted in get_random_sticker_item for backward compat
        self.engine.add_sticker("hi", "fid_plain", 1, "sticker")
        self.assertEqual(self.engine.get_random_sticker_item("hi"), {"file_id": "fid_plain", "media_type": "sticker"})

        # Non-empty description persisted and preserved on empty update
        self.engine.add_sticker("laugh", "fid_desc", 1, "animation", set_name="anime_pack", description="Sakura kulib turibdi")
        self.engine.batch_upsert_stickers([("tease", "fid_desc", 1, "animation", "", "")])
        item = self.engine.get_random_sticker_item("tease")
        self.assertEqual(
            item,
            {"file_id": "fid_desc", "media_type": "animation", "description": "Sakura kulib turibdi"},
        )

        # record_sent_sticker includes the visual description in message history
        self.engine.record_sent_sticker(91, 91, "tease", "animation", "Sakura kulib turibdi")
        hist = self.engine.memory.get_recent_messages(91, limit=3, chat_id=91)
        self.assertEqual(len(hist), 1)
        self.assertIn("Sakura kulib turibdi", hist[0]["text"])
        self.assertIn("ichida:", hist[0]["text"])

        # 2. guard fixes 'qo 'yib', 'uzing', echoed 'sho'xvorstansan', and removes laughing emojis on scolding replies
        cleaned = sanitize_uzbek_reply("Gapingni qara! Uzing sho'xvorstansan-a, qo 'yib so'kinishga o'tma! 🤣")
        self.assertIn("o'zing", cleaned.lower())
        self.assertIn("sho'xsan-a", cleaned.lower())
        self.assertNotIn("sho'xvorstan", cleaned.lower())
        self.assertIn("qo'yib", cleaned)
        self.assertNotIn("🤣", cleaned)

        # 3. 'poqi yepsan' is negative sentiment
        self.assertEqual(analyze_sentiment("poqi yepsan")[0], "negative")

        # 4. record_sent_sticker persists bot-sent GIF/sticker so 'nima tashadin' stays grounded
        self.engine.record_sent_sticker(55, 55, "laugh", media_type="animation")
        hist = self.engine.memory.get_recent_messages(55, limit=5, chat_id=55)
        self.assertEqual(len(hist), 1)
        self.assertIn("GIF yubordim", hist[0]["text"])
        self.assertEqual(hist[0]["intent"], "bot_sticker")

        # 5. annoyed mood overrides laughing reaction to 🤨
        stub = MagicMock()
        stub.model = "gemini-3.5-flash-lite"
        stub.generate_reply.return_value = "[mood:annoyed] [react:🤣] Gapingni qara, bunaqa dema!"
        self.engine.gemini = stub
        res = self.engine.reply_rich(56, "Diyor", "poqi yepsan", chat_id=56)
        self.assertEqual(res.reaction, "🤨")

        # 6. GeminiClient caches no-thinkingConfig model after HTTP 400 recovery
        client = GeminiClient("key1", model="gemini-3.5-flash-lite")
        sent_configs: list[dict] = []

        def fake_post(url: str, **kwargs):
            gc = kwargs["json"]["generationConfig"]
            sent_configs.append(dict(gc))
            if "thinkingConfig" in gc:
                return MagicMock(status_code=400, text="INVALID_ARGUMENT", json=lambda: {})
            return MagicMock(
                status_code=200,
                text="ok",
                json=lambda: {"candidates": [{"content": {"parts": [{"text": "Salom!"}]}}]},
            )

        client._client.close()
        client._client = MagicMock(post=MagicMock(side_effect=fake_post))
        try:
            self.assertEqual(client.generate_reply("sys", [], "salom"), "Salom!")
            self.assertEqual(len(sent_configs), 2)
            self.assertIn("gemini-3.5-flash-lite", client._no_thinking_models)
            # Second call skips thinkingConfig right away -> only 1 HTTP call
            self.assertEqual(client.generate_reply("sys", [], "yana salom"), "Salom!")
            self.assertEqual(len(sent_configs), 3)
            self.assertNotIn("thinkingConfig", sent_configs[2])
        finally:
            client.close()

        # 7. extract_memory_delta uses >=1200 maxOutputTokens and strips fenced JSON
        mem_client = GeminiClient("key1", model="gemini-3.5-flash-lite")
        mem_payloads: list[dict] = []

        def fake_mem_post(url: str, **kwargs):
            mem_payloads.append(kwargs["json"])
            return MagicMock(
                status_code=200,
                text="ok",
                json=lambda: {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '```json\n{"facts": {"job": "dev"}, "events": [], "inside_jokes": [], "summary": "OK"}\n```'}
                                ]
                            }
                        }
                    ]
                },
            )

        mem_client._client.close()
        mem_client._client = MagicMock(post=MagicMock(side_effect=fake_mem_post))
        try:
            delta = mem_client.extract_memory_delta([{"role": "user", "text": "devman"}], {}, "")
            self.assertEqual(delta, {"facts": {"job": "dev"}, "events": [], "inside_jokes": [], "summary": "OK"})
            self.assertGreaterEqual(mem_payloads[0]["generationConfig"]["maxOutputTokens"], 1200)
        finally:
            mem_client.close()

    def test_reply_to_sent_sticker_vision_and_stray_cyrillic_guard(self) -> None:
        from ai_engine.engine import is_asking_about_sent_media

        # 1. Stray Cyrillic leaked into Latin Uzbek reply is transliterated cleanly
        leaked = "Nima tashlardim, o'zing stiker bilan gaplashishni boshladingmi дедим-да, tentakcha!"
        fixed = sanitize_uzbek_reply(leaked)
        self.assertIn("dedim-da", fixed)
        self.assertNotIn("дедим", fixed)
        # Literary/filler openers & broken intra-word spaces cleaned
        self.assertEqual(sanitize_uzbek_reply("Oho, demak meni kuzatib yuribsan-a?"), "Demak meni kuzatib yuribsan-a?")
        self.assertEqual(sanitize_uzbek_reply("Rostini aytsam, bu unchalik qiziq emas."), "Bu unchalik qiziq emas.")
        self.assertEqual(sanitize_uzbek_reply("Ishonm adingmi? Yaxshi."), "Ishonmadingmi? Yaxshi.")
        self.assertEqual(sanitize_uzbek_reply("Xulosani chiqarib olgan ing ma'qul."), "Xulosani chiqarib olganing ma'qul.")
        # Full Cyrillic / Russian replies remain untouched
        full_ru = "Привет, как дела сегодня? Всё хорошо."
        self.assertEqual(sanitize_uzbek_reply(full_ru), full_ru)

        # 2. Asking about sent sticker/GIF detection
        self.assertTrue(is_asking_about_sent_media("Nima tawadin tentak"))
        self.assertTrue(is_asking_about_sent_media("nima tashlading?"))
        self.assertTrue(is_asking_about_sent_media("stikerda nima bor"))
        self.assertTrue(is_asking_about_sent_media("qanaqa gif bu"))
        self.assertFalse(is_asking_about_sent_media("Salom, nima gap?"))
        self.assertFalse(is_asking_about_sent_media("menga stiker tashla"))

        # 3. Sticker lookup + description persistence via reply_rich Vision
        self.engine.add_sticker("playful", "fid_ada_1", 1, media_type="sticker", set_name="ada_pack")
        self.assertEqual(self.engine.get_sticker_by_file_id("fid_ada_1")["description"], "")  # type: ignore[index]

        captured: dict = {}
        stub = MagicMock()
        stub.model = "gemini-3.5-flash-lite"

        def fake_gen(sys_p, hist, user_t, media_bytes=None, media_mime=None, **kwargs):
            captured["user_t"] = user_t
            captured["bytes"] = media_bytes
            captured["mime"] = media_mime
            return (
                "[mood:playful] Qorong'ida turgan o'zimni yubordim — biroz sirli chiqqan deb o'yladim дедим-да.\n"
                "<media_note>Qorong'i fonda sirli qarab turgan qiz</media_note>"
            )

        stub.generate_reply.side_effect = fake_gen
        self.engine.gemini = stub
        res = self.engine.reply_rich(
            99,
            "Diyor",
            "Nima tawadin tentak",
            chat_id=99,
            turns_since_sticker=4,
            reply_media_bytes=b"fake_webm",
            reply_media_mime="video/webm",
            reply_media_kind="sticker",
            reply_media_self_sent=True,
            reply_media_file_id="fid_ada_1",
        )
        self.assertEqual(captured["bytes"], b"fake_webm")
        self.assertEqual(captured["mime"], "video/webm")
        self.assertIn("SEN O'ZING", captured["user_t"])
        self.assertNotIn("дедим", res.text)
        self.assertIn("dedim-da", res.text)
        # Should NOT auto-send a second sticker when the user asks what was sent
        self.assertIsNone(res.sticker_tag)
        # Visual description cached back onto stickers table permanently
        self.assertEqual(res.reply_media_note, "Qorong'i fonda sirli qarab turgan qiz")
        saved = self.engine.get_sticker_by_file_id("fid_ada_1")
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertEqual(saved["description"], "Qorong'i fonda sirli qarab turgan qiz")
        # User history keeps clean user text
        hist = self.engine.memory.get_recent_messages(99, limit=2, chat_id=99)
        self.assertEqual(hist[0]["text"], "Nima tawadin tentak")

        # 4. Zanslab JPEG-frame fallback when video/GIF fails on primary provider
        stub_fail = MagicMock()
        stub_fail.model = "gemini-3.5-flash-lite"
        stub_fail.generate_reply.return_value = None
        stub_zan = MagicMock()
        stub_zan.model = "de/deepseek-v4-flash-vision-exp"
        stub_zan.generate_reply.return_value = "[mood:confident] Kadrda qiz ko'rindi."
        self.engine.gemini = stub_fail
        self.engine.zanslab = stub_zan
        with patch("ai_engine.engine.build_sticker_grid_jpeg", return_value=b"\xff\xd8jpegframe"):
            txt, prov = self.engine._llm_generate_reply(
                "sys", [], "nima bu?", media_bytes=b"webmdata", media_mime="video/webm"
            )
        self.assertEqual(prov, "zanslab")
        self.assertIn("Kadrda qiz", txt or "")
        self.assertEqual(stub_zan.generate_reply.call_args.kwargs.get("media_mime"), "image/jpeg")

    def test_primary_owner_is_first_admin_only(self) -> None:
        from config import _parse_admin_ids_ordered

        ordered = _parse_admin_ids_ordered("900, 100, 200, 900")
        self.assertEqual(ordered, (900, 100, 200))

        eng = JishukaEngine(
            os.path.join(self.tmp_dir, "multi_admin.db"),
            owner_ids=set(ordered),
            primary_owner_id=ordered[0],
        )
        try:
            self.assertTrue(eng.is_primary_owner(900))
            self.assertFalse(eng.is_primary_owner(100))
            self.assertFalse(eng.is_primary_owner(200))
            # All 3 remain admins for command access
            self.assertTrue(eng.is_admin(900))
            self.assertTrue(eng.is_admin(100))
            self.assertTrue(eng.is_admin(200))
            # Only 1st admin gets is_owner=True in profile
            self.assertTrue(eng.get_profile(900, "Owner")["is_owner"])
            self.assertFalse(eng.get_profile(100, "SecondAdmin")["is_owner"])
            self.assertFalse(eng.get_profile(200, "ThirdAdmin")["is_owner"])

            owner_p = build_system_prompt("Owner", "Eng yaqin", 90, "Vazmin", {}, is_owner=True)
            other_p = build_system_prompt("Second", "Tanish", 20, "Vazmin", {}, is_owner=False)
            self.assertIn("1-ADMIN / YAGONA EGANG", owner_p)
            self.assertIn("gapiga kirasan", owner_p)
            self.assertNotIn("Sirlarni oson ochma", owner_p)
            self.assertIn("2-, 3-ADMIN", other_p)
            self.assertIn("Sirlarni oson ochma", other_p)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
