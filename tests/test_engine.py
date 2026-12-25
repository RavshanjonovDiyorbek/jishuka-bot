"""Unit tests for the Jishuka AI Engine (NLU, memory, multi-turn context, learning, anti-repetition)."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from datetime import datetime, timezone
from unittest.mock import patch

from ai_engine import JishukaEngine
from ai_engine.dashboard import _LOGIN_HTML, get_dashboard_token
from ai_engine.emotion import circadian_energy, update_emotional_state
from ai_engine.gemini_client import (
    GeminiClient,
    build_system_prompt,
    parse_dual_reply,
    parse_mood_tag,
    strip_audio_tags,
)
from ai_engine.nlp import extract_facts
from ai_engine.tts import (
    FishAudioTTS,
    GeminiTTS,
    KotibTTS,
    _pcm_to_ogg_opus,
    _prepare_uzbek_for_tts,
    make_voice_cache_key,
    to_tashkent_spoken,
)
from ai_engine.web_tools import extract_urls, is_safe_url, needs_web_search
from config import Config


class JishukaEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="jishuka_test_")
        self.db_path = os.path.join(self.tmp_dir, "test.db")
        self.engine = JishukaEngine(self.db_path)

    def tearDown(self) -> None:
        self.engine.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_fuzzy_typo_greeting(self) -> None:
        reply = self.engine.reply(1, "Tester", "salllom")
        self.assertTrue(len(reply) > 10)
        history = self.engine.memory.get_recent_messages(1, limit=2)
        self.assertEqual(history[0]["intent"], "greeting")

    def test_real_girl_persona_local_intents(self) -> None:
        r_who = self.engine.reply(2, "Fan", "sen kimsan?")
        self.assertIn("Jishuka", r_who)
        self.assertNotIn("Overgeared", r_who)
        self.assertNotIn("Bow Saint", r_who)
        r_coffee = self.engine.reply(2, "Fan", "kofe ichamizmi?")
        self.assertTrue(
            any(tok in r_coffee.lower() for tok in ("kofe", "latte", "kapuchino", "mazali narsa", "och qolib"))
        )

    def test_fact_extraction_and_stoplist_guard(self) -> None:
        # Stoplist must block adjective phrases like "men yaxshiman"
        self.assertNotIn("name", extract_facts("men yaxshiman rahmat"))
        self.assertNotIn("name", extract_facts("men charchaganman"))

        # Valid name introduction + recall
        self.engine.reply(3, "TgUser", "mening ismim Sardor")
        prof = self.engine.get_profile(3, "TgUser")
        self.assertEqual(prof["name"], "Sardor")

        recall_reply = self.engine.reply(3, "TgUser", "mening ismim nima?")
        self.assertIn("Sardor", recall_reply)

    def test_multiturn_pending_context(self) -> None:
        r1 = self.engine.reply(4, "Shogird", "zerikdim")
        self.assertTrue(len(r1) > 0)
        user = self.engine.memory.get_or_create_user(4, "Shogird")
        self.assertIn(user["pending_context"], {"offer_chat", "offer_joke"})
        expected_ctx = user["pending_context"]

        r2 = self.engine.reply(4, "Shogird", "ha")
        history = self.engine.memory.get_recent_messages(4, limit=4)
        self.assertEqual(history[-1]["intent"], f"context:{expected_ctx}:affirm")
        self.assertTrue(len(r2) > 5)

        user_after = self.engine.memory.get_or_create_user(4, "Shogird")
        self.assertIsNone(user_after["pending_context"])

    def test_sentiment_and_affinity_progression(self) -> None:
        start_aff = self.engine.get_profile(5, "Ali")["affinity"]
        self.engine.reply(5, "Ali", "sen juda zo'rsan rahmat!")
        up_aff = self.engine.get_profile(5, "Ali")["affinity"]
        self.assertGreater(up_aff, start_aff)

        self.engine.reply(5, "Ali", "sen ahmoqsan yo'qol")
        down_prof = self.engine.get_profile(5, "Ali")
        self.assertLess(down_prof["affinity"], up_aff)
        self.assertEqual(down_prof["mood"], "annoyed")

    def test_live_teach_and_match(self) -> None:
        self.engine.teach("eng sevimli ichimliging nima", "Muzdek Braziliya kofesi!", 999)
        reply = self.engine.reply(6, "Guest", "eng sevimli ichimliging nima")
        self.assertEqual(reply, "Muzdek Braziliya kofesi!")

    def test_anti_repetition(self) -> None:
        replies = [self.engine.reply(7, "Bek", "salom") for _ in range(3)]
        self.assertEqual(len(set(replies)), 3)

    def test_gemini_hybrid_mode(self) -> None:
        class StubGemini:
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> str:
                return f"Salom, Grid hozir temirchixonada! ({user_text})"

        hybrid = JishukaEngine(os.path.join(self.tmp_dir, "gemini.db"))
        try:
            hybrid.gemini = StubGemini()  # type: ignore[assignment]
            reply = hybrid.reply(8, "Diyorbek", "Grid qayerda?")
            self.assertIn("Grid hozir temirchixonada!", reply)
            history = hybrid.memory.get_recent_messages(8, limit=2)
            self.assertEqual(history[-1]["intent"], "gemini")
            prof = hybrid.get_profile(8, "Diyorbek")
            self.assertEqual(prof["ai_mode"], "Gemini (gemini-3.5-flash-lite)")
        finally:
            hybrid.close()

    def test_gemini_fallback_on_error(self) -> None:
        class FailingGemini:
            model = "gemini-2.5-flash"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> None:
                return None

        hybrid = JishukaEngine(os.path.join(self.tmp_dir, "gemini_fail.db"))
        try:
            hybrid.gemini = FailingGemini()  # type: ignore[assignment]
            res = hybrid.reply_rich(9, "Tester", "salom", voice_mode="on")
            self.assertIn("aloqam", res.text.lower())
            self.assertFalse(res.send_voice)
            self.assertNotIn("Braziliya", res.text)
            history = hybrid.memory.get_recent_messages(9, limit=2)
            self.assertEqual(history[-1]["intent"], "gemini_unavailable")
        finally:
            hybrid.close()

    def test_owner_love_prompt(self) -> None:
        owner_prompt = build_system_prompt("Diyorbek", "Eng yaqin do'st", 90, "Samimiy", {}, is_owner=True)
        guest_prompt = build_system_prompt("Mehmon", "Yangi tanish", 10, "Sho'x", {}, is_owner=False)
        self.assertIn("MAXSUS MUNOSABAT", owner_prompt)
        self.assertIn("sevgiling", owner_prompt)
        self.assertNotIn("MAXSUS MUNOSABAT", guest_prompt)

        owner_engine = JishukaEngine(os.path.join(self.tmp_dir, "owner.db"), owner_ids={8822727448})
        try:
            prof_owner = owner_engine.get_profile(8822727448, "Diyorbek")
            prof_other = owner_engine.get_profile(12345, "Mehmon")
            self.assertTrue(prof_owner["is_owner"])
            self.assertFalse(prof_other["is_owner"])
        finally:
            owner_engine.close()

    def test_multimodal_reply_media(self) -> None:
        captured: dict[str, object] = {}

        class MediaStubGemini:
            model = "gemini-3.5-flash-lite"

            def generate_reply(
                self,
                system_prompt: str,
                history: list[dict],
                user_text: str,
                media_bytes: bytes | None = None,
                media_mime: str | None = None,
            ) -> str:
                captured["bytes"] = media_bytes
                captured["mime"] = media_mime
                return "Voy, juda chiroyli rasm ekan!"

        media_eng = JishukaEngine(os.path.join(self.tmp_dir, "media.db"))
        try:
            media_eng.gemini = MediaStubGemini()  # type: ignore[assignment]
            reply = media_eng.reply_media(10, "Ali", b"fake-jpeg", "image/jpeg", caption="qara")
            self.assertEqual(reply, "Voy, juda chiroyli rasm ekan!")
            self.assertEqual(captured["bytes"], b"fake-jpeg")
            self.assertEqual(captured["mime"], "image/jpeg")
            history = media_eng.memory.get_recent_messages(10, limit=2)
            self.assertEqual(history[0]["text"], "[Rasm] qara")
            self.assertEqual(history[1]["intent"], "gemini_media")
        finally:
            media_eng.close()

    def test_stats_and_user_ids(self) -> None:
        self.engine.reply(101, "U1", "salom")
        self.engine.reply(102, "U2", "qalesan")
        stats = self.engine.get_stats()
        self.assertGreaterEqual(stats["total_users"], 2)
        self.assertGreaterEqual(stats["total_messages"], 4)
        self.assertEqual(stats["db_backend"], "SQLite")
        uids = self.engine.get_all_user_ids()
        self.assertIn(101, uids)
        self.assertIn(102, uids)

    def test_dynamic_admins_and_settings(self) -> None:
        eng = JishukaEngine(os.path.join(self.tmp_dir, "admins.db"), owner_ids={8822727448})
        try:
            self.assertTrue(eng.is_admin(8822727448))
            self.assertFalse(eng.is_admin(555555))

            eng.add_admin(555555, 8822727448)
            self.assertTrue(eng.is_admin(555555))
            admins = eng.list_admins()
            self.assertEqual(admins["root"], [8822727448])
            self.assertEqual(admins["added"], [555555])

            # Root owner cannot be removed
            self.assertFalse(eng.remove_admin(8822727448))
            self.assertTrue(eng.is_admin(8822727448))

            # Added admin can be removed
            self.assertTrue(eng.remove_admin(555555))
            self.assertFalse(eng.is_admin(555555))

            # Settings persistence
            self.assertEqual(eng.get_setting("voice_enabled", "on"), "on")
            eng.set_setting("voice_enabled", "off")
            self.assertEqual(eng.get_setting("voice_enabled", "on"), "off")
        finally:
            eng.close()

    def test_autonomous_mood_tag_and_persistence(self) -> None:
        mood, clean = parse_mood_tag("[mood:flirty] Voy, keldingmi... ❤️")
        self.assertEqual(mood, "flirty")
        self.assertEqual(clean, "Voy, keldingmi... ❤️")

        mood_none, plain = parse_mood_tag("Oddiy javob")
        self.assertIsNone(mood_none)
        self.assertEqual(plain, "Oddiy javob")

        class MoodStubGemini:
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> str:
                return "[mood:flirty] Voy, seni sog'indim-ku!"

        eng = JishukaEngine(os.path.join(self.tmp_dir, "mood_auto.db"), owner_ids={8822727448})
        try:
            eng.gemini = MoodStubGemini()  # type: ignore[assignment]
            reply = eng.reply(8822727448, "Diyorbek", "salom")
            self.assertEqual(reply, "Voy, seni sog'indim-ku!")
            prof = eng.get_profile(8822727448, "Diyorbek")
            self.assertEqual(prof["mood"], "flirty")
        finally:
            eng.close()

    def test_uzbek_tts_preprocessor(self) -> None:
        raw = "**Slm**, qalesan?! [giggles] 😉 Yo'q, o'zim sho'x g'alati xop~ https://example.com"
        cleaned = _prepare_uzbek_for_tts(raw)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("[giggles]", cleaned)
        self.assertIn("салом,", cleaned.lower())
        self.assertIn("қалесан?!", cleaned.lower())
        self.assertIn("йўқ,", cleaned.lower())
        self.assertIn("ўзим", cleaned.lower())
        self.assertIn("шўх", cleaned.lower())
        self.assertIn("ғалати", cleaned.lower())
        self.assertIn("хўп...", cleaned.lower())

    def test_strip_audio_tags_and_dual_reply(self) -> None:
        self.assertEqual(strip_audio_tags("Voy jonim [giggles] nima gap?"), "Voy jonim nima gap?")

        parsed = parse_dual_reply(
            "[mood:flirty] [react:❤️] Voy jonim, qayerda yuribsan?\n"
            "<voice>[sighs] Voooy jonim... [giggles] qatta yuribsan-ey?</voice>\n"
            "<media_note>Kofe ichib o'tirgan rasm yubordi</media_note>"
        )
        self.assertEqual(parsed["mood"], "flirty")
        self.assertEqual(parsed["reaction"], "❤️")
        self.assertEqual(parsed["text"], "Voy jonim, qayerda yuribsan?")
        self.assertNotIn("[sighs]", parsed["voice_script"])
        self.assertNotIn("[giggles]", parsed["voice_script"])
        self.assertIn("Voooy jonim... qatta yuribsan-ey?", parsed["voice_script"])
        self.assertEqual(parsed["media_note"], "Kofe ichib o'tirgan rasm yubordi")

        class DualStubGemini:
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> str:
                return (
                    "[mood:playful] [react:🔥] Voy jonim, nima gap?\n"
                    "<voice>Voy jonim... [giggles] nima gap-ey?</voice>"
                )

            def close(self) -> None:
                pass

        eng = JishukaEngine(os.path.join(self.tmp_dir, "tts_tags.db"), owner_ids={8822727448})
        try:
            eng.gemini = DualStubGemini()  # type: ignore[assignment]
            res = eng.reply_rich(8822727448, "Diyorbek", "salom", chat_id=8822727448, voice_mode="on")
            self.assertEqual(res.text, "Voy jonim, nima gap?")
            self.assertNotIn("[giggles]", res.text)
            self.assertNotIn("[giggles]", res.voice_script)
            self.assertEqual(res.reaction, "🔥")
            self.assertTrue(res.send_voice)
        finally:
            eng.close()

    def test_should_send_voice(self) -> None:
        self.assertFalse(self.engine.should_send_voice("Xo'p 😊", "playful", False, "auto"))
        self.assertTrue(self.engine.should_send_voice("Xo'p", "playful", True, "auto"))
        self.assertTrue(self.engine.should_send_voice("Seni juda sog'inib ketdim-ku jonim!", "flirty", False, "auto"))
        self.assertFalse(self.engine.should_send_voice("Seni juda sog'inib ketdim-ku jonim!", "flirty", False, "off"))
        self.assertTrue(self.engine.should_send_voice("Ha", "playful", False, "on"))

        # Group mode: no longer unconditionally disabled
        self.assertFalse(self.engine.should_send_voice("Xo'p 😊", "playful", False, "auto", is_group=True))
        self.assertTrue(self.engine.should_send_voice("Eshitdim", "playful", True, "auto", is_group=True))
        with patch("ai_engine.engine.random.random", return_value=0.1):
            self.assertTrue(
                self.engine.should_send_voice(
                    "Voy, guruhda ham gapirib tashlaysan-ku a!", "playful", False, "auto", is_group=True
                )
            )

    def test_reply_media_rich_gif_and_sticker_kinds(self) -> None:
        captured: list[tuple[bytes | None, str | None, str]] = []

        class KindStubGemini:
            model = "gemini-3.5-flash"

            def generate_reply(
                self,
                system_prompt: str,
                history: list[dict],
                user_text: str,
                media_bytes: bytes | None = None,
                media_mime: str | None = None,
            ) -> str:
                captured.append((media_bytes, media_mime, user_text))
                return "[mood:playful] [react:😂] Zo'r ekan-ku!"

        eng = JishukaEngine(os.path.join(self.tmp_dir, "gif_sticker.db"))
        try:
            eng.gemini = KindStubGemini()  # type: ignore[assignment]
            res_gif = eng.reply_media_rich(
                22, "Zeno", b"gif-bytes", "video/mp4", "", chat_id=-1001, is_group=True, media_kind="gif"
            )
            self.assertEqual(res_gif.text, "Zo'r ekan-ku!")
            res_st = eng.reply_media_rich(
                22,
                "Zeno",
                b"webp-bytes",
                "image/webp",
                "emoji: 😂",
                chat_id=-1001,
                is_group=True,
                media_kind="sticker",
            )
            self.assertEqual(res_st.text, "Zo'r ekan-ku!")
            self.assertEqual(len(captured), 2)
            self.assertIn("GIF animatsiya", captured[0][2])
            self.assertEqual(captured[1][1], "image/webp")
            history = eng.memory.get_recent_messages(22, limit=4, chat_id=-1001)
            user_msgs = [h["text"] for h in history if h["role"] == "user"]
            self.assertTrue(any(m.startswith("[GIF]") for m in user_msgs))
            self.assertTrue(any(m.startswith("[Stiker]") for m in user_msgs))
        finally:
            eng.close()

    def test_episodic_memories_and_chat_separation(self) -> None:
        self.engine.memory.add_message(50, "user", "Shaxsiy sirim", "gemini", chat_id=50)
        self.engine.memory.add_message(50, "user", "Guruhdagi gap", "gemini", chat_id=-100999)

        priv_msgs = self.engine.memory.get_recent_messages(50, limit=10, chat_id=50)
        grp_msgs = self.engine.memory.get_recent_messages(50, limit=10, chat_id=-100999)
        self.assertEqual(len(priv_msgs), 1)
        self.assertEqual(priv_msgs[0]["text"], "Shaxsiy sirim")
        self.assertEqual(len(grp_msgs), 1)
        self.assertEqual(grp_msgs[0]["text"], "Guruhdagi gap")

        self.engine.memory.add_episodic_memory(50, "Ertaga imtihon", follow_up_at="2020-01-01T00:00:00+00:00")
        self.engine.memory.get_or_create_user(50, "Student")
        due = self.engine.memory.get_due_followups("2026-12-09T12:00:00+00:00")
        self.assertEqual(len(due), 1)
        self.assertEqual(due[0]["event_text"], "Ertaga imtihon")
        self.engine.memory.mark_episodic_done(due[0]["id"])
        self.assertEqual(len(self.engine.memory.get_due_followups("2026-12-09T12:00:00+00:00")), 0)

    def test_gemini_tts_anti_acting_and_tashkent_spoken(self) -> None:
        spoken = to_tashkent_spoken(
            "Men hozir senga xabarlarni qayerda yozishni biroz keyinroq aytaman, o'xshatvopsanmi? "
            "Nimani etvopsan, nima bo'vassanmi, bir zumda aytib yubor va tashlab yubor!"
        )
        self.assertIn("Man", spoken)
        self.assertIn("hozi", spoken)
        self.assertIn("sanga", spoken)
        self.assertIn("xabarlani", spoken)
        self.assertIn("qatta", spoken)
        self.assertIn("ozgina", spoken)
        self.assertIn("keyinro", spoken)
        self.assertIn("etaman", spoken)
        self.assertIn("o'xshatvossanmi", spoken)
        self.assertIn("etvossan", spoken)
        self.assertIn("bo'vossanmi", spoken)
        self.assertIn("darrov", spoken)
        self.assertIn("etvor", spoken)
        self.assertIn("tashavor", spoken)
        # Clean Uzbek forms must NOT be mutated into Turkish/broken -in/-sen forms
        clean_check = to_tashkent_spoken("O'zing bilasan, gaping zo'r, boshladingmi?")
        self.assertIn("O'zing", clean_check)
        self.assertIn("boshladingmi", clean_check)

        gtts = GeminiTTS("fake-key", "Aoede")
        try:
            prompt = gtts._prepare_prompt(
                "Rostanmi, bugun tiling shirin bo'p qopti?! Menga rossa yoqdi.",
                "playful",
                is_owner=True,
                target_name="Diyorbek",
            )
            self.assertIn("# AUDIO PROFILE", prompt)
            self.assertIn("#### TRANSCRIPT", prompt)
            self.assertIn("Real Human Dynamics", prompt)
            self.assertIn("man-ga", prompt.lower())
            self.assertNotIn("ı", prompt)

            # ElevenLabs Cyrillic preprocessor must keep standard orthography (no man-ga hyphen or Turkic ı)
            cyr = _prepare_uzbek_for_tts("man-ga asalım yoqdı")
            self.assertIn("манга", cyr.lower())
            self.assertIn("асалим", cyr.lower())
            self.assertIn("ёқди", cyr.lower())
        finally:
            gtts.close()

    def test_pcm_to_ogg_opus(self) -> None:
        dummy_pcm = b"\x00\x00" * 6000
        encoded = _pcm_to_ogg_opus(dummy_pcm, sample_rate=24000)
        self.assertIsNotNone(encoded)
        assert encoded is not None
        self.assertTrue(encoded.startswith(b"OggS"))
        self.assertGreater(len(encoded), 100)

    def test_emotional_inertia_and_circadian(self) -> None:
        v1, t1, note1 = update_emotional_state(0.3, 0.0, "negative", "insult")
        self.assertGreater(t1, 0.1)
        self.assertLess(v1, 0.3)
        # Single positive reply does not completely wipe tension due to 0.72 inertia
        v2, t2, _ = update_emotional_state(v1, 0.7, "positive", "compliment")
        self.assertGreater(t2, 0.3)
        self.assertTrue(len(note1) > 5)

        night_utc = datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc)  # 01:00 Tashkent
        day_utc = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)  # 14:00 Tashkent
        e_night, _ = circadian_energy("Asia/Tashkent", night_utc)
        e_day, _ = circadian_energy("Asia/Tashkent", day_utc)
        self.assertLess(e_night, e_day)

        # Apology and flirt must noticeably lower tension
        _, t_apology, _ = update_emotional_state(v1, 0.8, "neutral", "apology")
        self.assertLessEqual(t_apology, 0.45)
        _, t_flirt, _ = update_emotional_state(v1, 0.8, "flirty", "flirt")
        self.assertLess(t_flirt, 0.7)

    def test_voice_cache_shared_lore_and_stickers(self) -> None:
        vhash = make_voice_cache_key("gemini", "Leda", "playful", "Salom")
        self.assertIsNone(self.engine.get_cached_voice(vhash))
        self.engine.set_cached_voice(vhash, "AwACAgIAAxkBAAI")
        self.assertEqual(self.engine.get_cached_voice(vhash), "AwACAgIAAxkBAAI")

        self.engine.memory.add_shared_lore(60, "mushuk,kofe", "Bir safar kofeni mushuk to'kib yuborgandi")
        lore = self.engine.memory.get_relevant_lore(60, "Bugun yana kofe ichdim")
        self.assertEqual(len(lore), 1)
        self.engine.memory.touch_shared_lore(lore[0]["id"])
        # Cooldown prevents immediate repeat
        self.assertEqual(len(self.engine.memory.get_relevant_lore(60, "kofe")), 0)

        self.engine.add_sticker("love", "CAACAgIAAxkBAAI_sticker", 8822727448)
        self.assertEqual(self.engine.get_random_sticker("love"), "CAACAgIAAxkBAAI_sticker")
        self.assertEqual(self.engine.list_sticker_tags().get("love"), 1)

    def test_dual_reply_bubbles_and_sticker(self) -> None:
        parsed = parse_dual_reply(
            "[mood:playful] [react:😂] [sticker:laugh] Voooy qo'ysang-chi! || Keyin nima bo'ldi?\n"
            "<voice>Voy... [giggles] keyin nima bo'ldi-ey?</voice>"
        )
        self.assertEqual(parsed["sticker_tag"], "laugh")
        self.assertEqual(parsed["bubbles"], ["Voooy qo'ysang-chi!", "Keyin nima bo'ldi?"])
        self.assertEqual(parsed["reaction"], "😂")

    def test_gemini_tts_circuit_breaker_on_429(self) -> None:
        class FakeResp:
            status_code = 429
            text = "RESOURCE_EXHAUSTED"

        calls = {"n": 0}

        class FakeClient:
            def post(self, url: str, json: dict) -> FakeResp:
                calls["n"] += 1
                return FakeResp()

            def close(self) -> None:
                pass

        gtts = GeminiTTS("fake-key", "Leda")
        try:
            gtts._client.close()
            gtts._client = FakeClient()  # type: ignore[assignment]
            self.assertIsNone(gtts.synthesize("Salom"))
            self.assertEqual(calls["n"], 1)  # zero retries on 429
            # Second call is short-circuited during cooldown without hitting network
            self.assertIsNone(gtts.synthesize("Salom yana"))
            self.assertEqual(calls["n"], 1)
        finally:
            gtts.close()

    def test_gemini_key_pool_rotation_and_cooldown(self) -> None:
        client = GeminiClient(["key1", "key2"], "gemini-3.5-flash-lite")

        class FakeResp:
            def __init__(self, status_code: int, body: dict | None = None) -> None:
                self.status_code = status_code
                self._body = body or {}
                self.text = "rate limited" if status_code == 429 else "ok"

            def json(self) -> dict:
                return self._body

        called_keys: list[str] = []

        class PoolFakeClient:
            def post(self, url: str, json: dict) -> FakeResp:
                used_key = url.split("key=")[-1]
                called_keys.append(used_key)
                if used_key == "key1":
                    return FakeResp(429)
                return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Salom!"}]}}]})

            def close(self) -> None:
                pass

        try:
            client._client.close()
            client._client = PoolFakeClient()  # type: ignore[assignment]
            reply = client.generate_reply("sys", [], "salom")
            self.assertEqual(reply, "Salom!")
            self.assertEqual(called_keys, ["key1", "key2"])
            stats = client.key_pool_stats()
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["healthy"], 1)
        finally:
            client.close()

    def test_gemini_timeout_cools_down_model_and_falls_back(self) -> None:
        import httpx

        client = GeminiClient(["key1", "key2"], "gemini-3.5-flash")

        class FakeResp:
            def __init__(self, status_code: int, body: dict | None = None) -> None:
                self.status_code = status_code
                self._body = body or {}
                self.text = "ok"

            def json(self) -> dict:
                return self._body

        calls: list[tuple[str, str]] = []

        class TimeoutFakeClient:
            def post(self, url: str, json: dict) -> FakeResp:
                model = url.split("/models/")[1].split(":")[0]
                key = url.split("key=")[-1]
                calls.append((model, key))
                if model == "gemini-3.5-flash":
                    raise httpx.ReadTimeout("timed out")
                return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]})

            def close(self) -> None:
                pass

        try:
            client._client.close()
            client._client = TimeoutFakeClient()  # type: ignore[assignment]
            data, status = client._post_generate_with_models(
                ["gemini-3.5-flash", "gemini-3.5-flash-lite"],
                {"contents": [{"role": "user", "parts": [{"text": "ping"}]}]},
            )
            self.assertEqual(status, 200)
            self.assertIsNotNone(data)
            # Only ONE attempt on timing-out gemini-3.5-flash (must not waste retries on key2)
            self.assertEqual(sum(1 for m, _ in calls if m == "gemini-3.5-flash"), 1)
            self.assertIn("gemini-3.5-flash-lite", [m for m, _ in calls])
            self.assertIn("gemini-3.5-flash", client._bad_models_until)
        finally:
            client.close()

    def test_web_tools_ssrf_and_search_detection(self) -> None:
        self.assertFalse(is_safe_url("http://127.0.0.1:8080/secret"))
        self.assertFalse(is_safe_url("http://localhost:10000/ping"))
        self.assertFalse(is_safe_url("http://169.254.169.254/latest/meta-data/"))
        self.assertFalse(is_safe_url("http://10.0.0.1/admin"))
        self.assertFalse(is_safe_url("ftp://example.com/file"))
        self.assertEqual(extract_urls("Mana video https://youtu.be/abc123!"), ["https://youtu.be/abc123"])
        self.assertTrue(needs_web_search("Bugun Toshkentda ob-havo qanday?"))
        self.assertTrue(needs_web_search("Dollar kursi bugun necha pul?"))
        self.assertFalse(needs_web_search("Yaxshimisan jonim"))

    def test_memory_search_messages_and_tts_providers(self) -> None:
        self.engine.memory.add_message(77, "user", "Kecha braziliyalik kofe ichgandim", "gemini", chat_id=77)
        self.engine.memory.add_message(77, "bot", "Zo'r-ku, manga ham olib kel!", "gemini", chat_id=77)
        hits = self.engine.search_memory("kofe", user_id=77, limit=5)
        self.assertEqual(len(hits), 1)
        self.assertIn("braziliyalik kofe", hits[0]["text"])

        ktts = KotibTTS("kotib-key", "Laylo")
        ftts = FishAudioTTS("fish-key", "ref-123")
        try:
            self.assertEqual(ktts.list_voices()[0]["voice_id"], "Laylo")
            self.assertEqual(ftts.default_voice_id, "ref-123")
        finally:
            ktts.close()
            ftts.close()

    def test_dashboard_token_generation(self) -> None:
        cfg_auto = Config(
            bot_token="12345:ABC",
            admin_ids={1},
            db_path="data/jishuka.db",
            database_url="",
            gemini_api_key="k",
            gemini_api_keys=("k",),
            gemini_model="gemini-3.5-flash-lite",
            tts_provider="elevenlabs",
            gemini_tts_voice="Despina",
            elevenlabs_api_key="",
            elevenlabs_voice_id="v",
            elevenlabs_model="eleven_v4",
            kotib_api_key="",
            kotib_voice="Laylo",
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
        tok = get_dashboard_token(cfg_auto)
        self.assertEqual(len(tok), 32)
        self.assertEqual(tok, get_dashboard_token(cfg_auto))

        cfg_explicit = Config(**{**cfg_auto.__dict__, "dashboard_token": "my-secret-token"})
        self.assertEqual(get_dashboard_token(cfg_explicit), "my-secret-token")
        rendered = _LOGIN_HTML.replace("{error_html}", "")
        self.assertIn("Jishuka Control Panel", rendered)


if __name__ == "__main__":
    unittest.main()
