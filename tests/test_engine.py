"""Unit tests for the Jishuka AI Engine (NLU, memory, multi-turn context, learning, anti-repetition)."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from ai_engine import JishukaEngine
from ai_engine.gemini_client import build_system_prompt, parse_mood_tag, strip_audio_tags
from ai_engine.nlp import extract_facts
from ai_engine.tts import _pcm_to_ogg_opus, _prepare_uzbek_for_tts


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

    def test_overgeared_lore_grid_and_archery(self) -> None:
        r_grid = self.engine.reply(2, "Fan", "Grid kim o'zi?")
        self.assertIn("Grid", r_grid)
        r_bow = self.engine.reply(2, "Fan", "kamon otish qobiliyating qanday?")
        self.assertTrue("kamon" in r_bow.lower() or "bow" in r_bow.lower() or "o'q" in r_bow.lower())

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
        r1 = self.engine.reply(4, "Shogird", "menga kamon otishni o'rgat")
        self.assertTrue(len(r1) > 0)
        user = self.engine.memory.get_or_create_user(4, "Shogird")
        self.assertEqual(user["pending_context"], "offer_training")

        r2 = self.engine.reply(4, "Shogird", "ha")
        history = self.engine.memory.get_recent_messages(4, limit=4)
        self.assertEqual(history[-1]["intent"], "context:offer_training:affirm")
        self.assertTrue("dars" in r2.lower() or "kamon" in r2.lower() or "nishon" in r2.lower())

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
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> None:
                return None

        hybrid = JishukaEngine(os.path.join(self.tmp_dir, "gemini_fail.db"))
        try:
            hybrid.gemini = FailingGemini()  # type: ignore[assignment]
            reply = hybrid.reply(9, "Tester", "salom")
            self.assertTrue(len(reply) > 10)
            history = hybrid.memory.get_recent_messages(9, limit=2)
            self.assertEqual(history[-1]["intent"], "greeting")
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
        self.assertIn("[giggles]", cleaned)
        self.assertIn("салом,", cleaned.lower())
        self.assertIn("қалесан?!", cleaned.lower())
        self.assertIn("йўқ,", cleaned.lower())
        self.assertIn("ўзим", cleaned.lower())
        self.assertIn("шўх", cleaned.lower())
        self.assertIn("ғалати", cleaned.lower())
        self.assertIn("хўп...", cleaned.lower())

    def test_strip_audio_tags_and_pop_tts_text(self) -> None:
        self.assertEqual(strip_audio_tags("Voy jonim [giggles] nima gap?"), "Voy jonim nima gap?")

        class TagStubGemini:
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str) -> str:
                return "[mood:playful] Voy jonim, qattasan-ey? [giggles] Sog'inib ketdim!"

        eng = JishukaEngine(os.path.join(self.tmp_dir, "tts_tags.db"), owner_ids={8822727448})
        try:
            eng.gemini = TagStubGemini()  # type: ignore[assignment]
            visible = eng.reply(8822727448, "Diyorbek", "salom")
            self.assertEqual(visible, "Voy jonim, qattasan-ey? Sog'inib ketdim!")
            self.assertNotIn("[giggles]", visible)

            tts_text = eng.pop_tts_text(8822727448, visible)
            self.assertIn("[giggles]", tts_text)
            # Subsequent pop falls back to visible
            self.assertEqual(eng.pop_tts_text(8822727448, visible), visible)
        finally:
            eng.close()

    def test_pcm_to_ogg_opus(self) -> None:
        # 0.25s of silence at 24kHz mono 16-bit PCM
        dummy_pcm = b"\x00\x00" * 6000
        encoded = _pcm_to_ogg_opus(dummy_pcm, sample_rate=24000)
        self.assertTrue(encoded.startswith(b"OggS") or encoded.startswith(b"RIFF"))
        self.assertGreater(len(encoded), 100)


if __name__ == "__main__":
    unittest.main()
