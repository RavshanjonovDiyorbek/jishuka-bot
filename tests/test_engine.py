"""Unit tests for the Jishuka AI Engine (NLU, memory, multi-turn context, learning, anti-repetition)."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from ai_engine import JishukaEngine
from ai_engine.nlp import extract_facts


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


if __name__ == "__main__":
    unittest.main()
