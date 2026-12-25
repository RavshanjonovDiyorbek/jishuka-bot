"""Unit tests for ZanslabClient, AI mode switching, smart sticker/GIF tagging, and real-girl persona."""

from __future__ import annotations

import os
import tempfile
import unittest

from ai_engine.engine import JishukaEngine
from ai_engine.gemini_client import build_system_prompt
from ai_engine.sticker_ai import (
    classify_sticker_emoji,
    normalize_sticker_tag,
    resolve_saved_sticker_tag,
)
from ai_engine.zanslab_client import ZanslabClient


class ZanslabAndStickersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.db")
        self.engine = JishukaEngine(self.db_path)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmp.cleanup()

    def test_zanslab_strips_think_and_falls_back_on_503(self) -> None:
        client = ZanslabClient("sk-test", model="de/deepseek-v4.1-flash")

        class FakeResp:
            def __init__(self, status_code: int, body: dict | None = None, text: str = "") -> None:
                self.status_code = status_code
                self._body = body or {}
                self.text = text

            def json(self) -> dict:
                return self._body

        calls: list[str] = []

        class FakeHttpClient:
            def post(self, url: str, headers: dict, json: dict, timeout=None) -> FakeResp:
                model = json["model"]
                calls.append(model)
                if model == "de/deepseek-v4.1-flash":
                    return FakeResp(503, text="UPSTREAM_ERROR")
                return FakeResp(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "<think>o'ylab ko'ryapman</think>Salom, yaxshimisan? <voice>Salom, yaxshimisan?</voice>"
                                }
                            }
                        ]
                    },
                )

            def close(self) -> None:
                pass

        try:
            client._client.close()
            client._client = FakeHttpClient()  # type: ignore[assignment]
            reply = client.generate_reply("sys", [], "Salom")
            self.assertEqual(reply, "Salom, yaxshimisan? <voice>Salom, yaxshimisan?</voice>")
            self.assertEqual(calls, ["de/deepseek-v4.1-flash", "de/deepseek-v4-flash-vision-exp"])
            self.assertIn("de/deepseek-v4.1-flash", client._bad_models_until)
        finally:
            client.close()

    def test_ai_provider_switching_routing(self) -> None:
        class StubLLM:
            def __init__(self, tag: str, model: str) -> None:
                self.tag = tag
                self.model = model

            def generate_reply(self, system_prompt: str, history: list[dict], user_text: str, **kwargs) -> str:
                return f"[mood:playful] {self.tag}: {user_text}"

            def close(self) -> None:
                pass

        self.engine.gemini = StubLLM("GEM", "gemini-3.5-flash-lite")  # type: ignore[assignment]
        self.engine.zanslab = StubLLM("ZAN", "de/deepseek-v4.1-flash")  # type: ignore[assignment]

        # default auto -> gemini first
        self.assertEqual(self.engine.get_ai_provider(), "auto")
        r_auto = self.engine.reply_rich(1, "Ali", "salom qalaysan bugun")
        self.assertIn("GEM:", r_auto.text)

        # switch to zanslab
        self.engine.set_ai_provider("zanslab")
        self.assertEqual(self.engine.get_ai_provider(), "zanslab")
        self.assertIn("Zanslab", self.engine.get_ai_mode_label())
        r_zan = self.engine.reply_rich(1, "Ali", "qanday kino tavsiya qilasan")
        self.assertIn("ZAN:", r_zan.text)

        # switch to local -> bypasses both LLMs
        self.engine.set_ai_provider("local")
        self.assertEqual(self.engine.get_ai_mode_label(), "Lokal NLP")
        r_loc = self.engine.reply_rich(1, "Ali", "salom")
        self.assertNotIn("GEM:", r_loc.text)
        self.assertNotIn("ZAN:", r_loc.text)

    def test_sticker_emoji_and_synonym_resolution(self) -> None:
        self.assertEqual(classify_sticker_emoji("❤️"), "love")
        self.assertEqual(classify_sticker_emoji("😤"), "angry")
        self.assertEqual(classify_sticker_emoji("😴"), "tired")
        self.assertEqual(normalize_sticker_tag("mad"), "angry")
        self.assertEqual(normalize_sticker_tag("shy"), "blush")

        saved = {"love", "angry", "laugh"}
        self.assertEqual(resolve_saved_sticker_tag("mad", saved), "angry")
        self.assertEqual(resolve_saved_sticker_tag("flirt", saved), "love")
        self.assertIsNone(resolve_saved_sticker_tag("tired", saved))

    def test_classify_sticker_media_uses_ai_and_falls_back(self) -> None:
        class StubVision:
            model = "gemini-3.5-flash-lite"

            def generate_reply(self, sys_p: str, history: list, user_p: str, media_bytes=None, media_mime=None) -> str:
                return "angry|qiz arazlab qarab turibdi"

            def close(self) -> None:
                pass

        self.engine.gemini = StubVision()  # type: ignore[assignment]
        tag, reason = self.engine.classify_sticker_media(b"img", "image/webp", emoji="🙂", is_gif=False)
        self.assertEqual(tag, "angry")
        self.assertIn("arazlab", reason)

        # Without LLM, falls back to emoji guess
        self.engine.gemini = None
        tag2, _ = self.engine.classify_sticker_media(b"img", "image/webp", emoji="😂", is_gif=False)
        self.assertEqual(tag2, "laugh")

    def test_real_girl_persona_has_no_fantasy_lore(self) -> None:
        prompt = build_system_prompt(
            user_name="Diyorbek",
            rank="Eng yaqin inson",
            affinity=90,
            mood_label="Sho'x va quvnoq",
            facts={},
            is_owner=False,
        )
        for forbidden in ("Overgeared", "Bow Saint", "Satisfy", "Gildiya", "Grid"):
            self.assertNotIn(forbidden, prompt)
        self.assertIn("Toshkent", prompt)


if __name__ == "__main__":
    unittest.main()
