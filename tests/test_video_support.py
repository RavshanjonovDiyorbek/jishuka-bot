"""Unit tests for video/GIF handling, Gemini Files API upload, and video fallbacks."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

import httpx

from ai_engine import JishukaEngine
from ai_engine.gemini_client import GeminiClient, build_system_prompt, parse_dual_reply


def _mock_response(status_code: int, json_data: dict | None = None, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = httpx.Headers(headers or {})
    resp.json.return_value = json_data or {}
    resp.text = ""
    return resp


class VideoSupportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="jishuka_video_test_")
        self.db_path = os.path.join(self.tmp_dir, "test.db")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_small_video_uses_extended_timeout_and_inline_data(self) -> None:
        client = GeminiClient("key-A", model="gemini-2.5-flash")
        mock_http = MagicMock()
        mock_http.post.return_value = _mock_response(
            200,
            {"candidates": [{"content": {"parts": [{"text": "[mood:playful] Zo'r video ekan!"}]}}]},
        )
        client._client = mock_http

        reply = client.generate_reply(
            "sys",
            [],
            "videoni ko'r",
            media_bytes=b"0" * 1024,
            media_mime="video/mp4",
        )
        self.assertIsNotNone(reply)
        self.assertIn("Zo'r video ekan!", reply or "")
        mock_http.post.assert_called_once()
        _, kwargs = mock_http.post.call_args
        self.assertIsNotNone(kwargs.get("timeout"))
        self.assertGreaterEqual(kwargs["timeout"].read, 60.0)
        parts = kwargs["json"]["contents"][-1]["parts"]
        self.assertIn("inline_data", parts[0])
        self.assertEqual(parts[0]["inline_data"]["mime_type"], "video/mp4")

    def test_large_video_uses_files_api_same_key_and_cleans_up(self) -> None:
        client = GeminiClient(["key-A", "key-B"], model="gemini-2.5-flash")
        mock_http = MagicMock()

        def fake_post(url: str, **kwargs):
            if "/upload/v1beta/files" in url:
                return _mock_response(200, headers={"x-goog-upload-url": "https://upload.example/session1"})
            if url == "https://upload.example/session1":
                return _mock_response(
                    200,
                    {"file": {"name": "files/vid123", "uri": "https://files.example/vid123", "state": "PROCESSING"}},
                )
            if ":generateContent" in url:
                return _mock_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "[mood:confident] Videoni ko'rdim!"}]}}]},
                )
            raise AssertionError(f"Unexpected POST url: {url}")

        mock_http.post.side_effect = fake_post
        mock_http.get.return_value = _mock_response(200, {"name": "files/vid123", "state": "ACTIVE"})
        mock_http.delete.return_value = _mock_response(200, {})
        client._client = mock_http

        large_video = b"v" * (5 * 1024 * 1024)
        reply = client.generate_reply(
            "sys",
            [],
            "bu nima video?",
            media_bytes=large_video,
            media_mime="video/mp4",
        )
        self.assertIn("Videoni ko'rdim!", reply or "")

        # Verify upload key matches generateContent key and file_data is used
        post_calls = mock_http.post.call_args_list
        upload_start_url = post_calls[0].args[0]
        gen_call = post_calls[2]
        gen_url = gen_call.args[0]
        self.assertIn("key=key-A", upload_start_url)
        self.assertIn("key=key-A", gen_url)
        gen_parts = gen_call.kwargs["json"]["contents"][-1]["parts"]
        self.assertEqual(
            gen_parts[0],
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://files.example/vid123"}},
        )
        mock_http.get.assert_called_once()
        mock_http.delete.assert_called_once()
        self.assertIn("files/vid123", mock_http.delete.call_args.args[0])

    def test_large_video_falls_back_to_inline_when_upload_fails(self) -> None:
        client = GeminiClient("key-A", model="gemini-2.5-flash")
        mock_http = MagicMock()

        def fake_post(url: str, **kwargs):
            if "/upload/v1beta/files" in url:
                return _mock_response(500, {})
            if ":generateContent" in url:
                return _mock_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "[mood:warm] Ko'rdim!"}]}}]},
                )
            raise AssertionError(f"Unexpected POST url: {url}")

        mock_http.post.side_effect = fake_post
        client._client = mock_http

        video_5mb = b"v" * (5 * 1024 * 1024)
        reply = client.generate_reply("sys", [], "", media_bytes=video_5mb, media_mime="video/mp4")
        self.assertIn("Ko'rdim!", reply or "")
        gen_parts = mock_http.post.call_args_list[-1].kwargs["json"]["contents"][-1]["parts"]
        self.assertIn("inline_data", gen_parts[0])

    def test_engine_video_fallback_messages_do_not_say_rasm(self) -> None:
        engine = JishukaEngine(self.db_path)
        try:
            res_no_gemini = engine.reply_media_rich(999, "Tester", b"123", "video/mp4")
            self.assertIn("video", res_no_gemini.text.lower())
            self.assertNotIn("rasm", res_no_gemini.text.lower())

            mock_gemini = MagicMock()
            mock_gemini.generate_reply.return_value = None
            engine.gemini = mock_gemini
            res_failed = engine.reply_media_rich(999, "Tester", b"123", "video/mp4")
            self.assertIn("video", res_failed.text.lower())
            self.assertNotIn("rasm", res_failed.text.lower())
        finally:
            engine.close()

    def test_expanded_reactions_parse_and_reject_unknown(self) -> None:
        for emoji in ("🤣", "😢", "😈", "🙈", "💔", "🤗", "🤨", "💯", "🤬"):
            parsed = parse_dual_reply(f"[mood:playful] [react:{emoji}] Salom!\n<voice>Salom!</voice>")
            self.assertEqual(parsed["reaction"], emoji)

        bad = parse_dual_reply("[mood:playful] [react:invalid_emoji] Salom!\n<voice>Salom!</voice>")
        self.assertIsNone(bad["reaction"])

    def test_sticker_and_gif_storage_retrieval_and_delete(self) -> None:
        engine = JishukaEngine(self.db_path)
        try:
            engine.add_sticker("love", "fid_sticker_1", 1001, media_type="sticker")
            engine.add_sticker("tease", "fid_gif_1", 1001, media_type="animation")

            s_item = engine.get_random_sticker_item("love")
            self.assertEqual(s_item, {"file_id": "fid_sticker_1", "media_type": "sticker"})
            self.assertEqual(engine.get_random_sticker("love"), "fid_sticker_1")

            g_item = engine.get_random_sticker_item("tease")
            self.assertEqual(g_item, {"file_id": "fid_gif_1", "media_type": "animation"})
            self.assertEqual(engine.get_random_sticker("tease"), "fid_gif_1")

            deleted = engine.delete_stickers_by_tag("tease")
            self.assertEqual(deleted, 1)
            self.assertIsNone(engine.get_random_sticker_item("tease"))
            self.assertEqual(engine.list_sticker_tags(), {"love": 1})
        finally:
            engine.close()

    def test_system_prompt_has_anti_hallucination_reactions_and_sticker_rules(self) -> None:
        prompt = build_system_prompt(
            user_name="Zeno",
            rank="Sword Duke",
            affinity=90,
            mood_label="Sho'x",
            facts={},
            is_owner=True,
            sticker_tags=["love", "laugh"],
        )
        self.assertIn("ANIQLIK VA HALOLLIK", prompt)
        self.assertIn("🤣", prompt)
        self.assertIn("💔", prompt)
        self.assertIn("[sticker:love]", prompt)
        self.assertIn("3-5 xabarda bir marta", prompt)


if __name__ == "__main__":
    unittest.main()
