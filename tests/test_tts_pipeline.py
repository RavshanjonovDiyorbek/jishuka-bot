"""Unit tests for Jishuka's upgraded Uzbek TTS & text normalization pipeline."""

from __future__ import annotations

import unittest

from ai_engine.tts import (
    _ELEVENLABS_MODEL_CACHE,
    ElevenLabsTTS,
    _clean_uzbek_latin_for_speech,
    adapt_tech_terms_uz,
    detect_speech_language,
    expand_uzbek_abbreviations,
    latin_to_cyrillic_uz,
    normalize_numbers_uz,
    prepare_text_for_elevenlabs,
)


class TTSPipelineTests(unittest.TestCase):
    def test_detect_speech_language(self) -> None:
        self.assertEqual(detect_speech_language("Salom, bugun qanday o'tdi?"), "uz")
        self.assertEqual(detect_speech_language("Ўзбекистон яхши, қалайсан?"), "uz_cyr")
        self.assertEqual(detect_speech_language("Hello, how are you doing today?"), "en")
        self.assertEqual(detect_speech_language("Привет, как у тебя дела сегодня?"), "ru")
        self.assertEqual(detect_speech_language("こんにちは、元気ですか？"), "ja")

    def test_prepare_preserves_en_ru_ja_scripts(self) -> None:
        en_txt, en_lang = prepare_text_for_elevenlabs("Hello, how are you doing today?")
        self.assertEqual(en_lang, "en")
        self.assertEqual(en_txt, "Hello, how are you doing today?")

        ru_txt, ru_lang = prepare_text_for_elevenlabs("Привет, как дела сегодня?")
        self.assertEqual(ru_lang, "ru")
        self.assertEqual(ru_txt, "Привет, как дела сегодня?")

        ja_txt, ja_lang = prepare_text_for_elevenlabs("こんにちは、元気ですか？")
        self.assertEqual(ja_lang, "ja")
        self.assertIn("こんにちは", ja_txt)

    def test_single_pass_transliteration_rules(self) -> None:
        self.assertEqual(latin_to_cyrillic_uz("yo'q"), "йўқ")
        self.assertEqual(latin_to_cyrillic_uz("Is'hoq"), "Исҳоқ")
        self.assertEqual(latin_to_cyrillic_uz("tayyor"), "тайёр")
        self.assertEqual(latin_to_cyrillic_uz("o'qiyapman"), "ўқияпман")
        self.assertEqual(latin_to_cyrillic_uz("choyxona"), "чойхона")
        self.assertEqual(latin_to_cyrillic_uz("aeroport"), "аэропорт")
        self.assertEqual(latin_to_cyrillic_uz("litsey"), "лицей")
        self.assertEqual(latin_to_cyrillic_uz("ketsa"), "кетса")
        self.assertEqual(latin_to_cyrillic_uz("ma'no"), "маъно")
        self.assertEqual(latin_to_cyrillic_uz("san'at"), "санъат")
        self.assertEqual(latin_to_cyrillic_uz("Toshkent'ga"), "Тошкентга")
        self.assertEqual(latin_to_cyrillic_uz(adapt_tech_terms_uz("YouTube'ni")), "Ютубни")

    def test_normalize_numbers_dates_times_fractions_units_counts(self) -> None:
        # Protected tokens must remain intact
        prot = normalize_numbers_uz("Versiya v1.2.3 va 2.5.1, sayt https://example.com/a/12")
        self.assertIn("v1.2.3", prot)
        self.assertIn("2.5.1", prot)
        self.assertIn("https://example.com/a/12", prot)

        # Idioms
        self.assertEqual(normalize_numbers_uz("24/7"), "kecha-yu kunduz")
        # Years & dates
        self.assertEqual(normalize_numbers_uz("2026-yil"), "ikki ming yigirma oltinchi yil")
        self.assertEqual(normalize_numbers_uz("1-mart"), "birinchi mart")
        # Times (no duplicated 'soat')
        self.assertEqual(normalize_numbers_uz("19:30"), "soat o'n to'qqiz o'ttiz")
        self.assertEqual(normalize_numbers_uz("soat 08:00da"), "soat sakkizda")
        # Fractions
        self.assertEqual(normalize_numbers_uz("1/2"), "yarim")
        self.assertEqual(normalize_numbers_uz("1/4"), "chorak")
        self.assertEqual(normalize_numbers_uz("2/3"), "uchdan ikki")
        # Units
        self.assertEqual(normalize_numbers_uz("16GB"), "o'n olti gigabayt")
        self.assertEqual(normalize_numbers_uz("30fps"), "soniyasiga o'ttiz kadr")
        self.assertEqual(normalize_numbers_uz("100Mbps"), "soniyasiga yuz megabit")
        # Counts
        self.assertEqual(normalize_numbers_uz("1ta"), "bitta")
        self.assertEqual(normalize_numbers_uz("21ta"), "yigirma bitta")
        self.assertEqual(normalize_numbers_uz("3tasini"), "uchtasini")

    def test_expand_uzbek_abbreviations(self) -> None:
        self.assertEqual(expand_uzbek_abbreviations("kitob, daftar v.b. bor"), "kitob, daftar va boshqalar bor")
        self.assertEqual(expand_uzbek_abbreviations("sh.k."), "shu kabilar.")
        self.assertEqual(expand_uzbek_abbreviations("v.h."), "va hokazo.")
        self.assertEqual(expand_uzbek_abbreviations("5 mln. so'm"), "5 million so'm")

    def test_clean_latin_for_other_tts_providers(self) -> None:
        out = _clean_uzbek_latin_for_speech("Soat 08:00da 16GB va 1ta fayl v.b. tayyor")
        self.assertIn("soat sakkizda", out.lower())
        self.assertIn("o'n olti gigabayt", out.lower())
        self.assertIn("bitta", out.lower())
        self.assertIn("va boshqalar", out.lower())

    def test_elevenlabs_stability_lang_retry_and_cache(self) -> None:
        _ELEVENLABS_MODEL_CACHE.clear()
        tts = ElevenLabsTTS("sk-test-cache-key-1234", default_voice_id="vid1", model_id="eleven_v4")
        recorded: list[dict] = []

        class FakeResp:
            def __init__(self, status_code: int, content: bytes = b"", text: str = "") -> None:
                self.status_code = status_code
                self.content = content
                self.text = text

        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0

            def post(self, url: str, json: dict, headers: dict) -> FakeResp:
                self.calls += 1
                recorded.append(dict(json))
                # First call fails with 400 when language_code is present
                if "language_code" in json and self.calls == 1:
                    return FakeResp(400, text="language_code not supported")
                return FakeResp(200, content=b"OggS-fake-opus")

            def close(self) -> None:
                pass

        try:
            tts._client.close()
            tts._client = FakeClient()  # type: ignore[assignment]
            audio1 = tts.synthesize("Salom, 19:30da gaplashamiz!", mood="warm")
            self.assertEqual(audio1, b"OggS-fake-opus")
            self.assertEqual(len(recorded), 2)
            # eleven_v4 must use discrete stability=0.5 (not 0.68)
            self.assertEqual(recorded[0]["voice_settings"]["stability"], 0.5)
            self.assertEqual(recorded[0]["language_code"], "uz")
            self.assertNotIn("language_code", recorded[1])
            # Cached as (eleven_v4, False)
            self.assertEqual(_ELEVENLABS_MODEL_CACHE.get("sk-test-cach"), ("eleven_v4", False))

            # Second call should skip language_code directly and succeed in 1 request
            audio2 = tts.synthesize("Yana salom!", mood="playful")
            self.assertEqual(audio2, b"OggS-fake-opus")
            self.assertEqual(len(recorded), 3)
            self.assertNotIn("language_code", recorded[2])
        finally:
            tts.close()
            _ELEVENLABS_MODEL_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
