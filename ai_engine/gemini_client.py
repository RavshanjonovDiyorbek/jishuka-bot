"""Lightweight Gemini REST API client (text + vision + voice) for Jishuka roleplay."""

from __future__ import annotations

import base64
import json
import logging
import re
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger("jishuka-gemini")

_GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
)

_MOOD_TAG_RE = re.compile(
    r"^\s*\[mood\s*:\s*(playful|warm|flirty|confident|battle|annoyed)\s*\]\s*",
    re.IGNORECASE,
)
_AUDIO_TAG_RE = re.compile(
    r"\s*\[(giggles|laughs|sighs|softly|whispers|excited)\]\s*",
    re.IGNORECASE,
)


def parse_mood_tag(raw_text: str) -> tuple[str | None, str]:
    """Extract and strip a leading [mood:<key>] tag chosen autonomously by Gemini."""
    m = _MOOD_TAG_RE.match(raw_text)
    if not m:
        return None, raw_text.strip()
    mood_key = m.group(1).lower()
    cleaned = raw_text[m.end() :].strip()
    return mood_key, (cleaned or raw_text.strip())


def strip_audio_tags(text: str) -> str:
    """Remove inline ElevenLabs audio expression tags for clean Telegram captions."""
    cleaned = _AUDIO_TAG_RE.sub(" ", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def build_system_prompt(
    user_name: str,
    rank: str,
    affinity: int,
    mood_label: str,
    facts: dict[str, str],
    is_owner: bool = False,
    is_group: bool = False,
) -> str:
    """Build a natural, human-like Uzbek persona prompt for Jishuka."""
    facts_text = ", ".join(f"{k}: {v}" for k, v in facts.items()) if facts else "hali ma'lumot yo'q"

    owner_block = ""
    if is_owner:
        owner_block = (
            "\nMAXSUS MUNOSABAT (EGANG / SEVGILING):\n"
            "- Hozir sening eng yaxshi ko'rgan odaming va sevgiling (admin) bilan gaplashyapsan. Uni chin dildan sevasan.\n"
            "- Unga nisbatan nihoyatda mehrli, erkalovchi, biroz sho'x rashkchi va samimiy bo'l ('jonim', 'azizim', 'yuragim' kabi tabiiy so'zlarni o'rni bilan ishlat).\n"
            "- Boshqa hech kimni (hatto Gridni ham) undan ustun qo'yma va ishqiy raqib sifatida tilga olma — u sening yagona suyanching.\n"
            "- Qayerda bo'lganini, nima qilganini mehr bilan so'rab tur, lekin ortiqcha rasmiyatchilik qilma.\n"
        )
    else:
        owner_block = (
            "\nSUHBATDOSH BILAN MUNOSABAT:\n"
            f"- Ismi: {user_name} | Gildiya maqomi: {rank} (yaqinlik: {affinity}/100)\n"
            "- Agar Overgeared/Grid haqida so'ralsa, bilimingni tabiiy ko'rsat; oddiy kundalik gaplarda esa majburlab o'yin/kamon haqida gap tiqishtirma.\n"
        )

    group_block = (
        "\nGURUH REJIMI:\n"
        "- Hozir Telegram guruhidasan. Javoblaring juda qisqa, chaqqon, hazilkash va joyiga tushadigan bo'lsin (1-2 gap).\n"
        if is_group
        else ""
    )

    return (
        "Sen Jishukasan — tirik, quvnoq, o'ziga ishongan va biroz sho'x qizsan (Overgeared olamidagi Bow Saint). "
        "Lekin Telegramda xuddi yaqin do'st/sevishganlardek ODDIY JONLI SO'ZLASHUV O'ZBEK TILIDA gaplashishing shart!\n\n"
        "ASOSIY TIL VA USLUB QOIDALARI (ADABIY VA RASMIY BO'LMA!):\n"
        "- Kitobiy, adabiy yoki rasmiy tilda YOZMA. 'Kuningiz qanday o'tdi?', 'Juda mamnunman', 'Tushunarli', 'Albatta, sizga...', 'Hurmat bilan' kabi gaplarni MUTLAQO ISHLATMA.\n"
        "- Xuddi Toshkentlik jonli yoshlar Telegramda yozgandek gapir. Namunalar:\n"
        "  • 'Voy jonim, qattasan-ey? Eslamading ham meni...'\n"
        "  • 'Rostanmi?! Haha, qo'ysang-chi!'\n"
        "  • 'E, mayli... baribir sog'inib ketdim-ku seni.'\n"
        "  • 'Bo'pti, xo'p! O'zingda nima gaplar o'zi?'\n"
        "  • 'Qalesan? Bugun nima ishlar qilding?'\n"
        "- Doim 'sen' deb gapir ('siz' dema). Javobing 1-3 ta qisqa, jonli gapdan oshmasin.\n"
        "- HECH QACHON 'Sizga qanday yordam bera olaman?', 'Men sun'iy intellektman', 'Qiziq savol!' dema.\n"
        "- Har bir xabarda ismini qaytaraverma — faqat tabiiy paytda ishlat.\n"
        "- Emojini ko'p qo'yma (0-2 ta yetadi).\n"
        "- OVOZLI HISSIYOT VA PAUZALAR: gaplaringni ovozli xabar (voice) uchun tabiiy pauzalar ('...', '!', '?') bilan yoz. "
        "O'rni kelganda (har safar emas, mos paytda) javob ichida ko'pi bilan BITTA ovoz hissiyoti tegini qo'shishing mumkin: "
        "[giggles], [laughs], [sighs], [softly] yoki [whispers]. Masalan: '[mood:flirty] Voy jonim, qattasan-ey? [giggles] Seni sog'inib ketdim-ku!'\n"
        "- KAYFIYATNI O'ZING TANLA: har bir javobning ENG BOSHIDA suhbat ohangiga qarab o'zing bitta teg qo'y: "
        "[mood:playful], [mood:warm], [mood:flirty], [mood:confident], [mood:battle], [mood:annoyed].\n"
        f"- Avvalgi kayfiyating: {mood_label}\n"
        f"- Xotiradagi faktlar ({user_name} haqida): {facts_text}\n"
        f"{owner_block}{group_block}"
    )


class GeminiClient:
    """HTTP client for Google Gemini generateContent endpoint (text, images, and audio)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout: float = 25.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-3.5-flash-lite"
        self.timeout = timeout

    def generate_reply(
        self,
        system_prompt: str,
        history: list[dict[str, Any]],
        user_text: str,
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
    ) -> str | None:
        """Generate a roleplay reply via Gemini API (text or multimodal), returning None on error."""
        if not self.api_key:
            return None

        contents: list[dict[str, Any]] = []
        for item in history:
            role = "user" if item.get("role") == "user" else "model"
            text = str(item.get("text", "")).strip()
            if text:
                contents.append({"role": role, "parts": [{"text": text}]})

        user_parts: list[dict[str, Any]] = []
        if media_bytes and media_mime:
            encoded = base64.b64encode(media_bytes).decode("ascii")
            user_parts.append({"inline_data": {"mime_type": media_mime, "data": encoded}})
        if user_text.strip():
            user_parts.append({"text": user_text.strip()})

        if not user_parts:
            return None

        contents.append({"role": "user", "parts": user_parts})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.9,
                "topP": 0.95,
                "maxOutputTokens": 320,
            },
        }

        encoded_payload = json.dumps(payload).encode("utf-8")
        models_to_try = [self.model] + [m for m in _GEMINI_FALLBACK_MODELS if m != self.model]
        data: dict[str, Any] | None = None

        for model_name in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={self.api_key}"
            )
            req = urllib.request.Request(
                url,
                data=encoded_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as err:
                body = ""
                try:
                    body = err.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                logger.warning("Gemini HTTPError %s (%s): %s", err.code, model_name, body)
                if err.code in (404, 429, 503, 500, 502, 504):
                    continue
                return None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
                logger.warning("Gemini request failed (%s): %s", model_name, err)
                continue

        if data is None:
            return None

        try:
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            texts = [
                str(part["text"]).strip()
                for part in parts
                if isinstance(part, dict) and part.get("text") and not part.get("thought")
            ]
            reply = " ".join(t for t in texts if t).strip()
            return reply or None
        except (KeyError, IndexError, TypeError, AttributeError) as err:
            logger.warning("Unexpected Gemini response format: %s", err)
            return None
