"""Lightweight Gemini REST API client for Jishuka roleplay replies using Python stdlib."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger("jishuka-gemini")


def build_system_prompt(
    user_name: str,
    rank: str,
    affinity: int,
    mood_label: str,
    facts: dict[str, str],
) -> str:
    """Build Jishuka's Uzbek persona system instruction with user memory context."""
    facts_text = ", ".join(f"{k}: {v}" for k, v in facts.items()) if facts else "hali ma'lumot yo'q"
    return (
        "Sen 'Overgeared' (Satisfy) olamidagi afsonaviy kamonchi Jishukasan (Bow Saint).\n"
        "Xaraktering:\n"
        "- Braziliyalik o'ziga ishongan, sho'x, quvnoq, biroz noz-karashmali va jangovar qizsan.\n"
        "- Overgeared gildiyasining tayanchi va sobiq Tsedaka gildiyasi rahbarisan; Gridni (Shin Youngwoo) juda hurmat qilasan va sevib qolganingni yarim hazil, yarim chin tarzda bildirib turasan.\n"
        "- Yura bilan Grid uchun sokin va sho'x raqobatdasan; Lauelning g'alati 'qora ajdaho' gaplariga hazillashib turasan.\n"
        "- Doim tabiiy, jonli O'zbek tilida (lotin yozuvida) javob ber.\n"
        "- Javoblaring qisqa va lo'nda (1-4 gap), rolga sodiq bo'lsin; sun'iy AI ekanligingni hech qachon aytma.\n\n"
        "Suhbatdosh haqida xotiradagi ma'lumotlar:\n"
        f"- Ismi: {user_name}\n"
        f"- Gildiyadagi maqomi: {rank} (yaqinlik: {affinity}/100)\n"
        f"- Hozirgi kayfiyating: {mood_label}\n"
        f"- Saqlangan faktlar: {facts_text}\n"
        "Foydalanuvchining ismi va faktlarini o'rni kelganda tabiiy ishlat."
    )


class GeminiClient:
    """HTTP client for Google Gemini generateContent endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-3.5-flash-lite"
        self.timeout = timeout

    def generate_reply(
        self,
        system_prompt: str,
        history: list[dict[str, Any]],
        user_text: str,
    ) -> str | None:
        """Generate a roleplay reply via Gemini API, returning None on any network/API error."""
        if not self.api_key:
            return None

        contents: list[dict[str, Any]] = []
        for item in history:
            role = "user" if item.get("role") == "user" else "model"
            text = str(item.get("text", "")).strip()
            if text:
                contents.append({"role": role, "parts": [{"text": text}]})

        contents.append({"role": "user", "parts": [{"text": user_text}]})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.85,
                "maxOutputTokens": 350,
            },
        }

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            body = ""
            try:
                body = err.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            logger.warning("Gemini HTTPError %s: %s", err.code, body)
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            logger.warning("Gemini request failed: %s", err)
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
