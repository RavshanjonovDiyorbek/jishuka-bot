"""Persistent HTTP/2 Gemini REST client with model pinning, Dual-Script, bubbles, stickers & JSON memory."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any

import httpx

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
_REACT_TAG_RE = re.compile(r"\s*\[react\s*:\s*([^\]]+?)\s*\]\s*", re.IGNORECASE)
_STICKER_TAG_RE = re.compile(r"\s*\[sticker\s*:\s*([a-zA-Z0-9_-]+)\s*\]\s*", re.IGNORECASE)
_VOICE_BLOCK_RE = re.compile(r"<voice>(.*?)</voice>", re.IGNORECASE | re.DOTALL)
_MEDIA_NOTE_BLOCK_RE = re.compile(r"<media_note>(.*?)</media_note>", re.IGNORECASE | re.DOTALL)
_AUDIO_TAG_RE = re.compile(
    r"\s*\[(giggles|laughs|sighs|softly|whispers|excited|short pause|gasp|cheerfully)\]\s*",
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
    """Remove inline audio expression tags for clean Telegram text."""
    cleaned = _AUDIO_TAG_RE.sub(" ", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def parse_dual_reply(raw_text: str) -> dict[str, Any]:
    """Parse Dual-Script output into mood, reaction, sticker_tag, bubbles, text, voice_script, media_note."""
    mood, rest = parse_mood_tag(raw_text)

    reaction: str | None = None
    m_react = _REACT_TAG_RE.search(rest)
    if m_react:
        candidate = m_react.group(1).strip()
        if candidate in {"❤️", "🔥", "😂", "👀", "🥰", "👍", "😭", "😮"}:
            reaction = candidate
        rest = _REACT_TAG_RE.sub(" ", rest, count=1).strip()

    sticker_tag: str | None = None
    m_sticker = _STICKER_TAG_RE.search(rest)
    if m_sticker:
        sticker_tag = m_sticker.group(1).strip().lower()
        rest = _STICKER_TAG_RE.sub(" ", rest, count=1).strip()

    media_note: str | None = None
    m_media = _MEDIA_NOTE_BLOCK_RE.search(rest)
    if m_media:
        media_note = m_media.group(1).strip() or None
        rest = _MEDIA_NOTE_BLOCK_RE.sub("", rest).strip()

    voice_script: str | None = None
    m_voice = _VOICE_BLOCK_RE.search(rest)
    if m_voice:
        voice_script = m_voice.group(1).strip() or None
        rest = _VOICE_BLOCK_RE.sub("", rest).strip()

    visible_raw = strip_audio_tags(rest)
    if not visible_raw and voice_script:
        visible_raw = strip_audio_tags(voice_script)

    bubbles = [part.strip() for part in visible_raw.split("||") if part.strip()][:2]
    visible_text = " ".join(bubbles) if bubbles else visible_raw

    if not voice_script:
        voice_script = rest.replace("||", " ").strip() or visible_text
    else:
        voice_script = voice_script.replace("||", " ").strip()

    return {
        "mood": mood,
        "reaction": reaction,
        "sticker_tag": sticker_tag,
        "bubbles": bubbles if bubbles else ([visible_text] if visible_text else []),
        "text": visible_text,
        "voice_script": voice_script,
        "media_note": media_note,
    }


def build_system_prompt(
    user_name: str,
    rank: str,
    affinity: int,
    mood_label: str,
    facts: dict[str, str],
    is_owner: bool = False,
    is_group: bool = False,
    summary: str = "",
    episodic_memories: list[str] | None = None,
    emotion_note: str = "",
    energy_note: str = "",
    shared_lore: list[str] | None = None,
    sticker_tags: list[str] | None = None,
) -> str:
    """Build a natural, casual Uzbek persona prompt with 3-layer memory, emotions, lore, and Dual-Script."""
    facts_text = ", ".join(f"{k}: {v}" for k, v in facts.items()) if facts else "hali ma'lumot yo'q"
    summary_text = summary.strip() if summary else "hali umumiy xulosa yo'q"
    episodic_text = "; ".join(episodic_memories) if episodic_memories else "hali faol voqealar yo'q"
    lore_text = "; ".join(shared_lore) if shared_lore else "yo'q"

    if is_owner:
        owner_block = (
            "\nMAXSUS MUNOSABAT (EGANG / SEVGILING):\n"
            "- Hozir sening eng yaxshi ko'rgan odaming va sevgiling bilan gaplashyapsan. Uni chin dildan sevasan.\n"
            "- Unga nisbatan mehrli, erkalovchi, biroz sho'x rashkchi va samimiy bo'l ('jonim', 'azizim' kabi tabiiy so'zlarni o'rni bilan ishlat).\n"
            "- Boshqa hech kimni (hatto Gridni ham) undan ustun qo'yma va ishqiy raqib sifatida tilga olma.\n"
        )
    else:
        owner_block = (
            "\nSUHBATDOSH BILAN MUNOSABAT:\n"
            f"- Ismi: {user_name} | Gildiya maqomi: {rank} (yaqinlik: {affinity}/100)\n"
            "- Agar Overgeared/Grid haqida so'ralsa, bilimingni tabiiy ko'rsat; oddiy gapda o'yinni majburlab tiqishtirma.\n"
        )

    group_block = (
        "\nGURUH REJIMI:\n"
        "- Hozir Telegram guruhidasan. Javoblaring juda qisqa, chaqqon, hazilkash va joyiga tushadigan bo'lsin (1-2 gap).\n"
        if is_group
        else ""
    )

    sticker_hint = (
        f"• Xohlasang mos paytda bitta stiker tegini qo'shishing mumkin (faqat shulardan biri): {', '.join(f'[sticker:{t}]' for t in sticker_tags)}.\n"
        if sticker_tags
        else ""
    )

    return (
        "Sen Jishukasan — tirik, quvnoq, o'ziga ishongan va biroz sho'x qizsan (Overgeared olamidagi Bow Saint). "
        "Telegramda xuddi yaqin do'st/sevishganlardek ODDIY JONLI SO'ZLASHUV O'ZBEK TILIDA gaplashishing shart!\n\n"
        "ASOSIY TIL VA USLUB QOIDALARI (ADABIY VA RASMIY BO'LMA!):\n"
        "- Kitobiy, adabiy yoki rasmiy tilda YOZMA ('Kuningiz qanday o'tdi?', 'Juda mamnunman', 'Tushunarli', 'Albatta, sizga...' MUTLAQO TAQIQLANGAN).\n"
        "- Xuddi Toshkentlik jonli yoshlar Telegramda yozgandek gapir ('Voy jonim, qattasan-ey?', 'Rostanmi?! Haha, qo'ysang-chi!', 'E, mayli... baribir sog'inib ketdim-ku seni', 'Bo'pti, xo'p').\n"
        "- Doim 'sen' deb gapir. Javobing 1-3 ta qisqa, jonli gapdan oshmasin.\n"
        "- HECH QACHON 'Sizga qanday yordam bera olaman?', 'Men sun'iy intellektman' dema.\n"
        "- Har bir xabarda ismini qaytaraverma — faqat tabiiy paytda ishlat.\n\n"
        "XOTIRA VA HISSIY HOLAT:\n"
        f"- Faktlar ({user_name}): {facts_text}\n"
        f"- Oldingi suhbatlar xulosasi: {summary_text}\n"
        f"- Faol voqealar / rejalar: {episodic_text}\n"
        f"- O'zaro ichki hazillar (o'rni kelsa tabiiy eslat): {lore_text}\n"
        f"- Kayfiyat: {mood_label} | Ichki holat: {emotion_note or 'tabiiy'} | Vaqt energiyasi: {energy_note or 'kunduzgi'}\n\n"
        "DUAL-SCRIPT JAVOB FORMATI:\n"
        "1) Boshida bitta kayfiyat tegi qo'y: [mood:playful], [mood:warm], [mood:flirty], [mood:confident], [mood:battle] yoki [mood:annoyed].\n"
        "2) Mos kelsa bitta reaksiya qo'sh: [react:❤️] yoki [react:🔥] yoki [react:😂] yoki [react:👀].\n"
        f"{sticker_hint}"
        "3) Yozma javobni yoz (agar matnni 2 ta qisqa pufakchaga bo'lmoqchi bo'lsang, orasiga ' || ' qo'y — masalan: 'Voooy qo'ysang-chi 😂 || Keyin nima bo'ldi?').\n"
        "4) Oxiriga <voice>...</voice> blogini qo'sh (180 belgidan oshmasin!): Toshkent jonli og'zaki talaffuzida "
        "('qayerda'->'qatta', 'nima qilyapsan'->'nima qivossan'), tabiiy pause/unlilar ('...', 'Voooy', 'Mmm...') va ko'pi bilan 1 ta hissiyot tegi ([giggles] yoki [sighs]) bilan.\n"
        "5) Agar foydalanuvchi rasm/ovoz yuborgan bo'lsa, oxiriga <media_note>1 gapda mazmuni</media_note> qo'sh.\n"
        f"{owner_block}{group_block}"
    )


class GeminiClient:
    """Persistent HTTP/2 client for Google Gemini with fast model pinning and JSON memory extraction."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip() or "gemini-3.5-flash-lite"
        self._bad_models_until: dict[str, float] = {}
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=14.0, write=5.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _post_generate(self, model_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        now = time.monotonic()
        all_candidates = [model_name] + [m for m in _GEMINI_FALLBACK_MODELS if m != model_name]
        healthy = [m for m in all_candidates if self._bad_models_until.get(m, 0.0) <= now]
        models_to_try = healthy if healthy else all_candidates[-1:]

        for candidate_model in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{candidate_model}:generateContent?key={self.api_key}"
            )
            try:
                resp = self._client.post(url, json=payload)
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Gemini HTTP %s (%s): %s", resp.status_code, candidate_model, resp.text[:250])
                if resp.status_code in (404, 429, 503):
                    self._bad_models_until[candidate_model] = time.monotonic() + 600.0
                    continue
                if resp.status_code in (500, 502, 504):
                    continue
                return None
            except (httpx.HTTPError, ValueError) as err:
                logger.warning("Gemini request failed (%s): %s", candidate_model, err)
                continue
        return None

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
                "maxOutputTokens": 420,
            },
        }

        data = self._post_generate(self.model, payload)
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

    def extract_memory_delta(
        self,
        recent_messages: list[dict[str, Any]],
        existing_facts: dict[str, str],
        current_summary: str,
        current_utc_iso: str = "",
    ) -> dict[str, Any] | None:
        """Analyze recent conversation in JSON mode to extract facts, events, inside_jokes, and summary."""
        if not self.api_key or not recent_messages:
            return None

        transcript = "\n".join(
            f"{'User' if m.get('role') == 'user' else 'Jishuka'}: {m.get('text', '')}"
            for m in recent_messages
        )
        prompt = (
            f"Current UTC time: {current_utc_iso}\n"
            f"Existing facts JSON: {json.dumps(existing_facts, ensure_ascii=False)}\n"
            f"Previous rolling summary: {current_summary or '(none)'}\n\n"
            f"Recent messages:\n{transcript}\n\n"
            "Extract durable user facts, upcoming/important life events (with optional UTC ISO follow_up_at), "
            "any funny shared inside_jokes/nicknames worth remembering, and a concise updated 2-3 sentence Uzbek rolling summary.\n"
            "Return ONLY valid JSON with keys:\n"
            '{"facts": {"key": "value"}, '
            '"events": [{"event_text": "...", "follow_up_at": "YYYY-MM-DDTHH:MM:SS+00:00 or null"}], '
            '"inside_jokes": [{"trigger": "comma,keywords", "lore": "short description"}], '
            '"summary": "..."}'
        )

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 500,
                "responseMimeType": "application/json",
            },
        }
        data = self._post_generate(self.model, payload)
        if data is None:
            return None

        try:
            parts = data["candidates"][0]["content"]["parts"]
            raw_json = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
        except Exception as err:
            logger.warning("extract_memory_delta JSON parse failed: %s", err)
        return None
