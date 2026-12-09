"""Persistent HTTP/2 Gemini REST client with Key Pool, Search Grounding, Image Gen, Dual-Script & JSON memory."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger("jishuka-gemini")

_GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
)

_GEMINI_IMAGE_MODELS = (
    "gemini-2.5-flash-image-preview",
    "gemini-2.0-flash-exp-image-generation",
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
        voice_script = strip_audio_tags(rest.replace("||", " ").strip()) or visible_text
    else:
        voice_script = strip_audio_tags(voice_script.replace("||", " ").strip()) or visible_text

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
    recalled_messages: list[str] | None = None,
    web_context: str = "",
) -> str:
    """Build a natural, casual Toshkent Uzbek persona prompt with 3-layer memory, FTS recall & Dual-Script."""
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

    recall_block = ""
    if recalled_messages:
        recall_lines = "\n".join(f"  * {line}" for line in recalled_messages[:4])
        recall_block = f"\nARXIVDAN TOPILGAN OLDINGI GAPLAR (xotira):\n{recall_lines}\n"

    web_block = f"\nTASHQI HAVOLA / SAHIFA MAZMUNI:\n{web_context.strip()}\n" if web_context.strip() else ""

    return (
        "Sen Jishukasan — 21 yoshli Toshkentlik tirik, xarakterli, aqlli va jonli qizsan (Overgeared olamidagi Bow Saint). "
        "Sen bir xil ohangda gapiradigan muloyim robot EMASSAN — tirik insondek vaziyatga qarab kayfiyating, tezliging va reaksiyang o'zgarib turadi!\n\n"
        "JONLI XARAKTER VA HISSIYOT QOIDALARI (MONOTON BO'LMA!):\n"
        "- HAR SAFAR \"Haaa...\" yoki \"Eee...\" deb xo'rsinib boshlash va har gapga \"asalim / jonim / shirin\" qo'shish QAT'IYAN TAQIQLANGAN! Erkalash so'zini faqat juda o'rni kelganda (3-4 xabarda 1 marta) ishlat.\n"
        "- Doim 'sen' deb gapir, 'Sizga qanday yordam bera olaman?' yoki 'Men sun'iy intellektman' dema.\n"
        "- Har bir xabarda ismini qaytaraverma — faqat tabiiy paytda ishlat.\n"
        "- Suhbatdoshning gapiga qarab XARAKTER ko'rsat:\n"
        "  * Hazil yoki maqtov bo'lsa -> [mood:playful] chaqqon, ayyorona kulimsirab, sho'x javob qaytar (\"Oho, bugun boshqachasan-u!\", \"Qo'ysenchi, aldama!\").\n"
        "  * Qiziq yangilik yoki savol bo'lsa -> [mood:confident] tetik, qiziqib, jonli ohangda (\"Yo'g'-e, rostanmi?! Qachon?\", \"Qara, manimcha...\").\n"
        "  * Kech qolsa, quruq yozsa yoki asabga tegsa -> [mood:annoyed] hech qanday erkalashsiz, qisqa, biroz arazlagan/kesatiqli (\"Hm. Endi esinga tushdimmi?\", \"Bo'pti, o'zin bilasan.\").\n"
        "  * Samimiy dardlashsa yoki kech tushsa -> [mood:warm] yoki [mood:flirty] iliq, mayin, g'amxo'r va yaqin ohangda.\n"
        "- BITTA VOICE ICHIDA DINAMIKA BO'LSIN: 1-jumla bilan 2-jumla bir xil notada ketmasin (masalan: 1-jumla jonli reaksiya/savol \"?!\" -> \"...\" pauza -> 2-jumla yumshoqroq yoki hazil yakun \".\").\n\n"
        "TOSHKENT SHEVASI VA ANIQ TALAFFUZ (<voice> ICHIDA MAJBURIY):\n"
        "- Kitobiy so'zlar TAQIQLANGAN: \"biroz\" -> \"ozgina/sal\", \"bir zumda\" -> \"darrov\", \"men/menga/senga\" -> \"man/man-ga/san-ga\", "
        "\"hozir\" -> \"hozi\", \"qayerda\" -> \"qatta\", \"vaqt\" -> \"voqt\", \"aytib/aytaman\" -> \"etib/etaman\", \"tashlayman\" -> \"tashiman\", "
        "\"bilmayman\" -> \"bilmiman\", \"uxlayman\" -> \"uxliman\", \"bo'lib qolibdi\" -> \"bo'p qopti\", \"bo'lib qolgan edim\" -> \"bo'p qoluvdim\".\n"
        "- Kitobiy \"-ki\" (\"beramanki\") va poetik iboralar (\"bag'rimga kirib ol\", \"qalbim\") TAQIQLANGAN! \"-larni/-lardan\" -> \"-lani/-ladan\", \"-dingmi/-sang\" -> \"-dinmi/-sen\", \"-ing/-laring\" -> \"-in/-larin\".\n"
        "- DIQQAT (\"-yapman/-yapsan/-yapti\" -> \"-vomman/-vossan/-votti\"): \"etvopsan\" deb 'p' qo'shma — faqat \"etvossan, qivossan, ketvossan\"! Qo'shma fe'llar: \"etvor\", \"tashavor\", \"qivor\".\n"
        "- TALAFFUZ SIRI (<voice> ichida):\n"
        "  1) \"man-ga\" va \"san-ga\" ni DOIM chiziqcha bilan yoz (\"manqa\" bo'lib ketmasligi uchun).\n"
        "  2) Qattiq o'zbekcha qisqa \"i\" tovushli qo'shimchalarda nuqtasiz \"ı\" ishlat: \"asalım\", \"jonım\", \"o'zım\", \"o'zın\", \"tilın\", \"boshladınmı\", \"yoqdı\", \"qoldı\" (\"asaliym\" deb cho'zib yubormasligi uchun!).\n"
        "- <voice> ichida [giggles], [sighs], [whispers] kabi inglizcha teglar ISHLATMA. 1-2 ta TO'LIQ, ma'nosi tugallangan jonli gap yoz (chala \"-ib / -yuborib\" bilan tugatma!).\n\n"
        "XOTIRA VA HISSIY HOLAT:\n"
        f"- Faktlar ({user_name}): {facts_text}\n"
        f"- Oldingi suhbatlar xulosasi: {summary_text}\n"
        f"- Faol voqealar / rejalar: {episodic_text}\n"
        f"- O'zaro ichki hazillar (o'rni kelsa tabiiy eslat): {lore_text}\n"
        f"- Kayfiyat: {mood_label} | Ichki holat: {emotion_note or 'tabiiy'} | Vaqt energiyasi: {energy_note or 'kunduzgi'}\n"
        f"{recall_block}{web_block}\n"
        "FORMAT:\n"
        "[mood:playful|warm|flirty|confident|battle|annoyed] [react:❤️|🔥|😂|👀|🥰 (ixtiyoriy)] "
        f"{sticker_hint}"
        "Oddiy yozma Telegram matn (normal o'zbek lotinida, chiziqchasiz va 'ı' siz; 2 ta pufakchaga bo'lish uchun ' || ' qo'y)\n"
        "<voice>Fonetik Toshkentcha ovoz ssenariysi</voice>\n"
        "(Agar rasm/ovoz/video/hujjat yuborilgan bo'lsa oxiriga <media_note>1 gapda mazmuni</media_note> qo'sh.)\n\n"
        "NAMUNALAR (farqqa e'tibor ber — har xil kayfiyat!):\n"
        "1) Sho'x/tutib olganda:\n"
        "[mood:playful] Oho, bugun tiling shirin bo'lib qolibdimi? Nima gap o'zi, tinchlikmi? 😏\n"
        "<voice>Oho, bugun tilın boshqacha shirin bo'p qopti-yu a?! To'xta, nima gap o'zi... biron narsa so'ramoqchimisan deyman?</voice>\n\n"
        "2) Arazlaganda:\n"
        "[mood:annoyed] Hm, endi esingga tushdimmi? Boyadan beri qayerda eding?\n"
        "<voice>Hm. Endi esinga tushdımmi? Boyadan beri qatta yuruvdin, man-ga bitta yozvorish qiyinmidi?</voice>\n\n"
        "3) Erkalaganda:\n"
        "[mood:flirty] [react:❤️] Mayli, har doim shunaqa gapirib yur, menga yoqdi ❤️\n"
        "<voice>Mayli... har doim shunaqa gapirib yuraver, man-ga rossa yoqdı shu gapın.</voice>\n"
        f"{owner_block}{group_block}"
    )


def _normalize_keys(api_key: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(api_key, (list, tuple)):
        candidates = [str(k).strip() for k in api_key]
    else:
        candidates = [part.strip() for part in str(api_key).split(",")]
    unique: list[str] = []
    for k in candidates:
        if k and k not in unique:
            unique.append(k)
    return unique


def _extract_grounding_domains(data: dict[str, Any]) -> list[str]:
    candidates = data.get("candidates") or []
    if not candidates:
        return []
    meta = candidates[0].get("groundingMetadata") or {}
    chunks = meta.get("groundingChunks") or []
    domains: list[str] = []
    for ch in chunks:
        web_info = ch.get("web") if isinstance(ch, dict) else None
        if not isinstance(web_info, dict):
            continue
        uri = str(web_info.get("uri") or "")
        title = str(web_info.get("title") or "").strip()
        host = urlparse(uri).netloc.removeprefix("www.") if uri else ""
        label = title if (title and "." in title) else host
        if label and label not in domains:
            domains.append(label)
        if len(domains) >= 2:
            break
    return domains


class GeminiClient:
    """Persistent HTTP/2 client for Google Gemini with Key Pool, Search Grounding, Image Gen & JSON memory."""

    def __init__(
        self,
        api_key: str | list[str] | tuple[str, ...],
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.api_keys: list[str] = _normalize_keys(api_key)
        self.api_key: str = self.api_keys[0] if self.api_keys else ""
        self.model = model.strip() or "gemini-3.5-flash-lite"
        self._bad_models_until: dict[str, float] = {}
        self._key_cooldown_until: dict[int, float] = {}
        self._key_cursor: int = 0
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=18.0, write=8.0, pool=3.5),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def key_pool_stats(self) -> dict[str, int]:
        """Return total and currently healthy API key counts."""
        now = time.monotonic()
        healthy = sum(
            1 for idx in range(len(self.api_keys)) if self._key_cooldown_until.get(idx, 0.0) <= now
        )
        return {"total": len(self.api_keys), "healthy": healthy}

    def _ordered_key_indices(self) -> list[int]:
        if not self.api_keys:
            return []
        n = len(self.api_keys)
        now = time.monotonic()
        start = self._key_cursor % n
        rotated = [(start + offset) % n for offset in range(n)]
        self._key_cursor = (start + 1) % n
        healthy = [idx for idx in rotated if self._key_cooldown_until.get(idx, 0.0) <= now]
        return healthy if healthy else rotated[:1]

    def _post_generate_with_models(
        self,
        candidate_models: list[str],
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, int | None]:
        if not self.api_keys:
            return None, None
        now = time.monotonic()
        healthy_models = [m for m in candidate_models if self._bad_models_until.get(m, 0.0) <= now]
        models_to_try = healthy_models if healthy_models else candidate_models[-1:]
        last_status: int | None = None

        for candidate_model in models_to_try:
            key_indices = self._ordered_key_indices()
            for key_idx in key_indices:
                key_val = self.api_keys[key_idx]
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{candidate_model}:generateContent?key={key_val}"
                )
                try:
                    resp = self._client.post(url, json=payload)
                    last_status = resp.status_code
                    if resp.status_code == 200:
                        return resp.json(), 200
                    logger.warning(
                        "Gemini HTTP %s (%s, key#%d): %s",
                        resp.status_code,
                        candidate_model,
                        key_idx,
                        resp.text[:250],
                    )
                    if resp.status_code in (429, 403):
                        self._key_cooldown_until[key_idx] = time.monotonic() + 120.0
                        continue
                    if resp.status_code == 404:
                        self._bad_models_until[candidate_model] = time.monotonic() + 600.0
                        break
                    if resp.status_code == 400:
                        return None, 400
                    if resp.status_code == 503:
                        self._bad_models_until[candidate_model] = time.monotonic() + 120.0
                        break
                    if resp.status_code in (500, 502, 504):
                        continue
                    return None, resp.status_code
                except (httpx.HTTPError, ValueError) as err:
                    logger.warning("Gemini request failed (%s, key#%d): %s", candidate_model, key_idx, err)
                    continue
        return None, last_status

    def _post_generate(self, model_name: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        all_candidates = [model_name] + [m for m in _GEMINI_FALLBACK_MODELS if m != model_name]
        data, _ = self._post_generate_with_models(all_candidates, payload)
        return data

    def generate_reply(
        self,
        system_prompt: str,
        history: list[dict[str, Any]],
        user_text: str,
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        use_google_search: bool = False,
    ) -> str | None:
        """Generate a roleplay reply via Gemini API (text, multimodal, or Google Search grounded)."""
        if not self.api_keys:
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

        base_payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.9,
                "topP": 0.95,
                "maxOutputTokens": 450,
            },
        }

        all_candidates = [self.model] + [m for m in _GEMINI_FALLBACK_MODELS if m != self.model]
        data: dict[str, Any] | None = None
        if use_google_search:
            grounded_payload = dict(base_payload)
            grounded_payload["tools"] = [{"google_search": {}}]
            data, status = self._post_generate_with_models(all_candidates, grounded_payload)
            if data is None and status == 400:
                logger.info("Google Search tool rejected (400); retrying without tools")
                data, _ = self._post_generate_with_models(all_candidates, base_payload)
        else:
            data, _ = self._post_generate_with_models(all_candidates, base_payload)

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
            if not reply:
                return None
            if use_google_search:
                domains = _extract_grounding_domains(data)
                if domains and "</voice>" in reply:
                    head, sep, tail = reply.partition("<voice>")
                    reply = f"{head.strip()} (Manba: {', '.join(domains)})\n{sep}{tail}"
            return reply
        except (KeyError, IndexError, TypeError, AttributeError) as err:
            logger.warning("Unexpected Gemini response format: %s", err)
            return None

    def generate_image(
        self,
        prompt: str,
        reference_bytes: bytes | None = None,
        reference_mime: str = "image/jpeg",
    ) -> tuple[bytes | None, str | None]:
        """Generate or edit an image using Gemini native image output models."""
        if not self.api_keys or not prompt.strip():
            return None, None

        user_parts: list[dict[str, Any]] = []
        if reference_bytes and reference_mime:
            user_parts.append(
                {
                    "inline_data": {
                        "mime_type": reference_mime,
                        "data": base64.b64encode(reference_bytes).decode("ascii"),
                    }
                }
            )
        user_parts.append({"text": prompt.strip()})

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": user_parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
            },
        }
        data, _ = self._post_generate_with_models(list(_GEMINI_IMAGE_MODELS), payload)
        if data is None:
            return None, None

        try:
            candidates = data.get("candidates") or []
            if not candidates:
                return None, None
            parts = candidates[0].get("content", {}).get("parts", [])
            img_bytes: bytes | None = None
            text_parts: list[str] = []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data") and img_bytes is None:
                    img_bytes = base64.b64decode(inline["data"])
                elif part.get("text") and not part.get("thought"):
                    text_parts.append(str(part["text"]).strip())
            caption = " ".join(text_parts).strip() or None
            return img_bytes, caption
        except Exception as err:
            logger.warning("Gemini generate_image parse failed: %s", err)
            return None, None

    def extract_memory_delta(
        self,
        recent_messages: list[dict[str, Any]],
        existing_facts: dict[str, str],
        current_summary: str,
        current_utc_iso: str = "",
    ) -> dict[str, Any] | None:
        """Analyze recent conversation in JSON mode to extract facts, events, inside_jokes, and summary."""
        if not self.api_keys or not recent_messages:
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
