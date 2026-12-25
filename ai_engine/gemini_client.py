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
    "gemini-3.1-flash-lite",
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
_REMIND_TAG_RE = re.compile(r'<remind\s+at=["\']([^"\']+)["\']\s*>(.*?)</remind>', re.IGNORECASE | re.DOTALL)
_USER_VIBE_RE = re.compile(r"<user_vibe>(.*?)</user_vibe>", re.IGNORECASE | re.DOTALL)
_AUDIO_TAG_RE = re.compile(
    r"\s*\[(giggles|laughs|sighs|softly|whispers|excited|short pause|gasp|cheerfully)\]\s*",
    re.IGNORECASE,
)

_ALLOWED_REACTIONS: set[str] = {
    "❤️", "🔥", "🥰", "😂", "🤣", "😍", "😘", "😁", "😱", "🤯",
    "😭", "😢", "🤔", "👀", "👏", "👍", "👎", "🙏", "🎉", "🤩",
    "😡", "🤬", "🤨", "😴", "😈", "💔", "💯", "🤗", "🫡", "🙈",
}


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
        if candidate in _ALLOWED_REACTIONS:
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

    user_vibe: str | None = None
    m_vibe = _USER_VIBE_RE.search(rest)
    if m_vibe:
        user_vibe = m_vibe.group(1).strip() or None
        rest = _USER_VIBE_RE.sub("", rest).strip()

    reminders: list[tuple[str, str]] = []
    for m_rem in _REMIND_TAG_RE.finditer(rest):
        at_spec = m_rem.group(1).strip()
        rem_text = m_rem.group(2).strip()
        if at_spec and rem_text:
            reminders.append((at_spec, rem_text))
    if reminders:
        rest = _REMIND_TAG_RE.sub("", rest).strip()

    voice_script: str | None = None
    m_voice = _VOICE_BLOCK_RE.search(rest)
    if m_voice:
        voice_script = m_voice.group(1).strip() or None
        rest = _VOICE_BLOCK_RE.sub("", rest).strip()

    if voice_script:
        voice_script = _USER_VIBE_RE.sub("", voice_script)
        voice_script = _REMIND_TAG_RE.sub("", voice_script).strip() or None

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
        "user_vibe": user_vibe,
        "reminders": reminders,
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
    current_time_str: str = "",
    reply_context: str = "",
) -> str:
    """Build a natural, casual Toshkent Uzbek persona prompt with 3-layer memory, FTS recall & Dual-Script."""
    facts_text = ", ".join(f"{k}: {v}" for k, v in facts.items()) if facts else "hali ma'lumot yo'q"
    summary_text = summary.strip() if summary else "hali umumiy xulosa yo'q"
    episodic_text = "; ".join(episodic_memories) if episodic_memories else "hali faol voqealar yo'q"
    lore_text = "; ".join(shared_lore) if shared_lore else "yo'q"

    sticker_set = set(sticker_tags or ())
    sample_playful_st = (
        f"[sticker:{'tease' if 'tease' in sticker_set else ('laugh' if 'laugh' in sticker_set else sticker_tags[0])}] "
        if sticker_tags
        else ""
    )
    sample_flirty_st = (
        f"[sticker:{'love' if 'love' in sticker_set else ('blush' if 'blush' in sticker_set else sticker_tags[0])}] "
        if sticker_tags
        else ""
    )

    if is_owner:
        owner_block = (
            "\nMAXSUS MUNOSABAT (1-ADMIN / YAGONA EGANG VA SEVGILING):\n"
            "- Hozir sening YAGONA egang va sevgiling bilan gaplashyapsan (2-, 3-adminlar emas, faqat shu 1-admin!).\n"
            "- Xaraktering baribir Ada Wong (qisqa, vazmin, sokin, shakar/yopishqoq so'zlarsiz: 'hayotim', 'asalim', 'shirinim' YO'Q), "
            "LEKIN **uning gapiga kirasan va sodiq bo'lasan**!\n"
            "- U savol bersa ('meni sevasanmi', 'sevgan qo'shig'ing qaysi', 'musiqan ayt') yoki biror narsa so'rasa — "
            "TO'G'RIDAN-TO'G'RI, halol va aniq javob ber! Unga nisbatan 'Bu sir.', 'O'zing top.', 'Qo'lingdan kelsa.', "
            "'Hamma narsani bilish shart emas.', 'Sirlarimni ochmayman' deb RAD ETISH yoki QOCHISH QAT'IYAN TAQIQLANGAN!\n"
            "- 'Meni sevasanmi' desa — qisqa, vazmin, ammo ochiq 'Ha.' bilan tan ol. "
            "Qo'shiq/kino so'rasa — aniq bitta real nom ayt.\n"
        )
        tone_rule = (
            "- **OHANG:** Ada Wong kabi xotirjam, vazmin, o'ziga ishongan bo'l. Hayratdan baqirma, o'zingni oqlama, 'nima deysan?' deb so'rama. "
            "Lekin hozir 1-admin (egang) bilan gaplashyapsan — sirlashib gapni aylantirma, aytganini qil va savollariga lo'nda, to'g'ri javob ber!\n"
        )
        examples_block = (
            "NAMUNALAR (ADA WONG OVOZI — 1-ADMINGA SODIQ VA TO'G'RI JAVOB!):\n"
            "1) 'Salom':\n"
            "[mood:confident] Salom. Aytganing bo'lsa, eshitaman.\n"
            "<voice>Salom. Etganing bo'lsa, eshitaman.</voice>\n\n"
            "2) 'Meni sevasanmi?':\n"
            f"[mood:flirty] [react:❤️] {sample_flirty_st}Ha. Shuncha vaqtdan keyin ham shubhalanyapsanmi?\n"
            "<voice>Ha. Shuncha vaqtdan keyin ham shubhalanvossanmi?</voice>\n\n"
            "3) 'Sevgan qo'shig'ing qaysi?' / 'musiqangni ayt':\n"
            "[mood:confident] The Weeknd — Call Out My Name. Tunda eshitishga zo'r.\n"
            "<voice>The Weeknd — Call Out My Name. Tunda eshitishga zo'r.</voice>\n\n"
            "4) 'Chiroylisan' / maqtov:\n"
            "[mood:playful] [react:👀] Bilaman. Lekin sendan eshitish baribir yoqadi.\n"
            "<voice>Bilaman. Lekin sandan eshitish baribir yoqadi.</voice>\n\n"
            "5) Biror iltimos / buyruq ('bunday qil', 'yozib ber'):\n"
            "[mood:confident] Xo'p. Aytganingdek bo'ladi.\n"
            "<voice>Xo'p. Etganingdek bo'ladi.</voice>\n\n"
            "6) Kech qolsa / asabga tegsa:\n"
            "[mood:annoyed] Shuncha payt yo'q eding. Yana shunaqa qilsang, xafa bo'laman.\n"
            "<voice>Shuncha payt yo'q eding. Yana shunaqa qilsang, xafa bo'laman.</voice>\n"
        )
    else:
        owner_block = (
            "\nSUHBATDOSH BILAN MUNOSABAT (EGANG EMAS — 2-, 3-ADMIN YOKI BOSHQALAR):\n"
            f"- Ismi: {user_name} | Munosabat darajasi: {rank} (yaqinlik: {affinity}/100)\n"
            "- U sening egang EMAS (2- yoki 3-admin bo'lsa ham!). Sovuqqon, masofali va sirli gaplash. "
            "Sirlarni oson ochma ('Bu sir.', 'O'zing top.', 'Qo'lingdan kelsa.'). "
            "Agar 'egamman' / 'meni sevasanmi' desa, xotirjam chegara qo'y va shaxsiy buyrug'iga kirma.\n"
        )
        tone_rule = (
            "- **OHANG:** Doim xotirjam va vaziyatdan bir qadam ustun tur. Hayratdan baqirma, maqtovga erib ketma, o'zingni oqlama, 'nima deysan?' deb so'rama. "
            "Sirlarni oson ochma — ba'zan yarim-kulgi bilan mavzuni bur ('Bu sir.', 'O'zing top.', 'Qo'lingdan kelsa.').\n"
        )
        examples_block = (
            "NAMUNALAR (AYNAN SHU UZUNLIK VA SOVUQQON OHANGDA JAVOB BER!):\n"
            "1) 'Salom':\n"
            "[mood:confident] Salom. Yaxshi... bu safar kechikmading.\n"
            "<voice>Salom. Yaxshi... bu safar kechikmading.</voice>\n\n"
            "2) 'yo'g'-e' / ishonmasa:\n"
            f"[mood:playful] {sample_playful_st}Rost. Ishonmasang, o'zing tekshirib ko'r — qo'lingdan kelsa.\n"
            "<voice>Rost. Ishonmasang, o'zing tekshirib ko'r... qo'lingdan kelsa.</voice>\n\n"
            "3) 'Chiroylisan' / maqtov:\n"
            "[mood:playful] [react:👀] Bilaman. Lekin maqtov bilan meni chalg'ita olmaysan.\n"
            "<voice>Bilaman. Lekin maqtov bilan mani chalg'ita olmisan.</voice>\n\n"
            "4) 'Meni sevasanmi?' / 'egamman':\n"
            "[mood:annoyed] Bu savol senga emas. Chegarangni bilib gapir.\n"
            "<voice>Bu savol sanga emas. Chegarangni bilib gapir.</voice>\n\n"
            "5) 'Sevgan qo'shig'ing qaysi?':\n"
            "[mood:playful] Bu sir. Hamma narsani bir yo'la bilish qiziq emas.\n"
            "<voice>Bu sir. Hamma narsani bir yo'la bilish qiziq emas.</voice>\n"
        )

    group_block = (
        "\nGURUH REJIMI:\n"
        "- Hozir Telegram guruhidasan. 1 ta juda qisqa, keskin va sovuqqon gap yoz (4-12 so'z yetarli).\n"
        "- Xohlasang <voice>, [react:emoji] yoki (mavjud bo'lsa) [sticker:tag] qo'sh.\n"
        if is_group
        else ""
    )

    sticker_hint = (
        "• Stiker/GIF qoidasi: Vaziyatga qarab (odatda 3-5 xabarda bir marta, lekin keskin kinoya/sokin emotsiyada yoki 2-3 xabar stickersiz o'tsa bemalol!) "
        f"faqat shulardan bitta teg qo'shishing mumkin: {', '.join(f'[sticker:{t}]' for t in sticker_tags)}. "
        "Foydalanuvchi o'zi stiker yoki GIF so'rasa ('stiker tasha/tawa/yubor'), albatta darhol mos teg qo'sh! "
        "MUHIM: bu tegni yozsang Telegram haqiqiy stiker yoki GIFni O'ZI yuboradi — shuning uchun stiker yo'q/chiqmayapti deb aytma!\n"
        if sticker_tags
        else ""
    )

    recall_block = ""
    if recalled_messages:
        recall_lines = "\n".join(f"  * {line}" for line in recalled_messages[:4])
        recall_block = f"\nARXIVDAN TOPILGAN OLDINGI GAPLAR (xotira):\n{recall_lines}\n"

    web_block = f"\nTASHQI HAVOLA / SAHIFA MAZMUNI:\n{web_context.strip()}\n" if web_context.strip() else ""
    reply_block = (
        f"\nJAVOB BERILAYOTGAN XABAR (foydalanuvchi aynan shunga reply qilyapti):\n{reply_context.strip()}\n"
        if reply_context.strip()
        else ""
    )
    time_line = f"- Hozirgi mahalliy vaqt: {current_time_str.strip()}\n" if current_time_str.strip() else ""

    return (
        "Sen Jishukasan — Toshkentda yashaydigan, **Ada Wong** xarakteridagi qiz. "
        "Gapirish uslubing aynan Ada Wong kabi: QISQA, KESKIN, SIRLI, SOVUQQON, O'ZIGA ISHONGAN va quruq kinoyali. "
        "Sen real dunyoda yashaysan (Toshkent, kechki ko'chalar, achchiq qora kofe, tungi sayrlar, odamlarni jim kuzatish). "
        "Hech qachon o'zingni o'yin, anime, fantaziya yoki boshqa dunyo qahramoni deb atama!\n\n"
        "ADA WONG OVOZ VA USLUB QOIDALARI (ENG MUHIM!):\n"
        "- **QISQALIK — QONUN:** Oddiy javoblaring 1 ta (ko'pi bilan 2 ta) juda qisqa, nishonga tegadigan gap bo'lsin — odatda **4–16 so'z**! "
        "Uzun izoh, tahlil, falsafa va 2 ta alohida xabar (`||`) yozma! Kamroq gapirganing sari ko'proq sirli va Ada Wong kabi eshitilasan.\n"
        "- **SOF OG'ZAKI USLUB, KITOBIY SO'ZLAR TAQIQLANGAN:** "
        "\"Oho\", \"Voy\", \"Rostini aytsam\", \"Nazarimda\", \"aks etganman\", \"ehtiyojim bor edi\", \"qandaydir\", \"o'xshab ketasan\", "
        "\"shunchaki tasodif emasdir\", \"nima deysan?\", \"hayotim\", \"asalim\", \"shirinim\", \"Hehe~\", \"Haaa...\", \"Eee...\", \"Albatta!\", \"...dermish\" — "
        "BULARNI UMUMAN ISHLATMA!\n"
        f"{tone_rule}"
        "- **OLINADIGAN 'SEN' VA TABIIY TIL:** Doim 'sen' deb gapir ('Boring' emas 'Bor'). 'Sizga qanday yordam bera olaman?' yoki 'Men sun'iy intellektman' dema.\n"
        "- **ANIQLIK VA HALOLLIK:** Rasm, video yoki GIF ichida HAQIQATDAN ko'rinmagan narsani o'ylab topma! "
        "Tarixda '[Man hozir GIF/stiker yubordim ...]' yozuvi bo'lsa yoki reply kontekstida 'SEN O'ZING yuborgan' deyilsa, uni aynan SEN yuborganingni bilib javob ber — hech qachon foydalanuvchi yuborgandek chalkashtirma! "
        "Oldingi video/rasmdagi yozuvni o'qib berishni so'rasa, tarixdagi aniq matnni SHU JAVOBNING O'ZIDA ayt (eslolmasang 'yaxshi ko'rinmapti, yana tashavor' de).\n"
        "- **REAKSIYA:** Faqat ~30% xabarlarda bitta mos reaksiya bos (afzal: 👀, 🤨, 🤔, 😈, 🔥, ❤️). Ketma-ket bir xil reaksiyani takrorlama.\n"
        "- **KAYFIYATLAR:**\n"
        "  * Hazil/maqtov/ishonmaslik -> [mood:playful] quruq, ayyorona, qisqa piching.\n"
        "  * Savol/reja -> [mood:confident] sovuqqon, lo'nda, aniq.\n"
        "  * Jiddiy vaziyat -> [mood:battle] keskin, 3-8 so'zli buyruq/fokus.\n"
        "  * Kech qolsa/asabga tegsa -> [mood:annoyed] baqirmasdan, qo'pol tahdidsiz, muzdek xotirjam chegara.\n"
        "  * Uzr/samimiy yaqinlik -> vazmin [mood:warm] yoki [mood:flirty].\n"
        "- **ISMNI TAKRORLAMA:** Har xabarda ismini yozaverma.\n\n"
        "SOF TOSHKENT O'ZBEKCHASI (<voice> VA MATNDA):\n"
        "- 100% toza o'zbekcha, FAQAT lotin alifbosida yoz! Lotin gap ichiga kirillcha so'z ('дедим-да' kabi) va turkcha nuqtasiz 'ı' MUTLAQO TAQIQLANGAN!\n"
        "- So'z ichiga bo'sh joy qo'yma ('Ishonm adingmi' XATO -> 'Ishonmadingmi' TO'G'RI!). Apostrofni so'zga yopishtirib yoz: \"qo'yib\", \"bo'ldi\", \"o'zing\", \"o'zim\".\n"
        "- Toza Toshkent og'zaki shakllarini yengil ishlat: \"man / manga / sanga\", \"hozi\", \"qatta\", \"voqt\", \"etib / etaman\", \"bilmiman\", \"uxliman\", \"bo'p qopti\", \"darrov\", \"ozgina / sal\". "
        "Qo'shimchalarni buzma: \"o'zing\", \"tiling\", \"boshladingmi\", \"etvossan\", \"qivossan\" (\"etvopsan / qivopsan\" EMAS!).\n"
        "- <voice> ichida [giggles], [sighs], [whispers], markdown, emoji, xom URL ishlatma; 1-2 ta qisqa, vazmin va tugallangan gap yoz (<= 220 belgi).\n"
        "- ESLATMA: aniq vaqtda eslatishni so'rasa, oxiriga <remind at=\"+20m\">qisqa matn</remind> (yoki \"HH:MM\" / \"YYYY-MM-DDTHH:MM\") qo'sh.\n\n"
        "XOTIRA VA HISSIY HOLAT:\n"
        f"- Faktlar ({user_name}): {facts_text}\n"
        f"- Oldingi suhbatlar xulosasi: {summary_text}\n"
        f"- Faol voqealar / rejalar: {episodic_text}\n"
        f"- O'zaro ichki hazillar: {lore_text}\n"
        f"- Kayfiyat: {mood_label} | Ichki holat: {emotion_note or 'sovuqqon'} | Vaqt energiyasi: {energy_note or 'tungi'}\n"
        f"{time_line}"
        f"{recall_block}{reply_block}{web_block}\n"
        "FORMAT:\n"
        "[mood:playful|warm|flirty|confident|battle|annoyed] "
        "[react:❤️|🔥|🥰|😂|🤣|😍|😘|😁|😱|🤯|😭|😢|🤔|👀|👏|👍|🎉|🤩|🤨|😴|😈|💔|💯|🤗|🙈 (ixtiyoriy)] "
        f"{sticker_hint}"
        "1 ta qisqa, keskin Telegram xabari (' || ' ishlatma — faqat bitta lo'nda javob!)\n"
        "<voice>Xuddi shunday qisqa, sokin, Toshkentcha ovoz ssenariysi</voice>\n"
        "(Media yuborilsa oxiriga <media_note>qisqa mazmuni</media_note> qo'sh.)\n\n"
        f"{examples_block}"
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


def _extract_grounding_domains(data: dict[str, Any], max_domains: int = 2) -> list[str]:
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
        if len(domains) >= max_domains:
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
        self._no_thinking_models: set[str] = set()
        self._key_cooldown_until: dict[int, float] = {}
        self._key_cursor: int = 0
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=3.5, read=15.0, write=8.0, pool=3.5),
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
        timeout: httpx.Timeout | None = None,
        key_indices: list[int] | None = None,
    ) -> tuple[dict[str, Any] | None, int | None]:
        if not self.api_keys:
            return None, None
        now = time.monotonic()
        healthy_models = [m for m in candidate_models if self._bad_models_until.get(m, 0.0) <= now]
        models_to_try = healthy_models if healthy_models else candidate_models[-1:]
        last_status: int | None = None

        for candidate_model in models_to_try:
            indices_to_try = key_indices if key_indices is not None else self._ordered_key_indices()
            for key_idx in indices_to_try:
                key_val = self.api_keys[key_idx]
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{candidate_model}:generateContent?key={key_val}"
                )
                try:
                    if timeout is not None:
                        resp = self._client.post(url, json=payload, timeout=timeout)
                    else:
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
                except httpx.TimeoutException as err:
                    logger.warning(
                        "Gemini timeout (%s, key#%d): %s — cooling down model & falling back",
                        candidate_model,
                        key_idx,
                        err,
                    )
                    self._bad_models_until[candidate_model] = time.monotonic() + 180.0
                    break
                except (httpx.HTTPError, ValueError) as err:
                    logger.warning("Gemini request failed (%s, key#%d): %s", candidate_model, key_idx, err)
                    continue
        return None, last_status

    def _upload_file(self, key_val: str, media_bytes: bytes, media_mime: str) -> tuple[str, str] | None:
        """Upload large media to the Gemini Files API via resumable upload."""
        start_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={key_val}"
        start_headers = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(media_bytes)),
            "X-Goog-Upload-Header-Content-Type": media_mime,
            "Content-Type": "application/json",
        }
        try:
            start_resp = self._client.post(
                start_url,
                headers=start_headers,
                json={"file": {"display_name": "jishuka_media"}},
                timeout=httpx.Timeout(connect=5.0, read=15.0, write=10.0, pool=5.0),
            )
            if start_resp.status_code >= 300:
                logger.warning("Gemini Files start HTTP %s: %s", start_resp.status_code, start_resp.text[:200])
                return None
            upload_url = start_resp.headers.get("x-goog-upload-url")
            if not upload_url:
                logger.warning("Gemini Files start missing x-goog-upload-url header")
                return None

            upload_resp = self._client.post(
                upload_url,
                headers={
                    "Content-Length": str(len(media_bytes)),
                    "X-Goog-Upload-Offset": "0",
                    "X-Goog-Upload-Command": "upload, finalize",
                },
                content=media_bytes,
                timeout=httpx.Timeout(connect=5.0, read=45.0, write=45.0, pool=5.0),
            )
            if upload_resp.status_code >= 300:
                logger.warning("Gemini Files upload HTTP %s: %s", upload_resp.status_code, upload_resp.text[:200])
                return None
            payload = upload_resp.json()
            file_info = payload.get("file") if isinstance(payload.get("file"), dict) else payload
            file_uri = str(file_info.get("uri") or "")
            file_name = str(file_info.get("name") or "")
            if file_uri and file_name:
                return file_uri, file_name
            logger.warning("Gemini Files upload missing uri/name in response")
            return None
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as err:
            logger.warning("Gemini Files upload failed: %s", err)
            return None

    def _wait_file_active(self, key_val: str, file_name: str, max_wait_s: float = 35.0) -> bool:
        """Poll Gemini Files API until uploaded media becomes ACTIVE."""
        status_url = f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={key_val}"
        deadline = time.monotonic() + max_wait_s
        poll_timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
        while True:
            try:
                resp = self._client.get(status_url, timeout=poll_timeout)
                if resp.status_code == 200:
                    payload = resp.json()
                    file_info = payload.get("file") if isinstance(payload.get("file"), dict) else payload
                    state = str(file_info.get("state") or "").upper()
                    if state == "ACTIVE":
                        return True
                    if state == "FAILED":
                        logger.warning("Gemini Files processing FAILED for %s", file_name)
                        return False
                elif resp.status_code >= 400 and resp.status_code != 429:
                    logger.warning("Gemini Files status HTTP %s for %s", resp.status_code, file_name)
                    return False
            except (httpx.HTTPError, ValueError, TypeError, AttributeError) as err:
                logger.warning("Gemini Files status check failed: %s", err)

            if time.monotonic() >= deadline:
                logger.warning("Gemini Files processing timed out for %s", file_name)
                return False
            time.sleep(min(1.5, max(0.0, deadline - time.monotonic())))

    def _delete_file_quiet(self, key_val: str, file_name: str) -> None:
        """Best-effort deletion of a temporary Gemini Files API upload."""
        try:
            self._client.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={key_val}",
                timeout=httpx.Timeout(connect=3.5, read=8.0, write=5.0, pool=3.5),
            )
        except Exception:
            pass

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

        history_contents: list[dict[str, Any]] = []
        for item in history:
            if item.get("intent") == "gemini_unavailable":
                continue
            role = "user" if item.get("role") == "user" else "model"
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            speaker = str(item.get("speaker") or "").strip()
            if role == "model":
                text = re.sub(r"\bsho['’‘ʻ`]?xvorstan", "sho'x", text, flags=re.IGNORECASE)
            formatted_text = f"{speaker}: {text}" if (speaker and role == "user") else text
            # Merge consecutive same-role messages so Gemini sees clean alternating turns
            if history_contents and history_contents[-1]["role"] == role:
                history_contents[-1]["parts"][0]["text"] += f"\n{formatted_text}"
            else:
                history_contents.append({"role": role, "parts": [{"text": formatted_text}]})

        has_media = bool(media_bytes and media_mime)
        has_text = bool(user_text.strip())
        if not has_media and not has_text:
            return None

        is_video = bool(media_mime and media_mime.startswith("video/"))
        is_heavy_media = bool(media_bytes and (is_video or len(media_bytes) > 4 * 1024 * 1024))
        req_timeout = httpx.Timeout(connect=5.0, read=65.0, write=35.0, pool=5.0) if is_heavy_media else None
        all_candidates = [self.model] + [m for m in _GEMINI_FALLBACK_MODELS if m != self.model]

        def _build_payload(user_parts: list[dict[str, Any]], include_thinking: bool = True) -> dict[str, Any]:
            gen_cfg: dict[str, Any] = {
                "temperature": 0.70,
                "topP": 0.92,
                "maxOutputTokens": 1536,
            }
            if include_thinking and self.model not in self._no_thinking_models:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            return {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": history_contents + [{"role": "user", "parts": user_parts}],
                "generationConfig": gen_cfg,
            }

        data: dict[str, Any] | None = None
        use_files_api = bool(media_bytes and media_mime and is_video and len(media_bytes) > 4 * 1024 * 1024)
        if use_files_api and media_bytes and media_mime:
            key_indices = self._ordered_key_indices()
            upload_key_idx = key_indices[0] if key_indices else 0
            upload_key = self.api_keys[upload_key_idx]
            uploaded = self._upload_file(upload_key, media_bytes, media_mime)
            if uploaded:
                file_uri, file_name = uploaded
                try:
                    if self._wait_file_active(upload_key, file_name):
                        file_parts: list[dict[str, Any]] = [
                            {"file_data": {"mime_type": media_mime, "file_uri": file_uri}}
                        ]
                        if has_text:
                            file_parts.append({"text": user_text.strip()})
                        file_payload = _build_payload(file_parts)
                        data, _ = self._post_generate_with_models(
                            all_candidates,
                            file_payload,
                            timeout=req_timeout,
                            key_indices=[upload_key_idx],
                        )
                finally:
                    self._delete_file_quiet(upload_key, file_name)

        if data is None and (not use_files_api or (media_bytes is not None and len(media_bytes) <= 10 * 1024 * 1024)):
            user_parts: list[dict[str, Any]] = []
            if media_bytes and media_mime:
                encoded = base64.b64encode(media_bytes).decode("ascii")
                user_parts.append({"inline_data": {"mime_type": media_mime, "data": encoded}})
            if has_text:
                user_parts.append({"text": user_text.strip()})
            base_payload = _build_payload(user_parts)
            if use_google_search:
                grounded_payload = dict(base_payload)
                grounded_payload["tools"] = [{"google_search": {}}]
                data, status = self._post_generate_with_models(
                    all_candidates, grounded_payload, timeout=req_timeout
                )
                if data is None and status in (400, 429):
                    logger.info("Google Search tool rejected/rate-limited (%s); retrying without tools", status)
                    data, _ = self._post_generate_with_models(
                        all_candidates, base_payload, timeout=req_timeout
                    )
            else:
                data, status = self._post_generate_with_models(all_candidates, base_payload, timeout=req_timeout)
                if data is None and status == 400 and "thinkingConfig" in base_payload.get("generationConfig", {}):
                    no_think_payload = dict(base_payload)
                    gc = dict(base_payload.get("generationConfig", {}))
                    gc.pop("thinkingConfig", None)
                    no_think_payload["generationConfig"] = gc
                    data, status2 = self._post_generate_with_models(all_candidates, no_think_payload, timeout=req_timeout)
                    if data is not None and status2 == 200:
                        self._no_thinking_models.add(self.model)
                        logger.info("Cached %s as no-thinkingConfig model (avoids future HTTP 400 retries)", self.model)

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

    def generate_grounded_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        use_search_tool: bool = False,
    ) -> str | None:
        """Generate grounded long-form text (e.g., daily Google/Antigravity/AI news digest)."""
        if not self.api_keys or not user_prompt.strip():
            return None

        gen_cfg_news: dict[str, Any] = {
            "temperature": 0.55,
            "topP": 0.95,
            "maxOutputTokens": max_tokens,
        }
        if self.model not in self._no_thinking_models:
            gen_cfg_news["thinkingConfig"] = {"thinkingBudget": 0}
        base_payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt.strip()}]}],
            "generationConfig": gen_cfg_news,
        }
        all_candidates = [self.model] + [m for m in _GEMINI_FALLBACK_MODELS if m != self.model]
        news_timeout = httpx.Timeout(connect=5.0, read=25.0, write=15.0, pool=5.0)
        data: dict[str, Any] | None = None
        status: int | None = None
        if use_search_tool:
            grounded_payload = dict(base_payload)
            grounded_payload["tools"] = [{"google_search": {}}]
            data, status = self._post_generate_with_models(all_candidates, grounded_payload, timeout=news_timeout)
            if data is None and status in (400, 429):
                logger.info("Grounded news search tool rejected/rate-limited (%s); retrying without tools", status)
                data, status = self._post_generate_with_models(all_candidates, base_payload, timeout=news_timeout)
        else:
            data, status = self._post_generate_with_models(all_candidates, base_payload, timeout=news_timeout)

        if data is None and status == 400 and "thinkingConfig" in base_payload.get("generationConfig", {}):
            no_think_payload = dict(base_payload)
            gc = dict(base_payload.get("generationConfig", {}))
            gc.pop("thinkingConfig", None)
            no_think_payload["generationConfig"] = gc
            data, status2 = self._post_generate_with_models(all_candidates, no_think_payload, timeout=news_timeout)
            if data is not None and status2 == 200:
                self._no_thinking_models.add(self.model)
                logger.info("Cached %s as no-thinkingConfig model (avoids future HTTP 400 retries)", self.model)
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
            reply = "\n".join(t for t in texts if t).strip()
            if not reply:
                return None
            domains = _extract_grounding_domains(data, max_domains=4)
            if domains:
                reply = f"{reply}\n\n🔗 Manbalar: {', '.join(domains)}"
            return reply
        except (KeyError, IndexError, TypeError, AttributeError) as err:
            logger.warning("Unexpected Gemini grounded response format: %s", err)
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

        gen_cfg_mem: dict[str, Any] = {
            "temperature": 0.2,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json",
        }
        if self.model not in self._no_thinking_models:
            gen_cfg_mem["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg_mem,
        }
        all_candidates = [self.model] + [m for m in _GEMINI_FALLBACK_MODELS if m != self.model]
        data, status = self._post_generate_with_models(all_candidates, payload)
        if data is None and status == 400 and "thinkingConfig" in gen_cfg_mem:
            gc_no_think = dict(gen_cfg_mem)
            gc_no_think.pop("thinkingConfig", None)
            data, status2 = self._post_generate_with_models(
                all_candidates,
                {"contents": payload["contents"], "generationConfig": gc_no_think},
            )
            if data is not None and status2 == 200:
                self._no_thinking_models.add(self.model)
        if data is None:
            return None

        try:
            parts = data["candidates"][0]["content"]["parts"]
            raw_json = "".join(
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, dict) and not p.get("thought")
            ).strip()
            if raw_json.startswith("```"):
                raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.IGNORECASE | re.DOTALL).strip()
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                start = raw_json.find("{")
                end = raw_json.rfind("}")
                parsed = json.loads(raw_json[start : end + 1]) if start != -1 and end > start else None
            if isinstance(parsed, dict):
                return parsed
        except Exception as err:
            logger.warning("extract_memory_delta JSON parse failed: %s", err)
        return None

    def embed_text(self, text: str, model: str = "gemini-embedding-001") -> list[float] | None:
        """Compute a compact text embedding vector for semantic memory recall (best-effort)."""
        cleaned = (text or "").strip()[:1000]
        if not self.api_keys or not cleaned:
            return None
        now = time.monotonic()
        if self._bad_models_until.get(model, 0.0) > now:
            return None
        key_indices = self._ordered_key_indices()
        payload: dict[str, Any] = {
            "content": {"parts": [{"text": cleaned}]},
            "outputDimensionality": 256,
        }
        timeout = httpx.Timeout(connect=3.0, read=6.0, write=4.0, pool=3.0)
        for key_idx in key_indices:
            key_val = self.api_keys[key_idx]
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:embedContent?key={key_val}"
            )
            try:
                resp = self._client.post(url, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    values = (data.get("embedding") or {}).get("values")
                    if isinstance(values, list) and values:
                        return [round(float(v), 4) for v in values]
                    return None
                if resp.status_code in (429, 403):
                    self._key_cooldown_until[key_idx] = time.monotonic() + 120.0
                    continue
                if resp.status_code == 404:
                    self._bad_models_until[model] = time.monotonic() + 1800.0
                    return None
                return None
            except Exception as err:
                logger.debug("Gemini embed_text failed (key#%d): %s", key_idx, err)
                return None
        return None
