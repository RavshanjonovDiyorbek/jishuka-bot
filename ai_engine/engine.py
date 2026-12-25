"""Core Jishuka AI conversation engine with 3-layer memory, Dual-Script replies, and proactive check-ins."""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ai_engine.emotion import circadian_energy, is_night_time, update_emotional_state
from ai_engine.gemini_client import GeminiClient, build_system_prompt, parse_dual_reply
from ai_engine.guard import dedupe_opener, sanitize_uzbek_reply
from ai_engine.knowledge import (
    CONTEXT_HANDLERS,
    FALLBACK_RESPONSES,
    INTENTS,
    MOODS,
    get_rank,
)
from ai_engine.memory import MemoryStore
from ai_engine.nlp import TfidfIndex, analyze_sentiment, extract_facts, normalize_text
from ai_engine.sticker_ai import (
    STICKER_TAGS,
    STICKER_TAG_LABELS,
    build_sticker_grid_jpeg,
    classify_sticker_emoji,
    normalize_sticker_tag,
    parse_grid_classification,
    parse_grid_classification_rich,
    resolve_saved_sticker_tag,
)
from ai_engine.web_tools import (
    extract_urls,
    fetch_daily_ai_news_headlines,
    fetch_url_context,
    filter_fresh_headlines,
    headline_dedup_key,
    needs_web_search,
)
from ai_engine.zanslab_client import ZanslabClient

VALID_AI_PROVIDERS: tuple[str, ...] = ("auto", "gemini", "zanslab", "local")

logger = logging.getLogger("jishuka-engine")

LEARNED_THRESHOLD = 0.42
INTENT_THRESHOLD = 0.28

_RECALL_CUES: tuple[str, ...] = (
    "eslaysanmi",
    "esingdami",
    "oldin",
    "o'tgan safar",
    "otgan safar",
    "avval",
    "qachon",
    "nima deganding",
    "aytgan edim",
    "gaplashgan",
)

_RECALL_STOPWORDS: set[str] = set(_RECALL_CUES) | {
    "men", "man", "sen", "senga", "menga", "manga", "sanga", "biz", "nima", "haqida",
    "edi", "edim", "bilan", "uchun", "yana", "mana", "o'sha", "osha", "bir", "bu",
}

_UZ_WEEKDAYS: dict[int, str] = {
    0: "dushanba",
    1: "seshanba",
    2: "chorshanba",
    3: "payshanba",
    4: "juma",
    5: "shanba",
    6: "yakshanba",
}

_URGENT_MEMORY_CUES: tuple[str, ...] = (
    "eslat",
    "imtihon",
    "uchrashuv",
    "tug'ilgan kun",
    "tugilgan kun",
    "ismim",
    "ishim",
    "ishlayman",
    "o'qiyman",
    "oqiyman",
    "ko'chdim",
    "kochdim",
    "kasal",
    "to'y",
    "safar",
    "chiptam",
    "ertaga",
)


_MOOD_FALLBACK_STICKER: dict[str, tuple[str, ...]] = {
    "playful": ("tease", "laugh", "cool"),
    "warm": ("hug", "love", "blush"),
    "flirty": ("love", "blush", "tease"),
    "confident": ("cool", "tease", "laugh"),
    "battle": ("cool", "shock", "angry"),
    "annoyed": ("angry", "jealous", "sad"),
}

_STICKER_REQUEST_RE = re.compile(
    r"\b(?:stik+er|stick+er|gif|animatsiya)\b",
    re.IGNORECASE,
)
_SEND_ACTION_RE = re.compile(
    r"\b(?:tash\w*|taw\w*|yubor\w*|ber\w*|ko'rsat\w*|korsat\w*|bitta\w*|send)\b",
    re.IGNORECASE,
)
_ASK_SENT_MEDIA_RE = re.compile(
    r"(?:"
    r"\bnima\s+(?:tash|taw|yubor|jonat|jo'nat)\w*"
    r"|\bnimani\s+(?:tash|taw|yubor|jonat|jo'nat)\w*"
    r"|\b(?:qanaqa|qaysi|nimaga|nechun)\s+(?:stik+er|stick+er|gif|rasm|video)\w*"
    r"|\b(?:stik+er|stick+er|gif)\w*\s+(?:nima|kim|nimasi|tushunmadim|qanaqa)"
    r"|\b(?:stik+er|stick+er|gif)da\s+nima\b"
    r"|\bichida\s+nima\b"
    r"|\bbu\s+nima(?:\s+(?:stik+er|stick+er|gif))?(?:\?|$|\s)"
    r"|\bnima\s+bu(?:\?|$|\s)"
    r")",
    re.IGNORECASE,
)


def is_explicit_sticker_request(text: str) -> bool:
    """Return True when the user explicitly asks Jishuka to send a sticker or GIF."""
    if not text:
        return False
    return bool(_STICKER_REQUEST_RE.search(text) and _SEND_ACTION_RE.search(text))


def is_asking_about_sent_media(text: str) -> bool:
    """Return True when the user asks what sticker/GIF was just sent."""
    if not text:
        return False
    return bool(_ASK_SENT_MEDIA_RE.search(text))


def _pick_mood_sticker_tag(mood: str, available_tags: set[str]) -> str | None:
    if not available_tags:
        return None
    for candidate in _MOOD_FALLBACK_STICKER.get(mood, ("tease", "laugh", "love")):
        if candidate in available_tags:
            return candidate
    return sorted(available_tags)[0]


@dataclass
class ReplyResult:
    """Thread-safe structured output of a single conversation turn."""

    text: str
    voice_script: str
    mood: str
    send_voice: bool
    reaction: str | None = None
    sticker_tag: str | None = None
    bubbles: list[str] = field(default_factory=list)
    energy_note: str = ""
    tension: float = 0.0
    is_owner: bool = False
    user_name: str = "Do'stim"
    message_count: int = 0
    should_refresh_memory: bool = False
    user_asked_sticker: bool = False
    reply_media_note: str = ""

    def __post_init__(self) -> None:
        if not self.bubbles and self.text:
            self.bubbles = [self.text]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_REL_REMIND_RE = re.compile(r"^\+\s*(\d+)\s*([smhd])$", re.IGNORECASE)
_HHMM_REMIND_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _parse_remind_at(at_spec: str, tz_name: str = "Asia/Tashkent") -> str | None:
    """Parse relative (+20m, +2h) or local clock/ISO timestamps into UTC ISO string."""
    raw = (at_spec or "").strip()
    if not raw:
        return None
    try:
        tz: Any = ZoneInfo(tz_name)
    except Exception:
        tz = timezone.utc

    now_utc = datetime.now(timezone.utc)
    m_rel = _REL_REMIND_RE.match(raw)
    if m_rel:
        amount = max(1, int(m_rel.group(1)))
        unit = m_rel.group(2).lower()
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        return (now_utc + timedelta(seconds=amount * mult)).isoformat(timespec="seconds")

    m_hhmm = _HHMM_REMIND_RE.match(raw)
    if m_hhmm:
        hour, minute = int(m_hhmm.group(1)), int(m_hhmm.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            local_now = now_utc.astimezone(tz)
            target_local = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if target_local <= local_now:
                target_local = target_local + timedelta(days=1)
            return target_local.astimezone(timezone.utc).isoformat(timespec="seconds")
        return None

    try:
        parsed_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed_dt.tzinfo is None:
            parsed_dt = parsed_dt.replace(tzinfo=tz)
        return parsed_dt.astimezone(timezone.utc).isoformat(timespec="seconds")
    except ValueError:
        return None


class JishukaEngine:
    """Hybrid Uzbek roleplay AI engine for Jishuka with persistent 3-layer memory."""

    def __init__(
        self,
        db_path: str = "data/jishuka.db",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-3.5-flash-lite",
        database_url: str = "",
        owner_ids: set[int] | list[int] | tuple[int, ...] | None = None,
        timezone: str = "Asia/Tashkent",
        gemini_api_keys: list[str] | tuple[str, ...] | None = None,
        zanslab_api_key: str = "",
        zanslab_base_url: str = "https://zanslab.id/v1",
        zanslab_model: str = "de/deepseek-v4.1-flash",
        default_ai_provider: str = "auto",
        primary_owner_id: int | None = None,
    ) -> None:
        self.memory = MemoryStore(db_path, database_url=database_url)
        self.index = TfidfIndex()
        self._learned_map: dict[str, str] = {}
        self.owner_ids: set[int] = set(owner_ids) if owner_ids else set()
        if primary_owner_id is not None:
            self.primary_owner_id: int | None = int(primary_owner_id)
            self.owner_ids.add(self.primary_owner_id)
        elif isinstance(owner_ids, (list, tuple)) and owner_ids:
            self.primary_owner_id = int(owner_ids[0])
        elif len(self.owner_ids) == 1:
            self.primary_owner_id = next(iter(self.owner_ids))
        elif len(self.owner_ids) > 1:
            self.primary_owner_id = sorted(self.owner_ids)[0]
        else:
            self.primary_owner_id = None
        self.timezone = timezone
        self.default_ai_provider = (
            default_ai_provider.strip().lower()
            if default_ai_provider and default_ai_provider.strip().lower() in VALID_AI_PROVIDERS
            else "auto"
        )
        merged_keys: list[str] = []
        for k in list(gemini_api_keys or ()) + ([gemini_api_key] if gemini_api_key.strip() else []):
            ks = str(k).strip()
            if ks and ks not in merged_keys:
                merged_keys.append(ks)
        self.gemini: GeminiClient | None = (
            GeminiClient(merged_keys, gemini_model) if merged_keys else None
        )
        self.zanslab: ZanslabClient | None = (
            ZanslabClient(zanslab_api_key, base_url=zanslab_base_url, model=zanslab_model)
            if zanslab_api_key.strip()
            else None
        )
        self._pending_news_keys: list[str] = []
        self.rebuild_index()

    def get_ai_provider(self) -> str:
        """Return currently selected AI provider mode ('auto', 'gemini', 'zanslab', 'local')."""
        raw = self.memory.get_setting("ai_provider", self.default_ai_provider).strip().lower()
        return raw if raw in VALID_AI_PROVIDERS else self.default_ai_provider

    def set_ai_provider(self, mode: str) -> str:
        """Persist selected AI provider mode and return the normalized value."""
        clean = (mode or "").strip().lower()
        if clean not in VALID_AI_PROVIDERS:
            raise ValueError(f"Unsupported AI provider: {mode}")
        self.memory.set_setting("ai_provider", clean)
        return clean

    def _has_active_llm(self) -> bool:
        mode = self.get_ai_provider()
        if mode == "local":
            return False
        return (self.gemini is not None) or (self.zanslab is not None)

    def get_ai_mode_label(self) -> str:
        """Return a human-readable label for the active AI mode."""
        mode = self.get_ai_provider()
        if mode == "local":
            return "Lokal NLP"
        if mode == "zanslab":
            if self.zanslab is not None:
                return f"Zanslab ({self.zanslab.model})"
            if self.gemini is not None:
                return f"Gemini ({self.gemini.model})"
            return "Lokal NLP"
        if mode == "gemini":
            if self.gemini is not None:
                return f"Gemini ({self.gemini.model})"
            if self.zanslab is not None:
                return f"Zanslab ({self.zanslab.model})"
            return "Lokal NLP"
        # auto
        if self.gemini is not None:
            return f"Gemini ({self.gemini.model})"
        if self.zanslab is not None:
            return f"Zanslab ({self.zanslab.model})"
        return "Lokal NLP"

    def _ordered_llm_clients(
        self,
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        use_google_search: bool = False,
    ) -> list[tuple[str, Any]]:
        mode = self.get_ai_provider()
        if mode == "local":
            return []
        is_non_image_media = bool(
            media_bytes and media_mime and not media_mime.lower().startswith("image/")
        )
        candidates: list[tuple[str, Any]] = []
        if mode == "zanslab" and not is_non_image_media and not use_google_search:
            if self.zanslab is not None:
                candidates.append(("zanslab", self.zanslab))
            if self.gemini is not None:
                candidates.append(("gemini", self.gemini))
        else:
            if self.gemini is not None:
                candidates.append(("gemini", self.gemini))
            if self.zanslab is not None and not is_non_image_media:
                candidates.append(("zanslab", self.zanslab))
        return candidates

    def _llm_generate_reply(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_text: str,
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        use_google_search: bool = False,
    ) -> tuple[str | None, str]:
        for name, client in self._ordered_llm_clients(
            media_bytes=media_bytes,
            media_mime=media_mime,
            use_google_search=use_google_search,
        ):
            try:
                if media_bytes and media_mime:
                    res = client.generate_reply(
                        system_prompt,
                        history,
                        user_text,
                        media_bytes=media_bytes,
                        media_mime=media_mime,
                    )
                elif use_google_search:
                    res = client.generate_reply(
                        system_prompt,
                        history,
                        user_text,
                        use_google_search=True,
                    )
                else:
                    res = client.generate_reply(system_prompt, history, user_text)
                if res:
                    return res, name
            except Exception as err:
                logger.warning("LLM provider '%s' failed: %s", name, err)
        # If video/GIF failed on primary provider(s) (e.g. Gemini down or Zanslab-only), try a single JPEG frame on Zanslab Vision
        if (
            media_bytes
            and media_mime
            and media_mime.lower() in {"video/webm", "video/mp4", "image/gif"}
            and self.zanslab is not None
            and self.get_ai_provider() != "local"
        ):
            frame_jpeg = build_sticker_grid_jpeg([media_bytes], cols=1)
            if frame_jpeg:
                try:
                    res = self.zanslab.generate_reply(
                        system_prompt,
                        history,
                        user_text,
                        media_bytes=frame_jpeg,
                        media_mime="image/jpeg",
                    )
                    if res:
                        return res, "zanslab"
                except Exception as err:
                    logger.warning("Zanslab JPEG-frame fallback failed: %s", err)
        return None, ""

    def _llm_generate_grounded_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 4096,
        use_search_tool: bool = False,
    ) -> str | None:
        for name, client in self._ordered_llm_clients(use_google_search=use_search_tool):
            try:
                res = client.generate_grounded_text(
                    system_prompt, user_prompt, max_tokens=max_tokens, use_search_tool=use_search_tool
                )
                if res:
                    return res
            except Exception as err:
                logger.warning("Grounded LLM provider '%s' failed: %s", name, err)
        return None

    def _llm_extract_memory_delta(
        self,
        messages: list[dict[str, str]],
        facts: dict[str, str],
        summary: str,
        current_utc_iso: str,
    ) -> dict[str, Any] | None:
        for name, client in self._ordered_llm_clients():
            try:
                res = client.extract_memory_delta(
                    messages, facts, summary, current_utc_iso=current_utc_iso
                )
                if res:
                    return res
            except Exception as err:
                logger.warning("Memory LLM provider '%s' failed: %s", name, err)
        return None

    def _local_time_label(self) -> str:
        """Format current local date, Uzbek weekday, and time for time-aware prompting."""
        try:
            tz: Any = ZoneInfo(self.timezone)
        except Exception:
            tz = timezone.utc
        local_dt = datetime.now(timezone.utc).astimezone(tz)
        weekday = _UZ_WEEKDAYS.get(local_dt.weekday(), "")
        return f"{local_dt.strftime('%Y-%m-%d')}, {weekday}, {local_dt.strftime('%H:%M')} ({self.timezone})"

    def needs_memory_refresh(self, text: str, message_count: int) -> bool:
        """Trigger background memory extraction every 6 messages or immediately on important cues."""
        if message_count > 0 and message_count % 6 == 0:
            return True
        lowered = (text or "").lower()
        return any(cue in lowered for cue in _URGENT_MEMORY_CUES)

    def _recall_messages(self, user_id: int, text: str) -> list[str]:
        """Combine exact/stemmed lexical recall with optional semantic embedding recall."""
        if not self._needs_memory_recall(text):
            return []
        recall_q = self._extract_recall_query(text)
        hits: list[dict[str, Any]] = []
        if recall_q:
            hits.extend(self.memory.search_messages(recall_q, user_id=user_id, limit=4))

        if (
            self.gemini is not None
            and hasattr(self.gemini, "embed_text")
            and self.get_ai_provider() != "local"
            and len(hits) < 4
        ):
            try:
                q_vec = self.gemini.embed_text(text)
                if isinstance(q_vec, list) and q_vec and all(isinstance(v, (int, float)) for v in q_vec):
                    sem_hits = self.memory.semantic_search_messages(
                        user_id, q_vec, limit=4 - len(hits)
                    )
                    seen_ids = {int(h["id"]) for h in hits if "id" in h}
                    for sh in sem_hits:
                        if int(sh["id"]) not in seen_ids:
                            hits.append(sh)
                            seen_ids.add(int(sh["id"]))
            except Exception as err:
                logger.debug("Semantic recall skipped: %s", err)

        return [
            f"[{str(h.get('created_at', ''))[:10]}] {h.get('role')}: {str(h.get('text', ''))[:140]}"
            for h in hits[:4]
        ]

    def _build_turn_history(
        self,
        chat_id: int,
        is_group: bool,
        user_history: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Use shared group flow (with speaker names) in groups, or user history in DMs."""
        if is_group and chat_id != 0:
            group_rows = self.memory.get_recent_group_messages(chat_id, limit=12)
            if group_rows:
                return group_rows
        return user_history

    def _needs_memory_recall(self, text: str) -> bool:
        lowered = text.lower()
        return any(cue in lowered for cue in _RECALL_CUES)

    def _extract_recall_query(self, text: str) -> str:
        tokens = [
            tok
            for tok in normalize_text(text).split()
            if len(tok) >= 3 and tok not in _RECALL_STOPWORDS
        ]
        return " ".join(tokens[:4]) if tokens else normalize_text(text)[:60]

    def close(self) -> None:
        """Close storage and HTTP connections cleanly."""
        if self.gemini is not None and hasattr(self.gemini, "close"):
            self.gemini.close()
        if self.zanslab is not None and hasattr(self.zanslab, "close"):
            self.zanslab.close()
        self.memory.close()

    def rebuild_index(self) -> None:
        """Rebuild the TF-IDF index from static intents and admin-taught Q&A entries."""
        docs: list[tuple[str, str]] = []
        for intent_name, data in INTENTS.items():
            patterns: list[str] = data["patterns"]  # type: ignore[assignment]
            for pat in patterns:
                docs.append((f"intent:{intent_name}", pat))

        self._learned_map.clear()
        for row in self.memory.get_all_learned_qa():
            label = f"learned:{row['id']}"
            self._learned_map[label] = row["response"]
            docs.append((label, row["pattern"]))

        self.index.fit(docs)

    def _display_name(self, user: dict[str, Any], facts: dict[str, str]) -> str:
        return str(user.get("custom_name") or facts.get("name") or user.get("tg_name") or "Do'stim")

    def _format_template(self, template: str, user: dict[str, Any], facts: dict[str, str]) -> str:
        name = self._display_name(user, facts)
        rank = get_rank(int(user.get("affinity", 10)))
        favorite = facts.get("favorite", "kofe va musiqa")
        fav_note = (
            f"Yana {facts['favorite']}ni yaxshi ko'rishingni ham eslab qolganman 😉"
            if "favorite" in facts
            else "Lekin sevimli mashg'ulotingni hali aytmagansan shekilli~"
        )
        return template.format(
            name=name,
            rank=rank,
            favorite=favorite,
            fav_note=fav_note,
        )

    def _pick_non_repeating(
        self,
        candidates: list[dict[str, Any]] | list[str],
        recent_bot_texts: list[str],
        user: dict[str, Any],
        facts: dict[str, str],
    ) -> tuple[str, str | None]:
        rendered: list[tuple[str, str | None]] = []
        for item in candidates:
            if isinstance(item, dict):
                raw_text = str(item["text"])
                follow_up = item.get("follow_up")
            else:
                raw_text = str(item)
                follow_up = None
            formatted = self._format_template(raw_text, user, facts)
            rendered.append((formatted, follow_up))

        fresh = [
            pair
            for pair in rendered
            if not any(pair[0] in prev or prev in pair[0] for prev in recent_bot_texts)
        ]
        pool = fresh if fresh else rendered
        return random.choice(pool)

    def _apply_mood_opener(
        self,
        body: str,
        mood: str,
        user: dict[str, Any],
        facts: dict[str, str],
        allow_opener: bool = True,
    ) -> str:
        if not allow_opener:
            return body
        mood_info = MOODS.get(mood, MOODS["playful"])
        openers: list[str] = mood_info["openers"]  # type: ignore[assignment]
        opener = random.choice(openers)
        if not opener:
            return body
        formatted_opener = self._format_template(opener, user, facts)
        if body.startswith(formatted_opener[:5]):
            return body
        return f"{formatted_opener} {body}"

    def _update_emotion_and_affinity(
        self, user: dict[str, Any], sentiment: str, matched_intent: str | None
    ) -> tuple[int, str]:
        affinity = int(user.get("affinity", 10))
        mood = str(user.get("mood", "playful"))

        if matched_intent == "insult" or sentiment == "negative":
            affinity -= 3
            mood = "annoyed"
        elif matched_intent == "flirt" or sentiment == "flirty":
            affinity += 3
            mood = "playful"
        elif matched_intent in {"compliment", "thanks"} or sentiment == "positive":
            affinity += 2
            if mood == "annoyed":
                mood = "playful"
            elif affinity >= 45:
                mood = "warm"
        elif matched_intent == "user_sad" or sentiment == "sad":
            affinity += 1
            mood = "warm"
        elif matched_intent in {"tashkent_life", "music_movies", "hobbies", "coffee_food"}:
            affinity += 1
            mood = "confident"
        else:
            affinity += 1
            if mood == "annoyed":
                mood = "playful"

        affinity = max(0, min(100, affinity))
        return affinity, mood

    def _detect_affirm_or_deny(self, text: str, scores: list[tuple[str, float]]) -> str | None:
        norm = normalize_text(text)
        affirm_words = {"ha", "xa", "albatta", "mayli", "xo'p", "xop", "davay", "ketdik", "bo'ladi", "boladi"}
        deny_words = {"yo'q", "yoq", "kerakmas", "xohlamayman", "shart emas"}

        tokens = set(norm.split())
        if tokens & affirm_words:
            return "affirm"
        if tokens & deny_words:
            return "deny"

        for label, score in scores:
            if label == "intent:affirm" and score >= INTENT_THRESHOLD:
                return "affirm"
            if label == "intent:deny" and score >= INTENT_THRESHOLD:
                return "deny"
        return None

    def should_send_voice(
        self,
        text: str,
        mood: str,
        input_was_voice: bool,
        voice_mode: str = "auto",
        is_group: bool = False,
        recent_was_voice: bool = False,
        is_night: bool = False,
    ) -> bool:
        """Decide naturally whether this reply should be sent as a voice note or text."""
        mode = (voice_mode or "auto").lower()
        if mode == "off":
            return False
        if mode == "on":
            return True
        if input_was_voice:
            return len(text.strip()) > 0
        stripped = text.strip()
        if len(stripped) <= 22:
            return False
        # Avoid voicing code blocks, long structured lists, or wall-of-text replies
        if "```" in stripped or "\n- " in stripped or len(stripped) > 360:
            return False
        if is_night:
            if mood in {"flirty", "warm"} and len(stripped) >= 28 and not recent_was_voice:
                return random.random() < 0.25
            return False
        if recent_was_voice:
            if mood in {"flirty", "warm"} and len(stripped) >= 36:
                return random.random() < 0.25
            return False
        if is_group:
            if mood in {"flirty", "warm", "playful"} and len(stripped) >= 28:
                return random.random() < 0.40
            return len(stripped) >= 42 and random.random() < 0.30
        if mood in {"flirty", "warm"} and len(stripped) >= 28:
            return True
        return len(stripped) >= 48 and random.random() < 0.65

    def reply_rich(
        self,
        user_id: int,
        tg_name: str,
        text: str,
        chat_id: int = 0,
        is_group: bool = False,
        voice_mode: str = "auto",
        reply_context: str = "",
        recent_was_voice: bool = False,
        turns_since_sticker: int = 0,
        reply_media_bytes: bytes | None = None,
        reply_media_mime: str | None = None,
        reply_media_kind: str = "",
        reply_media_self_sent: bool = False,
        reply_media_file_id: str = "",
    ) -> ReplyResult:
        """Process a user message with 3-layer memory and return structured ReplyResult."""
        ctx = self.memory.get_turn_context(user_id, tg_name, chat_id=chat_id, msg_limit=12)
        user = ctx["user"]
        facts = ctx["facts"]
        episodic_rows = ctx["episodic"]
        history = ctx["messages"]
        is_owner = self.is_primary_owner(user_id)
        now_iso = _utc_now()

        # 1. Extract & store deterministic facts
        extracted = extract_facts(text)
        for key, value in extracted.items():
            self.memory.set_fact(user_id, key, value)
            facts[key] = value
            if key == "name":
                self.memory.update_user(user_id, custom_name=value)
                user["custom_name"] = value

        display_name = self._display_name(user, facts)
        sentiment, _ = analyze_sentiment(text)
        scores = self.index.query(text)
        next_count = int(user.get("message_count", 0)) + 1

        # 2. Admin-taught /teach overrides take priority
        learned_matches = [(lbl, sc) for lbl, sc in scores if lbl.startswith("learned:") and sc >= LEARNED_THRESHOLD]
        if learned_matches:
            best_label, _ = learned_matches[0]
            raw_learned = self._learned_map[best_label]
            response_text = self._format_template(raw_learned, user, facts)
            new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, best_label)
            self.memory.update_user(
                user_id,
                affinity=new_affinity,
                mood=new_mood,
                pending_context=None,
                message_count=next_count,
                last_user_msg_at=now_iso,
                proactive_streak=0,
            )
            self.memory.add_message(user_id, "user", text, best_label, chat_id=chat_id)
            self.memory.add_message(user_id, "bot", response_text, best_label, chat_id=chat_id)
            return ReplyResult(
                text=response_text,
                voice_script=response_text,
                mood=new_mood,
                send_voice=self.should_send_voice(response_text, new_mood, False, voice_mode, is_group),
                is_owner=is_owner,
                user_name=display_name,
                message_count=next_count,
            )

        # 3. Hybrid LLM mode (Gemini / Zanslab DeepSeek / Auto)
        if self._has_active_llm():
            intent_matches = [lbl for lbl, sc in scores if lbl.startswith("intent:") and sc >= INTENT_THRESHOLD]
            top_intent = intent_matches[0].split(":", 1)[1] if intent_matches else None
            new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, top_intent)
            old_valence = float(user.get("valence") if user.get("valence") is not None else 0.3)
            old_tension = float(user.get("tension") if user.get("tension") is not None else 0.0)
            new_valence, new_tension, emotion_note = update_emotional_state(
                old_valence, old_tension, sentiment, top_intent
            )
            _, energy_note = circadian_energy(self.timezone)

            lore_rows = self.memory.get_relevant_lore(user_id, text, limit=2)
            shared_lore = [str(r["lore_text"]) for r in lore_rows]
            for r in lore_rows:
                self.memory.touch_shared_lore(int(r["id"]))
            sticker_tags = list(self.memory.list_sticker_tags().keys())

            mood_label = str(MOODS.get(new_mood, MOODS["playful"])["label"])
            episodic_list = [str(row["event_text"]) for row in episodic_rows]
            summary = str(user.get("summary") or "")

            web_context = ""
            urls = extract_urls(text)
            if urls:
                fetched = fetch_url_context(urls[0])
                if fetched:
                    web_context = fetched

            recalled_messages = self._recall_messages(user_id, text)
            turn_history = self._build_turn_history(chat_id, is_group, history)
            system_prompt = build_system_prompt(
                user_name=display_name,
                rank=get_rank(new_affinity),
                affinity=new_affinity,
                mood_label=mood_label,
                facts=facts,
                is_owner=is_owner,
                is_group=is_group,
                summary=summary,
                episodic_memories=episodic_list,
                emotion_note=emotion_note,
                energy_note=energy_note,
                shared_lore=shared_lore,
                sticker_tags=sticker_tags,
                recalled_messages=recalled_messages,
                web_context=web_context,
                current_time_str=self._local_time_label(),
                reply_context=reply_context,
            )
            use_search = needs_web_search(text)
            llm_user_text = text
            has_reply_media = bool(reply_media_bytes and reply_media_mime)
            if has_reply_media:
                rm_kind = (reply_media_kind or "sticker").lower()
                rm_noun = "GIF animatsiya" if rm_kind in {"gif", "animation"} else "stiker"
                if reply_media_self_sent:
                    llm_user_text = (
                        f"DIQQAT: Ilova qilingan {rm_noun} — bu SEN O'ZING (Jishuka) oldin yuborgan {rm_noun}ing! "
                        f"Foydalanuvchi sening aynan shu {rm_noun}ingga javoban yozdi: '{text}'. "
                        f"Uni ko'rib, o'zing yuborganingni bilgan holda ichida HAQIQATDAN nima borligini aniq aytib javob ber "
                        f"(hech qachon foydalanuvchi yuborgandek adashtirma!). "
                        f"Oxiriga <media_note>3-10 so'zli qisqa o'zbekcha tavsif</media_note> qo'sh."
                    )
                else:
                    llm_user_text = (
                        f"Foydalanuvchi ushbu {rm_noun}ga reply qilib yozdi: '{text}'. "
                        f"Ilova qilingan {rm_noun}ni ko'rib aniq javob ber. "
                        f"Oxiriga <media_note>3-10 so'zli qisqa o'zbekcha tavsif</media_note> qo'sh."
                    )
            gemini_reply, used_provider = self._llm_generate_reply(
                system_prompt,
                turn_history,
                llm_user_text,
                media_bytes=reply_media_bytes if has_reply_media else None,
                media_mime=reply_media_mime if has_reply_media else None,
                use_google_search=use_search,
            )
            if gemini_reply:
                parsed = parse_dual_reply(gemini_reply)
                ai_mood = parsed["mood"]
                final_mood = ai_mood if (ai_mood and ai_mood in MOODS) else new_mood
                recent_bot = self.memory.get_recent_bot_responses(user_id, limit=5)
                visible_text = dedupe_opener(sanitize_uzbek_reply(str(parsed["text"])), recent_bot)
                voice_script = sanitize_uzbek_reply(str(parsed["voice_script"]))
                reaction = parsed["reaction"]
                asked_sticker = is_explicit_sticker_request(text)
                asking_about_media = is_asking_about_sent_media(text)
                saved_media_note = str(parsed.get("media_note") or "").strip()[:140]
                if has_reply_media and saved_media_note and reply_media_file_id:
                    self.update_sticker_description(reply_media_file_id, saved_media_note)
                sticker_tag = resolve_saved_sticker_tag(parsed["sticker_tag"] or "", set(sticker_tags))
                if asked_sticker and not sticker_tag:
                    sticker_tag = _pick_mood_sticker_tag(final_mood, set(sticker_tags))
                elif (
                    not sticker_tag
                    and not asking_about_media
                    and sticker_tags
                    and "```" not in visible_text
                    and len(visible_text) <= 280
                    and (
                        turns_since_sticker >= 4
                        or (turns_since_sticker == 3 and random.random() < 0.60)
                    )
                ):
                    sticker_tag = _pick_mood_sticker_tag(final_mood, set(sticker_tags))
                elif asking_about_media and not asked_sticker:
                    sticker_tag = None
                if final_mood == "annoyed" and reaction in {"🤣", "😂", "😁", "🥰", "😍"}:
                    reaction = "🤨"
                cleaned_bubbles = [
                    sanitize_uzbek_reply(b) for b in parsed["bubbles"] if sanitize_uzbek_reply(b)
                ]
                if cleaned_bubbles:
                    cleaned_bubbles[0] = dedupe_opener(cleaned_bubbles[0], recent_bot)
                bubbles = cleaned_bubbles if cleaned_bubbles else ([visible_text] if visible_text else [])

                for at_spec, rem_text in parsed.get("reminders") or []:
                    remind_iso = _parse_remind_at(at_spec, self.timezone)
                    if remind_iso:
                        self.memory.add_reminder(user_id, chat_id, rem_text, remind_iso)

                self.memory.update_user(
                    user_id,
                    affinity=new_affinity,
                    mood=final_mood,
                    valence=new_valence,
                    tension=new_tension,
                    pending_context=None,
                    message_count=next_count,
                    last_user_msg_at=now_iso,
                    proactive_streak=0,
                )
                src_tag = used_provider or "gemini"
                self.memory.add_message(user_id, "user", text, src_tag, chat_id=chat_id)
                self.memory.add_message(user_id, "bot", visible_text, src_tag, chat_id=chat_id)
                return ReplyResult(
                    text=visible_text,
                    voice_script=voice_script,
                    mood=final_mood,
                    send_voice=self.should_send_voice(
                        visible_text,
                        final_mood,
                        False,
                        voice_mode,
                        is_group,
                        recent_was_voice=recent_was_voice,
                        is_night=is_night_time(self.timezone),
                    ),
                    reaction=reaction,
                    sticker_tag=sticker_tag,
                    bubbles=bubbles,
                    energy_note=energy_note,
                    tension=new_tension,
                    is_owner=is_owner,
                    user_name=display_name,
                    message_count=next_count,
                    should_refresh_memory=self.needs_memory_refresh(text, next_count),
                    user_asked_sticker=asked_sticker,
                    reply_media_note=saved_media_note,
                )

            # Gemini active mode: do NOT fall back to unrelated TF-IDF templates on transient API failure
            unavail_text = "Aloqam bir zum uzilib qoldi. Yana bir marta yozib yubor."
            self.memory.update_user(
                user_id,
                pending_context=None,
                message_count=next_count,
                last_user_msg_at=now_iso,
                proactive_streak=0,
            )
            self.memory.add_message(user_id, "user", text, "gemini_unavailable", chat_id=chat_id)
            return ReplyResult(
                text=unavail_text,
                voice_script=unavail_text,
                mood=new_mood,
                send_voice=False,
                bubbles=[unavail_text],
                energy_note=energy_note,
                tension=new_tension,
                is_owner=is_owner,
                user_name=display_name,
                message_count=next_count,
            )

        # 4. Local NLP Fallback Mode
        pending_ctx = user.get("pending_context")
        recent_bot = self.memory.get_recent_bot_responses(user_id, limit=5)

        chosen_intent: str | None = None
        response_text: str | None = None
        new_pending: str | None = None

        if pending_ctx and pending_ctx in CONTEXT_HANDLERS:
            decision = self._detect_affirm_or_deny(text, scores)
            if decision in ("affirm", "deny"):
                handler_pool = CONTEXT_HANDLERS[pending_ctx][decision]
                response_text, _ = self._pick_non_repeating(handler_pool, recent_bot, user, facts)
                chosen_intent = f"context:{pending_ctx}:{decision}"
                new_pending = None

        if response_text is None:
            intent_matches = [(lbl, sc) for lbl, sc in scores if lbl.startswith("intent:") and sc >= INTENT_THRESHOLD]
            if intent_matches:
                best_label, best_score = intent_matches[0]
                intent_name = best_label.split(":", 1)[1]
                if "name" in extracted and intent_name != "greeting" and best_score < 0.60:
                    response_text = (
                        f"Tanishganimdan xursandman, {extracted['name']}. "
                        f"Ismingni eslab qoldim — bundan buyon {extracted['name']} deb atayman."
                    )
                    chosen_intent = "fact:name"
                else:
                    candidates: list[dict[str, Any]] = INTENTS[intent_name]["responses"]  # type: ignore[assignment]
                    body, follow_up = self._pick_non_repeating(candidates, recent_bot, user, facts)
                    chosen_intent = intent_name
                    new_pending = follow_up

                    if "name" in extracted and intent_name == "greeting":
                        body = f"Tanishganimdan xursandman, {extracted['name']}! " + body

                    new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, chosen_intent)
                    allow_opener = intent_name not in {"greeting", "farewell", "ask_name_recall"} and random.random() < 0.45
                    response_text = self._apply_mood_opener(body, new_mood, user, facts, allow_opener=allow_opener)
                    self.memory.update_user(
                        user_id,
                        affinity=new_affinity,
                        mood=new_mood,
                        pending_context=new_pending,
                        message_count=next_count,
                        last_user_msg_at=now_iso,
                        proactive_streak=0,
                    )
                    self.memory.add_message(user_id, "user", text, chosen_intent, chat_id=chat_id)
                    self.memory.add_message(user_id, "bot", response_text, chosen_intent, chat_id=chat_id)
                    return ReplyResult(
                        text=response_text,
                        voice_script=response_text,
                        mood=new_mood,
                        send_voice=self.should_send_voice(response_text, new_mood, False, voice_mode, is_group),
                        is_owner=is_owner,
                        user_name=display_name,
                        message_count=next_count,
                    )

        if response_text is None and extracted:
            parts: list[str] = []
            if "name" in extracted:
                parts.append(f"Tanishganimdan xursandman, {extracted['name']}. Isming endi xotiramda.")
            if "age" in extracted:
                parts.append(f"{extracted['age']} yosh... qiziq davr. O'ylagan rejalaring uchun eng qulay vaqt.")
            if "favorite" in extracted:
                parts.append(f"Demak, {extracted['favorite']} senga yoqar ekan. Bu detalni eslab qolaman.")
            response_text = " ".join(parts)
            chosen_intent = "fact:learned"

        if response_text is None:
            self.memory.log_unknown(user_id, text)
            response_text, _ = self._pick_non_repeating(FALLBACK_RESPONSES, recent_bot, user, facts)
            chosen_intent = "fallback"

        new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, chosen_intent)
        self.memory.update_user(
            user_id,
            affinity=new_affinity,
            mood=new_mood,
            pending_context=new_pending,
            message_count=next_count,
            last_user_msg_at=now_iso,
            proactive_streak=0,
        )
        self.memory.add_message(user_id, "user", text, chosen_intent, chat_id=chat_id)
        self.memory.add_message(user_id, "bot", response_text, chosen_intent, chat_id=chat_id)
        return ReplyResult(
            text=response_text,
            voice_script=response_text,
            mood=new_mood,
            send_voice=self.should_send_voice(response_text, new_mood, False, voice_mode, is_group),
            is_owner=is_owner,
            user_name=display_name,
            message_count=next_count,
        )

    def reply(self, user_id: int, tg_name: str, text: str, chat_id: int = 0, is_group: bool = False) -> str:
        """Backward-compatible text-only reply wrapper."""
        return self.reply_rich(user_id, tg_name, text, chat_id=chat_id, is_group=is_group).text

    def reply_media_rich(
        self,
        user_id: int,
        tg_name: str,
        media_bytes: bytes,
        media_mime: str,
        caption: str = "",
        chat_id: int = 0,
        is_group: bool = False,
        voice_mode: str = "auto",
        media_kind: str = "",
        reply_context: str = "",
        recent_was_voice: bool = False,
        turns_since_sticker: int = 0,
    ) -> ReplyResult:
        """Process an image, GIF, sticker, video, PDF, or voice message via Gemini multimodal, preserving summary in memory."""
        ctx = self.memory.get_turn_context(user_id, tg_name, chat_id=chat_id, msg_limit=12)
        user = ctx["user"]
        facts = ctx["facts"]
        episodic_rows = ctx["episodic"]
        history = ctx["messages"]
        is_owner = self.is_primary_owner(user_id)
        kind = (media_kind or "").strip().lower()
        is_audio = kind in {"voice", "audio"} or media_mime.startswith("audio/")
        is_gif = kind == "gif" or media_mime == "image/gif"
        is_sticker = kind == "sticker"
        is_video_note = kind == "video_note"
        is_video = not is_gif and not is_sticker and (
            kind == "video" or is_video_note or media_mime.startswith("video/")
        )
        is_pdf = kind == "pdf" or media_mime == "application/pdf"
        if is_sticker:
            media_tag = "[Stiker]"
            media_noun = "stiker"
        elif is_gif:
            media_tag = "[GIF]"
            media_noun = "GIF animatsiya"
        elif is_video_note:
            media_tag = "[Video xabar]"
            media_noun = "dumaloq video xabar"
        elif is_audio:
            media_tag = "[Ovozli xabar]"
            media_noun = "ovozli xabar"
        elif is_video:
            media_tag = "[Video]"
            media_noun = "video"
        elif is_pdf:
            media_tag = "[Hujjat PDF]"
            media_noun = "PDF hujjat"
        else:
            media_tag = "[Rasm]"
            media_noun = "rasm"
        now_iso = _utc_now()
        next_count = int(user.get("message_count", 0)) + 1

        if caption.strip():
            extracted = extract_facts(caption)
            for key, value in extracted.items():
                self.memory.set_fact(user_id, key, value)
                facts[key] = value
                if key == "name":
                    self.memory.update_user(user_id, custom_name=value)
                    user["custom_name"] = value

        display_name = self._display_name(user, facts)
        caption_sentiment = analyze_sentiment(caption)[0] if caption.strip() else "neutral"
        if caption_sentiment == "negative":
            new_affinity = max(0, int(user.get("affinity", 10)) - 1)
        elif caption_sentiment in {"positive", "flirty"}:
            new_affinity = min(100, int(user.get("affinity", 10)) + 2)
        else:
            new_affinity = min(100, int(user.get("affinity", 10)) + 1)
        new_mood = str(user.get("mood", "playful"))
        if caption_sentiment == "negative":
            new_mood = "annoyed"
        elif new_mood == "annoyed" and caption_sentiment in {"positive", "flirty"}:
            new_mood = "playful"

        if not self._has_active_llm():
            if is_audio:
                fallback = (
                    "Voy, ovozli xabaringni eshitgim kelgandi, lekin hozir AI ulanmagan ekan — matn qilib yozib yubor!"
                )
            elif is_video:
                fallback = (
                    "Videongni ko'rgim kelgandi, lekin hozir Gemini ulanmagan ekan — bir ozdan keyin yubor!"
                )
            elif is_pdf:
                fallback = (
                    "PDF hujjatni o'qigim kelgandi, lekin hozir Gemini ulanmagan ekan 😅"
                )
            else:
                fallback = "Rasm yuboribsan-a! Lekin hozir rasmlarni ko'radigan ko'zim (Gemini) o'chiq ekan 😅"
            self.memory.add_message(user_id, "user", f"{media_tag} {caption}".strip(), "media_fallback", chat_id=chat_id)
            self.memory.add_message(user_id, "bot", fallback, "media_fallback", chat_id=chat_id)
            return ReplyResult(
                text=fallback,
                voice_script=fallback,
                mood=new_mood,
                send_voice=False,
                is_owner=is_owner,
                user_name=display_name,
                message_count=next_count,
            )

        if caption.strip():
            vibe_hint = (
                " Shuningdek foydalanuvchi ovozidagi ohang, charchoq va muhitni sezib oxiriga "
                "<user_vibe>energy=low|high, tone=tired|sick|happy|stressed, env=quiet|street|car</user_vibe> qo'sh."
                if is_audio
                else ""
            )
            prompt_text = (
                f"Foydalanuvchi senga {media_noun} yubordi va izoh qoldirdi: '{caption.strip()}'. "
                "Shunga Jishuka sifatida aniq va tabiiy javob ber (yo'q narsani to'qib chiqarma!). "
                "<media_note> ichiga esa ham ko'rgan/eshitgan narsangni, ham ekrandagi yozuvlar, subtitrlar yoki aytilgan aniq iqtiboslarni SO'ZMA-SO'Z (300 belgigacha) yozib qo'y."
                + vibe_hint
            )
        elif is_audio:
            prompt_text = (
                "Foydalanuvchi senga ovozli xabar yubordi. Uni diqqat bilan tinglab (ovozidagi charchoq, kayfiyat va atrofdagi muhitga ham e'tibor berib) "
                "Jishuka sifatida tabiiy javob ber. Ovozda aytilgan aniq gap/iqtibosni SO'ZMA-SO'Z (300 belgigacha) <media_note>...</media_note> ichiga yoz, "
                "oxiriga esa <user_vibe>energy=low|high, tone=tired|sick|happy|stressed, env=quiet|street|car</user_vibe> qo'sh."
            )
        elif is_sticker:
            prompt_text = (
                "Foydalanuvchi senga stiker yubordi. Stikerdagi rasm, qahramon, yuz ifodasi va hissiyotni ko'rib Jishuka sifatida jonli reaksiya ber (yo'q narsani to'qima!). "
                "<media_note> ichiga stikerdagi tasvir, kayfiyat va agar yozuv bo'lsa uni SO'ZMA-SO'Z (300 belgigacha) yozib qo'y."
            )
        elif is_gif:
            prompt_text = (
                "Foydalanuvchi senga GIF animatsiya yubordi. GIFdagi harakat, mimika, kayfiyat va agar mem yozuvi bo'lsa hammasini ko'rib Jishuka sifatida jonli munosabat bildir (yo'q narsani to'qima!). "
                "<media_note> ichiga GIFda nima bo'layotganini va har qanday yozuvni SO'ZMA-SO'Z (300 belgigacha) yozib qo'y."
            )
        elif is_video:
            prompt_text = (
                "Foydalanuvchi senga video yubordi. Videoni sinchiklab ko'rib Jishuka sifatida aniq va tabiiy izoh ber (yo'q narsani to'qima!). "
                "<media_note> ichiga ham videoda nima bo'layotganini, ham kadrdagi har qanday matn, subtitr yoki gaplarni SO'ZMA-SO'Z (300 belgigacha) yozib qo'y."
            )
        elif is_pdf:
            prompt_text = (
                "Foydalanuvchi senga PDF hujjat yubordi. Hujjatni o'qib Jishuka sifatida foydali va jonli javob ber "
                "va hujjat mazmuni hamda asosiy matnini (300 belgigacha) <media_note>...</media_note> ichiga yoz."
            )
        else:
            prompt_text = (
                "Foydalanuvchi senga rasm yubordi. Rasmga diqqat bilan qarab Jishuka sifatida aniq va tabiiy izoh ber (yo'q narsani o'ylab topma!). "
                "<media_note> ichiga rasmda nima borligini va agar yozuv/matn bo'lsa uni SO'ZMA-SO'Z (300 belgigacha) yozib qo'y."
            )

        mood_label = str(MOODS.get(new_mood, MOODS["playful"])["label"])
        old_valence = float(user.get("valence") if user.get("valence") is not None else 0.3)
        old_tension = float(user.get("tension") if user.get("tension") is not None else 0.0)
        new_valence, new_tension, emotion_note = update_emotional_state(
            old_valence, old_tension, caption_sentiment, None
        )
        _, energy_note = circadian_energy(self.timezone)
        sticker_tags = list(self.memory.list_sticker_tags().keys())
        episodic_list = [str(row["event_text"]) for row in episodic_rows]
        summary = str(user.get("summary") or "")

        shared_lore: list[str] = []
        web_context = ""
        recalled_messages: list[str] = []
        if caption.strip():
            lore_rows = self.memory.get_relevant_lore(user_id, caption, limit=2)
            shared_lore = [str(r["lore_text"]) for r in lore_rows]
            for r in lore_rows:
                self.memory.touch_shared_lore(int(r["id"]))
            urls = extract_urls(caption)
            if urls:
                fetched = fetch_url_context(urls[0])
                if fetched:
                    web_context = fetched
            recalled_messages = self._recall_messages(user_id, caption)

        turn_history = self._build_turn_history(chat_id, is_group, history)
        system_prompt = build_system_prompt(
            user_name=display_name,
            rank=get_rank(new_affinity),
            affinity=new_affinity,
            mood_label=mood_label,
            facts=facts,
            is_owner=is_owner,
            is_group=is_group,
            summary=summary,
            episodic_memories=episodic_list,
            emotion_note=emotion_note,
            energy_note=energy_note,
            shared_lore=shared_lore,
            sticker_tags=sticker_tags,
            recalled_messages=recalled_messages,
            web_context=web_context,
            current_time_str=self._local_time_label(),
            reply_context=reply_context,
        )

        raw_reply, _ = self._llm_generate_reply(
            system_prompt,
            turn_history,
            prompt_text,
            media_bytes=media_bytes,
            media_mime=media_mime,
        )

        final_mood = new_mood
        reaction: str | None = None
        sticker_tag: str | None = None
        asked_sticker = False
        bubbles: list[str] = []
        media_note: str | None = None
        media_failed = raw_reply is None
        if raw_reply:
            parsed = parse_dual_reply(raw_reply)
            if parsed["mood"] and parsed["mood"] in MOODS:
                final_mood = parsed["mood"]
            user_vibe = str(parsed.get("user_vibe") or "").lower()
            if user_vibe and any(tok in user_vibe for tok in ("tired", "sick", "stressed")):
                new_tension = max(0.0, new_tension - 0.15)
                if final_mood == "annoyed":
                    final_mood = "warm"
            recent_bot = self.memory.get_recent_bot_responses(user_id, limit=5)
            visible_text = dedupe_opener(sanitize_uzbek_reply(str(parsed["text"])), recent_bot)
            voice_script = sanitize_uzbek_reply(str(parsed["voice_script"]))
            reaction = parsed["reaction"]
            if final_mood == "annoyed" and reaction in {"🤣", "😂", "😁", "🥰", "😍"}:
                reaction = "🤨"
            asked_sticker = is_explicit_sticker_request(caption)
            sticker_tag = resolve_saved_sticker_tag(parsed["sticker_tag"] or "", set(sticker_tags))
            if asked_sticker and not sticker_tag:
                sticker_tag = _pick_mood_sticker_tag(final_mood, set(sticker_tags))
            elif (
                not sticker_tag
                and sticker_tags
                and not media_failed
                and (
                    turns_since_sticker >= 4
                    or (turns_since_sticker == 3 and random.random() < 0.60)
                )
            ):
                sticker_tag = _pick_mood_sticker_tag(final_mood, set(sticker_tags))
            bubbles = [sanitize_uzbek_reply(b) for b in parsed["bubbles"] if sanitize_uzbek_reply(b)]
            if bubbles:
                bubbles[0] = dedupe_opener(bubbles[0], recent_bot)
            if not bubbles and visible_text:
                bubbles = [visible_text]
            media_note = parsed["media_note"]
            for at_spec, rem_text in parsed.get("reminders") or []:
                remind_iso = _parse_remind_at(at_spec, self.timezone)
                if remind_iso:
                    self.memory.add_reminder(user_id, chat_id, rem_text, remind_iso)
        else:
            if is_audio:
                visible_text = (
                    "Kechirasan, ovozli xabaringni yaxshi eshitolmay qoldim, yana bir yubor yoki yozib qo'y-chi!"
                )
            elif is_video or is_gif:
                visible_text = (
                    "Voy, video yoki GIFni ko'rishda nimadir xato bo'ldi — sal qisqaroq yoki kichikroq qilib qayta yubor-chi 🎬"
                )
            elif is_pdf:
                visible_text = (
                    "Voy, PDF hujjatni o'qishda xatolik bo'ldi, yana bir yuborib ko'r-chi 📄"
                )
            else:
                visible_text = (
                    "Voy, rasmni ochishda nimadir xato bo'ldi shekilli, yana bir tashlab ko'r-chi!"
                )
            voice_script = visible_text
            bubbles = [visible_text]

        note_suffix = f" — {media_note}" if media_note else ""
        user_log = f"{media_tag} {caption}{note_suffix}".strip()
        self.memory.update_user(
            user_id,
            affinity=new_affinity,
            mood=final_mood,
            valence=new_valence,
            tension=new_tension,
            pending_context=None,
            message_count=next_count,
            last_user_msg_at=now_iso,
            proactive_streak=0,
        )
        self.memory.add_message(user_id, "user", user_log, "gemini_media", chat_id=chat_id)
        self.memory.add_message(user_id, "bot", visible_text, "gemini_media", chat_id=chat_id)
        return ReplyResult(
            text=visible_text,
            voice_script=voice_script,
            mood=final_mood,
            send_voice=(
                False
                if media_failed
                else self.should_send_voice(
                    visible_text,
                    final_mood,
                    is_audio,
                    voice_mode,
                    is_group,
                    recent_was_voice=recent_was_voice,
                    is_night=is_night_time(self.timezone),
                )
            ),
            reaction=reaction,
            sticker_tag=sticker_tag,
            bubbles=bubbles,
            energy_note=energy_note,
            tension=new_tension,
            is_owner=is_owner,
            user_name=display_name,
            message_count=next_count,
            should_refresh_memory=self.needs_memory_refresh(caption or media_note or "", next_count),
            user_asked_sticker=asked_sticker,
        )

    def reply_media(
        self,
        user_id: int,
        tg_name: str,
        media_bytes: bytes,
        media_mime: str,
        caption: str = "",
        chat_id: int = 0,
        is_group: bool = False,
    ) -> str:
        """Backward-compatible multimodal reply wrapper."""
        return self.reply_media_rich(
            user_id, tg_name, media_bytes, media_mime, caption=caption, chat_id=chat_id, is_group=is_group
        ).text

    def refresh_memory_background(self, user_id: int, chat_id: int = 0) -> None:
        """Run AI JSON memory extraction in background to update facts, episodic events, and summary."""
        if not self._has_active_llm():
            return
        try:
            ctx = self.memory.get_turn_context(user_id, "", chat_id=chat_id, msg_limit=14)
            user = ctx["user"]
            facts = ctx["facts"]
            messages = ctx["messages"]
            summary = str(user.get("summary") or "")
            delta = self._llm_extract_memory_delta(messages, facts, summary, current_utc_iso=_utc_now())
            if not delta:
                return

            new_facts = delta.get("facts")
            if isinstance(new_facts, dict):
                for k, v in new_facts.items():
                    ks = str(k).strip()[:40]
                    vs = str(v).strip()[:120]
                    if ks and vs:
                        self.memory.set_fact(user_id, ks, vs)

            events = delta.get("events")
            if not isinstance(events, list):
                events = delta.get("episodic_events")
            if isinstance(events, list):
                for ev in events:
                    if isinstance(ev, dict):
                        ev_text = str(ev.get("event_text") or ev.get("event") or "").strip()[:200]
                        follow_up = ev.get("follow_up_at")
                        follow_iso = str(follow_up).strip() if follow_up and str(follow_up).lower() != "null" else None
                        if ev_text:
                            self.memory.add_episodic_memory(user_id, ev_text, follow_up_at=follow_iso)

            inside_jokes = delta.get("inside_jokes")
            if isinstance(inside_jokes, list):
                for item in inside_jokes:
                    if isinstance(item, dict):
                        trig = str(item.get("trigger", "")).strip()[:120]
                        lore = str(item.get("lore", "")).strip()[:200]
                        if trig and lore:
                            self.memory.add_shared_lore(user_id, trig, lore)

            new_summary = str(delta.get("summary") or "").strip()
            if new_summary:
                self.memory.update_user(user_id, summary=new_summary[:600])

            # Best-effort compact embeddings for recent user messages (zero foreground latency)
            if self.gemini is not None and hasattr(self.gemini, "embed_text"):
                recent_rows = self.memory.get_recent_messages_with_ids(user_id, limit=12, chat_id=chat_id)
                user_rows = [
                    r for r in recent_rows
                    if r.get("role") == "user"
                    and r.get("intent") != "gemini_unavailable"
                    and len(str(r.get("text") or "").strip()) >= 12
                ]
                if user_rows:
                    ids = [int(r["id"]) for r in user_rows]
                    already = self.memory.get_indexed_message_ids(user_id, ids)
                    for r in user_rows[-6:]:
                        mid = int(r["id"])
                        if mid in already:
                            continue
                        vec = self.gemini.embed_text(str(r["text"]))
                        if isinstance(vec, list) and vec and all(isinstance(v, (int, float)) for v in vec):
                            self.memory.upsert_message_vector(user_id, mid, vec)
        except Exception as err:
            logger.warning("refresh_memory_background failed: %s", err)

    def generate_proactive_message(
        self,
        user_id: int,
        reason: str,
        event_text: str = "",
        voice_mode: str = "auto",
    ) -> ReplyResult | None:
        """Generate a natural unprompted check-in or event follow-up message from Jishuka."""
        if not self._has_active_llm():
            return None
        ctx = self.memory.get_turn_context(user_id, "", chat_id=user_id, msg_limit=8)
        user = ctx["user"]
        facts = ctx["facts"]
        history = ctx["messages"]
        episodic_rows = ctx["episodic"]
        is_owner = self.is_primary_owner(user_id)
        display_name = self._display_name(user, facts)
        mood = str(user.get("mood", "playful"))
        mood_label = str(MOODS.get(mood, MOODS["playful"])["label"])

        if reason == "follow_up" and event_text:
            instruction = (
                f"Foydalanuvchi avval shu voqeani aytgandi: '{event_text}'. "
                "Endi shu haqida o'zing birinchi bo'lib vazmin, sinchkov, lekin befarq bo'lmagan ohangda qisqa so'ra."
            )
        else:
            instruction = (
                "Ancha vaqtdan beri jim bo'lib ketdi. Yopishqoq bo'lmasdan, sirli va bosiq ohangda "
                "qisqa hol-ahvol so'rab xabar yoz."
            )

        system_prompt = build_system_prompt(
            user_name=display_name,
            rank=get_rank(int(user.get("affinity", 10))),
            affinity=int(user.get("affinity", 10)),
            mood_label=mood_label,
            facts=facts,
            is_owner=is_owner,
            is_group=False,
            summary=str(user.get("summary") or ""),
            episodic_memories=[str(r["event_text"]) for r in episodic_rows],
            current_time_str=self._local_time_label(),
        )
        raw_reply, _ = self._llm_generate_reply(system_prompt, history, instruction)
        if not raw_reply:
            return None

        parsed = parse_dual_reply(raw_reply)
        final_mood = parsed["mood"] if (parsed["mood"] and parsed["mood"] in MOODS) else mood
        visible_text = str(parsed["text"])
        voice_script = str(parsed["voice_script"])
        now_iso = _utc_now()

        self.memory.update_user(
            user_id,
            mood=final_mood,
            last_proactive_at=now_iso,
            proactive_streak=int(user.get("proactive_streak", 0)) + 1,
        )
        self.memory.add_message(user_id, "bot", visible_text, f"proactive:{reason}", chat_id=user_id)
        return ReplyResult(
            text=visible_text,
            voice_script=voice_script,
            mood=final_mood,
            send_voice=self.should_send_voice(visible_text, final_mood, False, voice_mode, False),
            is_owner=is_owner,
            user_name=display_name,
            message_count=int(user.get("message_count", 0)),
        )

    def generate_reminder_message(
        self,
        user_id: int,
        reminder_text: str,
        voice_mode: str = "auto",
    ) -> ReplyResult:
        """Generate a warm natural reminder message when an exact-time <remind> fires."""
        ctx = self.memory.get_turn_context(user_id, "", chat_id=user_id, msg_limit=6)
        user = ctx["user"]
        facts = ctx["facts"]
        history = ctx["messages"]
        is_owner = self.is_primary_owner(user_id)
        display_name = self._display_name(user, facts)
        mood = str(user.get("mood", "warm"))

        if self._has_active_llm():
            mood_label = str(MOODS.get(mood, MOODS["warm"])["label"])
            system_prompt = build_system_prompt(
                user_name=display_name,
                rank=get_rank(int(user.get("affinity", 10))),
                affinity=int(user.get("affinity", 10)),
                mood_label=mood_label,
                facts=facts,
                is_owner=is_owner,
                is_group=False,
                summary=str(user.get("summary") or ""),
                current_time_str=self._local_time_label(),
            )
            instruction = (
                f"Foydalanuvchi oldin shuni eslatib qo'yishingni so'ragan edi: '{reminder_text}'. "
                "Endi vaqti bo'ldi. Ada Wong xarakteridagi Jishuka sifatida bosiq, aniq va qisqa qilib eslatib yubor."
            )
            raw_reply, _ = self._llm_generate_reply(system_prompt, history, instruction)
            if raw_reply:
                parsed = parse_dual_reply(raw_reply)
                final_mood = parsed["mood"] if (parsed["mood"] and parsed["mood"] in MOODS) else mood
                visible_text = sanitize_uzbek_reply(str(parsed["text"]))
                voice_script = sanitize_uzbek_reply(str(parsed["voice_script"]))
                self.memory.add_message(user_id, "bot", visible_text, "reminder", chat_id=user_id)
                return ReplyResult(
                    text=visible_text,
                    voice_script=voice_script,
                    mood=final_mood,
                    send_voice=self.should_send_voice(visible_text, final_mood, False, voice_mode, False),
                    is_owner=is_owner,
                    user_name=display_name,
                    message_count=int(user.get("message_count", 0)),
                )

        fallback_text = f"⏰ {display_name}, vaqti bo'ldi: {reminder_text}. Unutib qo'yma."
        self.memory.add_message(user_id, "bot", fallback_text, "reminder", chat_id=user_id)
        return ReplyResult(
            text=fallback_text,
            voice_script=fallback_text,
            mood=mood,
            send_voice=False,
            is_owner=is_owner,
            user_name=display_name,
            message_count=int(user.get("message_count", 0)),
        )

    def get_memories_overview(self, user_id: int, tg_name: str = "Foydalanuvchi") -> dict[str, Any]:
        """Return all 3 memory layers (facts, summary, episodic memories) for /memories."""
        ctx = self.memory.get_turn_context(user_id, tg_name, chat_id=user_id, msg_limit=1)
        return {
            "facts": ctx["facts"],
            "summary": str(ctx["user"].get("summary") or ""),
            "episodic": ctx["episodic"],
        }

    def teach(self, pattern: str, response: str, admin_id: int) -> None:
        """Teach Jishuka a new pattern-response pair at runtime."""
        self.memory.add_learned_qa(pattern, response, admin_id)
        self.rebuild_index()

    def get_profile(self, user_id: int, tg_name: str = "Foydalanuvchi") -> dict[str, Any]:
        """Return user's current memory profile, rank, mood label, and stored facts."""
        user = self.memory.get_or_create_user(user_id, tg_name)
        facts = self.memory.get_facts(user_id)
        affinity = int(user.get("affinity", 10))
        mood = str(user.get("mood", "playful"))
        mood_label = str(MOODS.get(mood, MOODS["playful"])["label"])
        return {
            "user_id": user_id,
            "name": self._display_name(user, facts),
            "affinity": affinity,
            "rank": get_rank(affinity),
            "mood": mood,
            "mood_label": mood_label,
            "message_count": int(user.get("message_count", 0)),
            "facts": facts,
            "ai_mode": self.get_ai_mode_label(),
            "db_backend": self.memory.db_backend,
            "is_owner": self.is_primary_owner(user_id),
        }

    def set_mood(self, user_id: int, mood: str, tg_name: str = "Foydalanuvchi") -> bool:
        """Manually set Jishuka's mood for a user."""
        if mood not in MOODS:
            return False
        self.memory.get_or_create_user(user_id, tg_name)
        self.memory.update_user(user_id, mood=mood)
        return True

    def get_recent_unknowns(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent unmatched user utterances for /unknowns."""
        return self.memory.get_recent_unknowns(limit=limit)

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate usage stats for the admin panel."""
        return self.memory.get_stats()

    def get_all_user_ids(self) -> list[int]:
        """Return all known user IDs for admin broadcasts."""
        return self.memory.get_all_user_ids()

    def is_primary_owner(self, user_id: int) -> bool:
        """Return True ONLY for the first/primary admin (the bot's sole owner)."""
        return self.primary_owner_id is not None and user_id == self.primary_owner_id

    def is_root_owner(self, user_id: int) -> bool:
        """Return True if user_id is configured in ADMIN_IDS."""
        return user_id in self.owner_ids

    def is_admin(self, user_id: int) -> bool:
        """Return True if user_id is a root owner or dynamically added admin."""
        if user_id in self.owner_ids:
            return True
        return user_id in self.memory.get_db_admins()

    def add_admin(self, user_id: int, added_by: int) -> None:
        """Add a new admin ID persistently."""
        self.memory.add_admin(user_id, added_by)

    def remove_admin(self, user_id: int) -> bool:
        """Remove a dynamically added admin ID; root owners cannot be removed."""
        if user_id in self.owner_ids:
            return False
        return self.memory.remove_admin(user_id)

    def list_admins(self) -> dict[str, list[int]]:
        """Return sorted lists of root and dynamically added admin IDs."""
        root = sorted(self.owner_ids)
        added = sorted(self.memory.get_db_admins() - self.owner_ids)
        return {"root": root, "added": added}

    def get_setting(self, key: str, default: str = "") -> str:
        """Fetch a persisted bot setting."""
        return self.memory.get_setting(key, default)

    def set_setting(self, key: str, value: str) -> None:
        """Persist a bot setting."""
        self.memory.set_setting(key, value)

    def get_cached_voice(self, voice_hash: str) -> str | None:
        """Look up cached Telegram voice.file_id."""
        return self.memory.get_cached_voice(voice_hash)

    def set_cached_voice(self, voice_hash: str, file_id: str) -> None:
        """Store Telegram voice.file_id for instant reuse."""
        self.memory.set_cached_voice(voice_hash, file_id)

    def add_sticker(
        self,
        tag: str,
        file_id: str,
        added_by: int,
        media_type: str = "sticker",
        set_name: str = "",
        description: str = "",
    ) -> None:
        """Save a Telegram sticker or GIF animation under a tag, optional pack name, and description."""
        self.memory.add_sticker(
            tag,
            file_id,
            added_by,
            media_type=media_type,
            set_name=set_name,
            description=description,
        )

    def batch_upsert_stickers(self, items: list[tuple[Any, ...]]) -> None:
        """Save multiple Telegram sticker/GIF tag updates in a single reconnect-safe batch."""
        self.memory.batch_upsert_stickers(items)

    def get_random_sticker_item(self, tag: str) -> dict[str, str] | None:
        """Pick a saved sticker/GIF item ({file_id, media_type}) by tag."""
        return self.memory.get_random_sticker_item(tag)

    def get_random_sticker(self, tag: str) -> str | None:
        """Pick a saved sticker file_id by tag."""
        return self.memory.get_random_sticker(tag)

    def get_sticker_by_file_id(self, file_id: str) -> dict[str, str] | None:
        """Look up saved sticker/GIF metadata by Telegram file_id."""
        return self.memory.get_sticker_by_file_id(file_id)

    def update_sticker_description(self, file_id: str, description: str) -> None:
        """Save a visual description back onto an existing sticker/GIF record."""
        self.memory.update_sticker_description(file_id, description)

    def delete_stickers_by_tag(self, tag: str) -> int:
        """Delete all saved stickers/GIFs for a tag and return count deleted."""
        return self.memory.delete_stickers_by_tag(tag)

    def delete_stickers_by_pack(self, set_name: str) -> int:
        """Delete all saved stickers belonging to a pack name."""
        return self.memory.delete_stickers_by_pack(set_name)

    def delete_stickers_by_file_ids(self, file_ids: list[str]) -> int:
        """Delete all saved stickers/GIFs matching the given file_ids."""
        return self.memory.delete_stickers_by_file_ids(file_ids)

    def delete_sticker_by_file_id(self, file_id: str) -> bool:
        """Delete a single saved sticker/GIF by file_id."""
        return self.memory.delete_sticker_by_file_id(file_id)

    def delete_all_stickers(self) -> int:
        """Delete ALL saved stickers and GIFs."""
        return self.memory.delete_all_stickers()

    def list_sticker_packs(self) -> list[dict[str, Any]]:
        """List saved sticker packs with item counts."""
        return self.memory.list_sticker_packs()

    def record_sent_sticker(
        self,
        user_id: int,
        chat_id: int,
        tag: str,
        media_type: str = "sticker",
        description: str = "",
    ) -> None:
        """Log a sticker/GIF actually sent by Jishuka (with visual description when known)."""
        if not user_id or not tag:
            return
        label = STICKER_TAG_LABELS.get(tag, tag)
        kind = "GIF" if media_type == "animation" else "stiker"
        clean_desc = (description or "").strip()[:140]
        if clean_desc:
            msg_text = f"[Man hozir {kind} yubordim — kayfiyat: {tag} ({label}), ichida: {clean_desc}]"
        else:
            msg_text = f"[Man hozir {kind} yubordim — kayfiyat: {tag} ({label})]"
        self.memory.add_message(
            user_id,
            "bot",
            msg_text,
            "bot_sticker",
            chat_id=chat_id,
        )

    def list_sticker_tags(self) -> dict[str, int]:
        """Return sticker counts per tag."""
        return self.memory.list_sticker_tags()

    def list_all_stickers(self) -> list[dict[str, str]]:
        """Return all saved sticker/GIF rows for batch visual re-tagging."""
        return self.memory.list_all_stickers()

    def classify_sticker_pack_vision_rich(
        self,
        pack_title: str,
        items: list[tuple[int, bytes | None, str]],
        chunk_size: int = 12,
    ) -> dict[int, tuple[str, str]]:
        """Visually classify every sticker in a pack into (mood_tag, short_uz_description)."""
        assigned: dict[int, tuple[str, str]] = {}
        with_media = [(idx, raw, emo) for idx, raw, emo in items if raw]
        allowed = ", ".join(STICKER_TAGS)
        safe_chunk = max(1, min(int(chunk_size), 12))

        if with_media and self._has_active_llm():
            for start in range(0, len(with_media), safe_chunk):
                chunk = with_media[start : start + safe_chunk]
                cols = min(4, len(chunk))
                rows = (len(chunk) + cols - 1) // cols
                grid_bytes = build_sticker_grid_jpeg([raw for _, raw, _ in chunk if raw], cols=cols)
                if not grid_bytes:
                    continue

                layout_lines = []
                for pos in range(len(chunk)):
                    r = (pos // cols) + 1
                    c = (pos % cols) + 1
                    layout_lines.append(f"{pos + 1}=row{r}-col{c}")
                layout_hint = ", ".join(layout_lines)

                sys_p = (
                    "Sen Telegram stiker/GIF kayfiyatini va ichidagi tasvirni RASMDAGI haqiqiy ko'rinishiga qarab aniqlovchi mutaxassissan.\n"
                    f"Ruxsat etilgan teglar: {allowed}\n"
                    "Har bir katak uchun FAQAT `raqam:teg|3-6 so'zli qisqa o'zbekcha tasvir` formatida alohida qator yoz (masalan: `1:laugh|mushuk qattiq kulyapti`)."
                )
                user_p = (
                    f"To'plam: {pack_title or 'Stiker to‘plami'}. "
                    f"Rasmda jami {len(chunk)} ta alohida stiker ({rows} qator x {cols} ustun) chapdan o'ngga, yuqoridan pastga joylangan: {layout_hint}.\n"
                    "DIQQAT: Har bir stikerning HAQIQIY yuz ifodasi, qahramoni, harakati va agar yozuv bo'lsa qisqa mazmunini yozib, eng mos tegni tanla.\n"
                    f"1 dan {len(chunk)} gacha barcha raqamlarga javob ber."
                )
                raw_reply, _ = self._llm_generate_reply(
                    sys_p, [], user_p, media_bytes=grid_bytes, media_mime="image/jpeg"
                )
                if raw_reply:
                    parsed_rich = parse_grid_classification_rich(raw_reply, len(chunk))
                    for pos_1based, (tag, desc) in parsed_rich.items():
                        orig_idx = chunk[pos_1based - 1][0]
                        assigned[orig_idx] = (tag, desc)

        # Fallback for any sticker without media bytes or omitted by Vision
        unmapped_emojis: list[tuple[int, str]] = []
        for idx, _, emo in items:
            if idx in assigned:
                continue
            guess = classify_sticker_emoji(emo)
            if guess:
                assigned[idx] = (guess, "")
            elif emo:
                unmapped_emojis.append((idx, emo))

        if unmapped_emojis and self._has_active_llm():
            for idx, tag in self.classify_sticker_pack_emojis(pack_title, unmapped_emojis).items():
                assigned[idx] = (tag, "")

        return assigned

    def classify_sticker_pack_vision(
        self,
        pack_title: str,
        items: list[tuple[int, bytes | None, str]],
        chunk_size: int = 12,
    ) -> dict[int, str]:
        """Visually classify every sticker in a pack into mood tags (backward-compatible wrapper)."""
        rich = self.classify_sticker_pack_vision_rich(pack_title, items, chunk_size=chunk_size)
        return {idx: tag for idx, (tag, _) in rich.items()}

    def classify_sticker_media(
        self,
        media_bytes: bytes | None,
        media_mime: str | None,
        emoji: str = "",
        set_title: str = "",
        is_gif: bool = False,
    ) -> tuple[str, str]:
        """Automatically classify a sticker or GIF into one of the canonical mood tags."""
        emoji_guess = classify_sticker_emoji(emoji)
        allowed = ", ".join(STICKER_TAGS)
        if media_bytes and media_mime and self._has_active_llm():
            kind = "GIF animatsiya" if is_gif else "stiker"
            sys_p = (
                "Sen Telegram stiker va GIF kayfiyatini aniqlaydigan yordamchisan. "
                f"Faqat bitta qator qaytar: TAG|qisqa o'zbekcha izoh\n"
                f"Ruxsat etilgan TAG lar: {allowed}"
            )
            user_p = (
                f"Bu {kind}ni diqqat bilan ko'rib, qaysi kayfiyat/emotsiyaga eng mos kelishini aniqlagin. "
                f"Emoji: {emoji or 'yoq'} | To'plam: {set_title or 'yoq'}"
            )
            raw, _ = self._llm_generate_reply(
                sys_p, [], user_p, media_bytes=media_bytes, media_mime=media_mime
            )
            if raw:
                first_line = raw.strip().splitlines()[0].strip()
                if "|" in first_line:
                    tag_part, reason_part = first_line.split("|", 1)
                else:
                    tag_part, reason_part = first_line, ""
                norm = normalize_sticker_tag(tag_part)
                if norm:
                    return norm, (reason_part.strip()[:80] or "AI tasvir tahlili")
        if emoji_guess:
            return emoji_guess, f"emoji ({emoji})"
        return ("cool" if is_gif else "tease"), "standart"

    def classify_sticker_pack_emojis(
        self,
        pack_title: str,
        items: list[tuple[int, str]],
    ) -> dict[int, str]:
        """Batch-classify unmapped sticker pack emojis into canonical mood tags in one LLM call."""
        result: dict[int, str] = {}
        if not items or not self._has_active_llm():
            return result
        lines = "\n".join(f"{idx}:{emo or '?'}" for idx, emo in items[:80])
        allowed = ", ".join(STICKER_TAGS)
        sys_p = (
            "Sen Telegram stiker to'plamidagi emojilarni kayfiyat tegiga ajratasan. "
            f"Ruxsat etilgan teglar: {allowed}\n"
            "Har bir qator uchun faqat `raqam:teg` formatida javob ber."
        )
        user_p = f"To'plam nomi: {pack_title}\nRo'yxat:\n{lines}"
        raw, _ = self._llm_generate_reply(sys_p, [], user_p)
        if raw:
            for line in raw.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                ks = k.strip()
                if ks.isdigit():
                    norm = normalize_sticker_tag(v)
                    if norm:
                        result[int(ks)] = norm
        return result

    def search_memory(
        self,
        query: str,
        user_id: int | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Search conversation history using Full-Text Search."""
        return self.memory.search_messages(query, user_id=user_id, limit=limit)

    def generate_image(
        self,
        prompt: str,
        reference_bytes: bytes | None = None,
        reference_mime: str = "image/jpeg",
    ) -> tuple[bytes | None, str | None]:
        """Generate or edit an image using Gemini native image output."""
        if self.gemini is None:
            return None, None
        return self.gemini.generate_image(prompt, reference_bytes=reference_bytes, reference_mime=reference_mime)

    def get_dashboard_overview(self) -> dict[str, Any]:
        """Return aggregate stats, key pool health, and user overview for the Web Admin Dashboard."""
        stats = self.get_stats()
        users = self.memory.list_users_overview(limit=30)
        key_pool = self.gemini.key_pool_stats() if self.gemini else {"total": 0, "healthy": 0}
        return {
            "stats": stats,
            "users": users,
            "key_pool": key_pool,
            "ai_model": self.get_ai_mode_label(),
            "ai_provider": self.get_ai_provider(),
            "has_zanslab": self.zanslab is not None,
        }

    def get_dashboard_user(self, user_id: int) -> dict[str, Any]:
        """Return detailed user memory & history for the Web Admin Dashboard."""
        return self.memory.get_user_detail(user_id)

    def reset(self, user_id: int) -> None:
        """Reset all stored memory and affinity for a user."""
        self.memory.reset_user(user_id)

    def add_managed_channel(
        self,
        chat_id: int,
        title: str,
        username: str,
        chat_type: str,
        added_by: int,
        auto_comment: int = 1,
        news_enabled: int = 1,
    ) -> None:
        """Register an admin-owned channel or group."""
        self.memory.upsert_managed_channel(
            chat_id, title, username, chat_type, added_by, auto_comment=auto_comment, news_enabled=news_enabled
        )

    def remove_managed_channel(self, chat_id: int) -> bool:
        """Unregister a channel or group."""
        return self.memory.remove_managed_channel(chat_id)

    def get_managed_channel(self, chat_id: int) -> dict[str, Any] | None:
        """Fetch managed channel/group record."""
        return self.memory.get_managed_channel(chat_id)

    def list_managed_channels(self, chat_type: str | None = None) -> list[dict[str, Any]]:
        """List registered admin channels/groups."""
        return self.memory.list_managed_channels(chat_type=chat_type)

    def is_managed_channel(self, chat_id: int, require_auto_comment: bool = True) -> bool:
        """Return True if chat_id is a registered admin channel."""
        return self.memory.is_managed_channel(chat_id, require_auto_comment=require_auto_comment)

    def update_managed_channel_flags(
        self,
        chat_id: int,
        auto_comment: int | None = None,
        news_enabled: int | None = None,
    ) -> None:
        """Toggle auto_comment or news_enabled for a managed channel."""
        self.memory.update_managed_channel_flags(chat_id, auto_comment=auto_comment, news_enabled=news_enabled)

    def generate_channel_comment_rich(
        self,
        post_text: str,
        channel_title: str = "",
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        media_kind: str = "",
        voice_mode: str = "auto",
    ) -> ReplyResult | None:
        """Generate a rich multimodal first comment (text/voice/reaction/sticker) by Jishuka for a channel post."""
        if not self._has_active_llm():
            return None
        cleaned_post = (post_text or "").strip()
        if not cleaned_post and not (media_bytes and media_mime):
            return None

        sticker_tags = list(self.memory.list_sticker_tags().keys())
        sticker_line = (
            "- Stiker/GIF teglari: agar post kayfiyatiga juda mos kelsa (~25-35% postlarda, har doim emas!), "
            f"bitta teg qo'shishing mumkin: {', '.join(f'[sticker:{t}]' for t in sticker_tags)}.\n"
            if sticker_tags
            else ""
        )

        system_prompt = (
            "Sen Jishukasan — 21 yoshli Toshkentlik, Ada Wong xarakteridagi sirli, vazmin, o'tkir aql va sovuqqon ishonchga ega qizsan (haqiqiy hayotda yashaysan, hech qanday o'yin/anime/boshqa dunyo qahramoni emassan). "
            "Hozir adminning Telegram kanalidagi yangi post ostiga BIRINCHI bo'lib qisqa, o'tkir va bosiq kommentariya yozyapsan.\n"
            "QOIDALAR:\n"
            "- Faqat 1-2 ta lo'nda, vazmin, kinoyali yoki o'ylantiradigan o'zbekcha gap yoz (uzun maqola va shovqinli hayajon bo'lmasin).\n"
            "- Toza Toshkent og'zaki/jonli uslubida yoz, kitobiy rasmiylik va reklamadek gaplar bo'lmasin.\n"
            "- Postdagi matn, rasm, GIF, video, ovoz yoki stikerdagi haqiqiy mazmunga aniq munosabat bildir (yo'q narsani to'qima!).\n"
            "- Xohlasang boshiga kayfiyat tegi ([mood:playful|warm|flirty|confident|battle|annoyed]) va ~40% postlarda xarakteringga mos emoji reaksiya ([react:👀|🤨|🤔|🔥|😈|❤️|😂|🤯|👏]) qo'sh.\n"
            f"{sticker_line}"
            "- Javob oxiriga ovozli kommentariya uchun <voice>toza Toshkentcha qisqa, vazmin ovoz ssenariysi</voice> qo'sh.\n"
            "FORMAT:\n"
            "[mood:confident] [react:👀] Oddiy kommentariya matni\n"
            "<voice>Ovozli kommentariya ssenariysi</voice>"
        )
        title_part = f"Kanal: {channel_title}\n" if channel_title else ""
        kind_labels = {
            "photo": "rasm",
            "gif": "GIF animatsiya",
            "video": "video",
            "video_note": "dumaloq video xabar",
            "voice": "ovozli xabar",
            "audio": "audio",
            "sticker": "stiker",
            "pdf": "PDF hujjat",
            "document": "fayl",
        }
        kind_noun = kind_labels.get((media_kind or "").strip().lower(), "media")
        if cleaned_post and media_bytes and media_mime:
            user_prompt = (
                f"{title_part}Kanalga {kind_noun} bilan post joylandi:\n{cleaned_post[:2000]}\n\n"
                f"Ham {kind_noun}ni ko'rib/eshitib, ham post matniga birinchi kommentariya yoz:"
            )
        elif cleaned_post:
            user_prompt = f"{title_part}Yangi kanal posti:\n{cleaned_post[:2000]}\n\nShu post ostiga birinchi kommentariya yoz:"
        else:
            user_prompt = (
                f"{title_part}Kanalga {kind_noun} joylandi. "
                f"Shu {kind_noun}ni diqqat bilan tahlil qilib qisqa va jonli birinchi kommentariya yoz:"
            )

        raw, _ = self._llm_generate_reply(
            system_prompt,
            [],
            user_prompt,
            media_bytes=media_bytes,
            media_mime=media_mime,
        )
        if not raw:
            return None
        parsed = parse_dual_reply(raw)
        visible_text = sanitize_uzbek_reply(str(parsed.get("text") or raw))[:500]
        if not visible_text:
            return None
        voice_script = sanitize_uzbek_reply(str(parsed.get("voice_script") or visible_text))[:500]
        raw_mood = str(parsed.get("mood") or "").lower()
        final_mood = raw_mood if raw_mood in MOODS else "playful"
        raw_sticker = parsed.get("sticker_tag")
        sticker_tag = resolve_saved_sticker_tag(str(raw_sticker or ""), set(sticker_tags))
        bubbles = [sanitize_uzbek_reply(b) for b in (parsed.get("bubbles") or []) if sanitize_uzbek_reply(b)]
        if not bubbles:
            bubbles = [visible_text]
        send_voice = self.should_send_voice(
            visible_text,
            final_mood,
            input_was_voice=(media_kind in {"voice", "audio"}),
            voice_mode=voice_mode,
            is_group=True,
        )
        return ReplyResult(
            text=visible_text,
            voice_script=voice_script,
            mood=final_mood,
            send_voice=send_voice,
            reaction=parsed.get("reaction"),
            sticker_tag=sticker_tag,
            bubbles=bubbles,
            is_owner=False,
            user_name=channel_title or "Kanal",
            message_count=0,
        )

    def generate_channel_comment(
        self,
        post_text: str,
        channel_title: str = "",
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        media_kind: str = "",
    ) -> str | None:
        """Generate an instant, witty first comment text by Jishuka for a new channel post."""
        res = self.generate_channel_comment_rich(
            post_text,
            channel_title=channel_title,
            media_bytes=media_bytes,
            media_mime=media_mime,
            media_kind=media_kind,
        )
        return res.text if res else None

    def _load_recent_news_entries(self, ref_date_str: str) -> list[dict[str, str]]:
        raw = self.memory.get_setting("recent_ai_news_keys", "")
        if not raw:
            return []
        try:
            items = json.loads(raw)
            if not isinstance(items, list):
                return []
        except ValueError:
            return []
        try:
            ref_dt = datetime.strptime(ref_date_str, "%Y-%m-%d").date()
        except ValueError:
            ref_dt = datetime.now(timezone.utc).date()
        kept: list[dict[str, str]] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            k = str(entry.get("key") or "").strip()
            d = str(entry.get("date") or "").strip()
            if not k or not d:
                continue
            try:
                entry_dt = datetime.strptime(d, "%Y-%m-%d").date()
                if (ref_dt - entry_dt).days <= 3:
                    kept.append({"key": k, "date": d})
            except ValueError:
                continue
        return kept[-80:]

    def commit_last_news_keys(self, local_date_str: str) -> None:
        """Persist candidate headline keys after successful Telegram channel delivery."""
        if not self._pending_news_keys:
            return
        entries = self._load_recent_news_entries(local_date_str)
        existing = {e["key"] for e in entries}
        for key in self._pending_news_keys:
            if key and key not in existing:
                entries.append({"key": key, "date": local_date_str})
                existing.add(key)
        self.memory.set_setting("recent_ai_news_keys", json.dumps(entries[-80:], ensure_ascii=False))
        self._pending_news_keys = []

    def generate_daily_ai_news(self, local_date_str: str) -> str | None:
        """Generate a daily high-signal Google, Antigravity & AI news digest in Uzbek from live RSS feeds."""
        if not self._has_active_llm():
            return None
        headlines = fetch_daily_ai_news_headlines(max_per_feed=6)
        recent_entries = self._load_recent_news_entries(local_date_str)
        seen_keys = {e["key"] for e in recent_entries}
        fresh = filter_fresh_headlines(headlines, seen_keys)
        selected_headlines = fresh if fresh else headlines
        self._pending_news_keys = [
            headline_dedup_key(item) for item in selected_headlines if headline_dedup_key(item)
        ]

        headline_lines: list[str] = []
        for item in selected_headlines:
            sec = item.get("section", "AI")
            title = item.get("title", "")
            snippet = str(item.get("snippet") or "").strip()
            pub = item.get("pub_date", "")
            src = item.get("source", "")
            meta = f" ({src}, {pub})" if src or pub else ""
            if title:
                line = f"- [{sec}] {title}{meta}"
                if snippet:
                    line += f"\n  Qisqacha: {snippet}"
                headline_lines.append(line)
        rss_block = "\n".join(headline_lines) if headline_lines else "(Bugun RSS lentalaridan sarlavhalar olinmadi.)"

        system_prompt = (
            "Sen Jishukasan — AI va texnologiya olamini sovuqqon aniqlik bilan kuzatadigan, Ada Wong xarakteridagi vazmin va o'tkir mutaxassis qiz. "
            "Telegram kanali uchun har kuni kechqurun (23:59) kunning eng sifatli, tekshirilgan AI yangiliklari dayjestini tayyorlaysan.\n"
            "QOIDALAR:\n"
            "- Faqat quyida berilgan real RSS sarlavhalar asosida aniq va foydali xulosa yoz — HECH QACHON uydirma yangilik to'qima!\n"
            "- Uslub: o'zbek tilida ravon, lo'nda, vazmin, o'tkir va shovqinsiz tahliliy (bullet-pointlar bilan).\n"
            "- Ikki asosiy bo'lim bo'lsin:\n"
            "  1) 🌐 Google & Antigravity (Google DeepMind, Gemini, Google Antigravity, Google AI Blog yangiliklari)\n"
            "  2) 🤖 AI olamidagi eng muhim yangiliklar (OpenAI, Anthropic Claude, coding agentlar, yangi modellar va vositalar)\n"
            "- Agar Google Antigravity bo'yicha ro'yxatda alohida band bo'lmasa, bor Google AI / Gemini yangiliklarini ber va Antigravity bo'yicha bugun alohida e'lon chiqmaganini halol qayd et.\n"
            "- Jami matn 3400 belgidan oshmasin (Telegram limiti uchun). Teglar ([mood:...], <voice>) ISHLATMA."
        )
        user_prompt = (
            f"Bugungi sana: {local_date_str}.\n\n"
            f"REAL YANGILIK SARLAVHALARI (Google News & Google AI Blog):\n{rss_block}\n\n"
            f"Shular ichidan eng muhim 5-7 tasini saralab, chiroyli Telegram kanal posti yoz "
            f"(sarlavha: '🚀 Kunlik AI & Google Yangiliklari — {local_date_str}')."
        )
        digest = self._llm_generate_grounded_text(
            system_prompt, user_prompt, max_tokens=4096, use_search_tool=False
        )
        if not digest:
            return None
        cleaned = sanitize_uzbek_reply(digest) if "[mood:" in digest or "<voice" in digest else digest.strip()
        if len(cleaned) > 3800:
            cleaned = cleaned[:3790].rsplit("\n", 1)[0].rstrip() + "\n..."
        return cleaned or None
