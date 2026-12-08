"""Core Jishuka AI conversation engine combining NLU, mood/affinity state, and SQLite memory."""

from __future__ import annotations

import random
from typing import Any

from ai_engine.gemini_client import GeminiClient, build_system_prompt, parse_mood_tag, strip_audio_tags
from ai_engine.knowledge import (
    CONTEXT_HANDLERS,
    FALLBACK_RESPONSES,
    INTENTS,
    MOODS,
    get_rank,
)
from ai_engine.memory import MemoryStore
from ai_engine.nlp import TfidfIndex, analyze_sentiment, extract_facts, normalize_text

LEARNED_THRESHOLD = 0.42
INTENT_THRESHOLD = 0.28


class JishukaEngine:
    """Self-contained Uzbek roleplay AI engine for Jishuka (Overgeared)."""

    def __init__(
        self,
        db_path: str = "data/jishuka.db",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-3.5-flash-lite",
        database_url: str = "",
        owner_ids: set[int] | None = None,
    ) -> None:
        self.memory = MemoryStore(db_path, database_url=database_url)
        self.index = TfidfIndex()
        self._learned_map: dict[str, str] = {}
        self._last_tts_text: dict[int, str] = {}
        self.owner_ids: set[int] = set(owner_ids) if owner_ids else set()
        self.gemini: GeminiClient | None = (
            GeminiClient(gemini_api_key, gemini_model) if gemini_api_key.strip() else None
        )
        self.rebuild_index()

    def close(self) -> None:
        """Close underlying storage connection."""
        self.memory.close()

    def pop_tts_text(self, user_id: int, fallback: str) -> str:
        """Return and clear the expressive TTS text (with audio tags) for the last reply."""
        return self._last_tts_text.pop(user_id, fallback)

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
        return user.get("custom_name") or facts.get("name") or user.get("tg_name") or "Do'stim"

    def _format_template(self, template: str, user: dict[str, Any], facts: dict[str, str]) -> str:
        name = self._display_name(user, facts)
        rank = get_rank(int(user.get("affinity", 10)))
        favorite = facts.get("favorite", "kamonchilik")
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
        """Pick a formatted response that avoids repeating any recent bot reply."""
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
        # Avoid double greetings/emojis if body already starts with similar tone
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
        elif matched_intent in {"archery", "training", "overgeared_guild", "satisfy"}:
            affinity += 1
            mood = "battle"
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

    def reply(self, user_id: int, tg_name: str, text: str, is_group: bool = False) -> str:
        """Process a user message, update memory/mood/affinity, and return Jishuka's reply."""
        user = self.memory.get_or_create_user(user_id, tg_name)
        facts = self.memory.get_facts(user_id)
        is_owner = user_id in self.owner_ids

        # 1. Extract & store new facts
        extracted = extract_facts(text)
        for key, value in extracted.items():
            self.memory.set_fact(user_id, key, value)
            facts[key] = value
            if key == "name":
                self.memory.update_user(user_id, custom_name=value)
                user["custom_name"] = value

        # 2. Sentiment & NLU scoring
        sentiment, _ = analyze_sentiment(text)
        scores = self.index.query(text)

        # 3. Admin-taught /teach overrides take priority over everything
        learned_matches = [(lbl, sc) for lbl, sc in scores if lbl.startswith("learned:") and sc >= LEARNED_THRESHOLD]
        if learned_matches:
            best_label, _ = learned_matches[0]
            raw_learned = self._learned_map[best_label]
            response_text = self._format_template(raw_learned, user, facts)
            chosen_intent = best_label
            new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, chosen_intent)
            self.memory.update_user(
                user_id,
                affinity=new_affinity,
                mood=new_mood,
                pending_context=None,
                message_count=int(user.get("message_count", 0)) + 1,
            )
            self.memory.add_message(user_id, "user", text, chosen_intent)
            self.memory.add_message(user_id, "bot", response_text, chosen_intent)
            return response_text

        # 4. Hybrid Gemini AI mode (if configured), falling back to local NLP on failure
        if self.gemini is not None:
            new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, None)
            mood_label = str(MOODS.get(new_mood, MOODS["playful"])["label"])
            history = self.memory.get_recent_messages(user_id, limit=10)
            system_prompt = build_system_prompt(
                user_name=self._display_name(user, facts),
                rank=get_rank(new_affinity),
                affinity=new_affinity,
                mood_label=mood_label,
                facts=facts,
                is_owner=is_owner,
                is_group=is_group,
            )
            gemini_reply = self.gemini.generate_reply(system_prompt, history, text)
            if gemini_reply:
                ai_mood, raw_reply = parse_mood_tag(gemini_reply)
                final_mood = ai_mood if (ai_mood and ai_mood in MOODS) else new_mood
                self._last_tts_text[user_id] = raw_reply
                clean_reply = strip_audio_tags(raw_reply) or raw_reply
                self.memory.update_user(
                    user_id,
                    affinity=new_affinity,
                    mood=final_mood,
                    pending_context=None,
                    message_count=int(user.get("message_count", 0)) + 1,
                )
                self.memory.add_message(user_id, "user", text, "gemini")
                self.memory.add_message(user_id, "bot", clean_reply, "gemini")
                return clean_reply

        # 5. Check pending multi-turn context in local NLP mode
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

        # 6. Built-in Intents (>= INTENT_THRESHOLD)
        if response_text is None:
            intent_matches = [(lbl, sc) for lbl, sc in scores if lbl.startswith("intent:") and sc >= INTENT_THRESHOLD]

            if intent_matches:
                best_label, best_score = intent_matches[0]
                intent_name = best_label.split(":", 1)[1]
                # If user specifically introduced their name and intent wasn't a strong explicit match
                if "name" in extracted and intent_name != "greeting" and best_score < 0.60:
                    response_text = (
                        f"Tanishganimdan juda xursandman, {extracted['name']}! 🏹 "
                        f"Ismini eslab qoldim — endi seni {extracted['name']} deb chaqiraman~"
                    )
                    chosen_intent = "fact:name"
                else:
                    candidates: list[dict[str, Any]] = INTENTS[intent_name]["responses"]  # type: ignore[assignment]
                    body, follow_up = self._pick_non_repeating(candidates, recent_bot, user, facts)
                    chosen_intent = intent_name
                    new_pending = follow_up

                    # Prepend a brief name acknowledgment if they just told us their name during a greeting
                    if "name" in extracted and intent_name == "greeting":
                        body = f"Tanishganimdan xursandman, {extracted['name']}! " + body

                    # Update mood/affinity before applying mood opener on normal non-greeting intents
                    new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, chosen_intent)
                    allow_opener = intent_name not in {"greeting", "farewell", "ask_name_recall"} and random.random() < 0.45
                    response_text = self._apply_mood_opener(body, new_mood, user, facts, allow_opener=allow_opener)
                    self.memory.update_user(
                        user_id,
                        affinity=new_affinity,
                        mood=new_mood,
                        pending_context=new_pending,
                        message_count=int(user.get("message_count", 0)) + 1,
                    )
                    self.memory.add_message(user_id, "user", text, chosen_intent)
                    self.memory.add_message(user_id, "bot", response_text, chosen_intent)
                    return response_text

        # 5. If facts were extracted on a message that didn't hit any intent strongly
        if response_text is None and extracted:
            parts: list[str] = []
            if "name" in extracted:
                parts.append(f"Tanishganimdan xursandman, {extracted['name']}! 🏹 Endi isming xotiramda saqlandi~")
            if "age" in extracted:
                parts.append(f"{extracted['age']} yosh — ajoyib davr! Jang maydonida ham, hayotda ham kuch-g'ayratga to'la yosh 😉")
            if "favorite" in extracted:
                parts.append(f"Aha, demak {extracted['favorite']} senga yoqarkan! Buni albatta eslab qolaman ✨")
            response_text = " ".join(parts)
            chosen_intent = "fact:learned"

        # 6. Fallback + unknown log
        if response_text is None:
            self.memory.log_unknown(user_id, text)
            response_text, _ = self._pick_non_repeating(FALLBACK_RESPONSES, recent_bot, user, facts)
            chosen_intent = "fallback"

        # 7. Persist state and conversation logs
        new_affinity, new_mood = self._update_emotion_and_affinity(user, sentiment, chosen_intent)
        self.memory.update_user(
            user_id,
            affinity=new_affinity,
            mood=new_mood,
            pending_context=new_pending,
            message_count=int(user.get("message_count", 0)) + 1,
        )
        self.memory.add_message(user_id, "user", text, chosen_intent)
        self.memory.add_message(user_id, "bot", response_text, chosen_intent)
        return response_text

    def reply_media(
        self,
        user_id: int,
        tg_name: str,
        media_bytes: bytes,
        media_mime: str,
        caption: str = "",
        is_group: bool = False,
    ) -> str:
        """Process an image or voice message via Gemini multimodal and log it to memory."""
        user = self.memory.get_or_create_user(user_id, tg_name)
        facts = self.memory.get_facts(user_id)
        is_owner = user_id in self.owner_ids
        is_audio = media_mime.startswith("audio/")
        media_tag = "[Ovozli xabar]" if is_audio else "[Rasm]"

        if caption.strip():
            extracted = extract_facts(caption)
            for key, value in extracted.items():
                self.memory.set_fact(user_id, key, value)
                facts[key] = value
                if key == "name":
                    self.memory.update_user(user_id, custom_name=value)
                    user["custom_name"] = value

        new_affinity = min(100, int(user.get("affinity", 10)) + 2)
        new_mood = str(user.get("mood", "playful"))
        if new_mood == "annoyed":
            new_mood = "playful"

        if self.gemini is None:
            fallback = (
                "Voy, ovozli xabaringni eshitgim kelgandi, lekin hozir Gemini ulanmagan ekan — matn qilib yozib yubor!"
                if is_audio
                else "Rasm yuboribsan-a! Lekin hozir rasmlarni ko'radigan ko'zim (Gemini) o'chiq ekan 😅"
            )
            self.memory.add_message(user_id, "user", f"{media_tag} {caption}".strip(), "media_fallback")
            self.memory.add_message(user_id, "bot", fallback, "media_fallback")
            return fallback

        if caption.strip():
            prompt_text = (
                f"Foydalanuvchi senga {'ovozli xabar' if is_audio else 'rasm'} yubordi va izoh qoldirdi: '{caption.strip()}'. "
                "Shunga Jishuka sifatida tabiiy javob ber."
            )
        elif is_audio:
            prompt_text = "Foydalanuvchi senga ovozli xabar yubordi. Uni tinglab, Jishuka sifatida tabiiy va qisqa javob ber."
        else:
            prompt_text = "Foydalanuvchi senga rasm yubordi. Rasmga qarab Jishuka sifatida tabiiy va qisqa izoh ber."

        mood_label = str(MOODS.get(new_mood, MOODS["playful"])["label"])
        history = self.memory.get_recent_messages(user_id, limit=10)
        system_prompt = build_system_prompt(
            user_name=self._display_name(user, facts),
            rank=get_rank(new_affinity),
            affinity=new_affinity,
            mood_label=mood_label,
            facts=facts,
            is_owner=is_owner,
            is_group=is_group,
        )

        reply = self.gemini.generate_reply(
            system_prompt,
            history,
            prompt_text,
            media_bytes=media_bytes,
            media_mime=media_mime,
        )
        final_mood = new_mood
        if reply:
            ai_mood, raw_reply = parse_mood_tag(reply)
            if ai_mood and ai_mood in MOODS:
                final_mood = ai_mood
            self._last_tts_text[user_id] = raw_reply
            reply = strip_audio_tags(raw_reply) or raw_reply
        else:
            reply = (
                "Kechirasan, ovozli xabaringni yaxshi eshitolmay qoldim, yana bir yubor yoki yozib qo'y-chi!"
                if is_audio
                else "Voy, rasmni ochishda nimadir xato bo'ldi shekilli, yana bir tashlab ko'r-chi!"
            )

        user_log = f"{media_tag} {caption}".strip()
        self.memory.update_user(
            user_id,
            affinity=new_affinity,
            mood=final_mood,
            pending_context=None,
            message_count=int(user.get("message_count", 0)) + 1,
        )
        self.memory.add_message(user_id, "user", user_log, "gemini_media")
        self.memory.add_message(user_id, "bot", reply, "gemini_media")
        return reply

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
            "ai_mode": f"Gemini ({self.gemini.model})" if self.gemini else "Lokal NLP",
            "db_backend": self.memory.db_backend,
            "is_owner": user_id in self.owner_ids,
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

    def reset(self, user_id: int) -> None:
        """Reset all stored memory and affinity for a user."""
        self.memory.reset_user(user_id)
