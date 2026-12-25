"""Persistent HTTP/2 OpenAI-compatible REST client for Zanslab (DeepSeek models)."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any

import httpx

logger = logging.getLogger("jishuka-zanslab")

ZANSLAB_FALLBACK_MODELS: tuple[str, ...] = (
    "de/deepseek-v4.1-flash",
    "de/deepseek-v4-flash-vision-exp",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def _strip_think_tags(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    return cleaned


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = _strip_think_tags(raw)
    if not text:
        return None
    m = _JSON_FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class ZanslabClient:
    """OpenAI-compatible client for Zanslab API with automatic model fallback and cooldown."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://zanslab.id/v1",
        model: str = "de/deepseek-v4.1-flash",
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = (base_url.strip().rstrip("/") or "https://zanslab.id/v1")
        self.model = model.strip() or "de/deepseek-v4.1-flash"
        self._bad_models_until: dict[str, float] = {}
        self._client = httpx.Client(
            http2=True,
            timeout=httpx.Timeout(connect=4.0, read=25.0, write=10.0, pool=4.0),
            limits=httpx.Limits(keepalive_expiry=20.0),
        )

    def close(self) -> None:
        """Close the persistent HTTP client."""
        self._client.close()

    def _candidate_models(self) -> list[str]:
        all_models = [self.model] + [m for m in ZANSLAB_FALLBACK_MODELS if m != self.model]
        now = time.monotonic()
        healthy = [m for m in all_models if self._bad_models_until.get(m, 0.0) <= now]
        return healthy if healthy else all_models[-1:]

    def _post_chat_completions(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 1200,
        temperature: float = 0.85,
        timeout: httpx.Timeout | None = None,
    ) -> str | None:
        if not self.api_key:
            return None
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        models_to_try = self._candidate_models()
        for model_name in models_to_try:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            try:
                if timeout is not None:
                    resp = self._client.post(url, headers=headers, json=payload, timeout=timeout)
                else:
                    resp = self._client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException as err:
                logger.warning("Zanslab timeout (%s): %s — cooling down 90s", model_name, err)
                self._bad_models_until[model_name] = time.monotonic() + 90.0
                continue
            except Exception as err:
                logger.warning("Zanslab request error (%s): %s", model_name, err)
                continue

            if resp.status_code in {429, 500, 502, 503, 504}:
                logger.warning(
                    "Zanslab HTTP %s (%s): %s — cooling down 90s",
                    resp.status_code,
                    model_name,
                    resp.text[:180],
                )
                self._bad_models_until[model_name] = time.monotonic() + 90.0
                continue

            if resp.status_code != 200:
                logger.warning("Zanslab HTTP %s (%s): %s", resp.status_code, model_name, resp.text[:180])
                continue

            try:
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    continue
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):
                    content = " ".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                cleaned = _strip_think_tags(str(content or ""))
                if cleaned:
                    return cleaned
            except Exception as err:
                logger.warning("Zanslab parse error (%s): %s", model_name, err)
                continue

        return None

    def generate_reply(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_text: str,
        media_bytes: bytes | None = None,
        media_mime: str | None = None,
        use_google_search: bool = False,
    ) -> str | None:
        """Generate a chat reply via Zanslab OpenAI-compatible API.

        Supports text and image/* vision inputs. Returns None for non-image binary media
        so callers can fall back to Gemini.
        """
        _ = use_google_search
        if media_bytes and media_mime and not media_mime.lower().startswith("image/"):
            return None

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in history[-14:]:
            if item.get("intent") == "gemini_unavailable":
                continue
            role = "assistant" if item.get("role") == "bot" else "user"
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            speaker = str(item.get("speaker") or "").strip()
            formatted = f"{speaker}: {txt}" if (speaker and role == "user") else txt
            if len(messages) > 1 and messages[-1]["role"] == role and isinstance(messages[-1]["content"], str):
                messages[-1]["content"] += f"\n{formatted}"
            else:
                messages.append({"role": role, "content": formatted})

        if media_bytes and media_mime and media_mime.lower().startswith("image/"):
            b64 = base64.b64encode(media_bytes).decode("ascii")
            prompt_text = user_text.strip() or "Bu rasmga tabiiy, jonli munosabat bildir."
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_mime};base64,{b64}"},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        return self._post_chat_completions(messages, max_tokens=1536, temperature=0.88)

    def generate_grounded_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        use_search_tool: bool = False,
    ) -> str | None:
        """Generate long-form text (e.g. daily AI news digest) via Zanslab."""
        _ = use_search_tool
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._post_chat_completions(
            messages,
            max_tokens=max_tokens,
            temperature=0.65,
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=12.0, pool=5.0),
        )

    def extract_memory_delta(
        self,
        messages: list[dict[str, str]],
        current_facts: dict[str, str],
        current_summary: str,
        current_utc_iso: str = "",
    ) -> dict[str, Any] | None:
        """Extract structured memory updates as JSON via Zanslab."""
        convo_lines = "\n".join(
            f"{'Foydalanuvchi' if m.get('role') == 'user' else 'Jishuka'}: {str(m.get('text') or '')[:300]}"
            for m in messages[-16:]
        )
        system_prompt = (
            "Sen suhbatdan xotira ajratuvchi yordamchisan. Faqat TOZA JSON obyekt qaytar, boshqa matn yozma.\n"
            "Schema:\n"
            '{"facts": {"key": "value"}, '
            '"events": [{"event_text": "qisqa voqea", "follow_up_at": "YYYY-MM-DDTHH:MM:SS+00:00 or null"}], '
            '"inside_jokes": [{"trigger": "comma,keywords", "lore": "short description"}], '
            '"summary": "2-3 gapli qisqa o\'zbekcha xulosa"}'
        )
        user_prompt = (
            f"Hozirgi UTC vaqt: {current_utc_iso}\n"
            f"Oldingi faktlar: {json.dumps(current_facts, ensure_ascii=False)}\n"
            f"Oldingi xulosa: {current_summary}\n"
            f"Oxirgi suhbat:\n{convo_lines}"
        )
        raw = self._post_chat_completions(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=600,
            temperature=0.2,
            timeout=httpx.Timeout(connect=4.0, read=18.0, write=8.0, pool=4.0),
        )
        if not raw:
            return None
        return _extract_json_object(raw)
