"""Psychological state engine: Emotional Inertia (valence/tension) and Circadian Energy."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def is_night_time(tz_name: str = "Asia/Tashkent", now_utc: datetime | None = None) -> bool:
    """Return True during late-night quiet hours (00:30-07:30 local time)."""
    ref = now_utc or datetime.now(timezone.utc)
    try:
        local_dt = ref.astimezone(ZoneInfo(tz_name))
    except Exception:
        local_dt = ref
    minutes = local_dt.hour * 60 + local_dt.minute
    return 30 <= minutes < 7 * 60 + 30


def circadian_energy(tz_name: str = "Asia/Tashkent", now_utc: datetime | None = None) -> tuple[float, str]:
    """Return (energy 0.25..0.95, acoustic/persona note) based on local time of day."""
    ref = now_utc or datetime.now(timezone.utc)
    try:
        local_dt = ref.astimezone(ZoneInfo(tz_name))
    except Exception:
        local_dt = ref

    minutes = local_dt.hour * 60 + local_dt.minute
    if minutes >= 23 * 60 + 30 or minutes < 6 * 60 + 30:
        return 0.30, "Tungi sokin, past ohangli, sirli va bosiq ovoz"
    if 6 * 60 + 30 <= minutes < 11 * 60:
        return 0.60, "Ertalabki xotirjam, tiniq va sovuqqon fokusli kayfiyat"
    if 11 * 60 <= minutes < 18 * 60:
        return 0.78, "Kunduzgi hushyor, vazmin va o'ziga ishongan energiya"
    return 0.68, "Kechqurungi sirli, mayin pichingli va sokin kayfiyat"


def update_emotional_state(
    valence: float,
    tension: float,
    sentiment: str,
    matched_intent: str | None = None,
) -> tuple[float, float, str]:
    """Apply emotional inertia (0.72 * old + 0.28 * target) for valence and tension/araz."""
    target_valence = 0.25
    target_tension = max(0.0, tension * 0.70)

    if matched_intent == "insult" or sentiment == "negative":
        target_valence = -0.85
        target_tension = min(1.0, tension + 0.55)
    elif matched_intent == "apology":
        target_valence = 0.35
        target_tension = 0.0
    elif matched_intent == "flirt" or sentiment == "flirty":
        target_valence = 0.85
        target_tension = max(0.0, tension - 0.45)
    elif matched_intent in {"compliment", "thanks"} or sentiment == "positive":
        target_valence = 0.65
        target_tension = max(0.0, tension - 0.20)
    elif matched_intent == "user_sad" or sentiment == "sad":
        target_valence = 0.15
        target_tension = max(0.0, tension - 0.15)

    new_valence = max(-1.0, min(1.0, 0.72 * valence + 0.28 * target_valence))
    if matched_intent == "apology":
        new_tension = max(0.0, min(1.0, 0.50 * tension))
    else:
        new_tension = max(0.0, min(1.0, 0.72 * tension + 0.28 * target_tension))

    if new_tension >= 0.45:
        note = "Muzdek sovuqqonlik va o'tkir chegara — baqirma va qo'pol bo'lma, lekin qisqa, keskin va vazmin gapir; samimiy uzr so'rasa sekin yumsha"
    elif new_tension >= 0.20:
        note = "Yengil masofa va piching bor — qisqa, bosiq va nozik kinoya bilan javob ber"
    elif new_valence >= 0.55:
        note = "Kamdan-kam ochiladigan iliq va sirli kayfiyat — vazmin, lekin chin dildan mehrli"
    elif new_valence <= -0.25:
        note = "Biroz sovuq, ehtiyotkor va sinchkov holat"
    else:
        note = "Xotirjam, sirli, o'ziga ishongan va bosiq holat"

    return round(new_valence, 3), round(new_tension, 3), note
