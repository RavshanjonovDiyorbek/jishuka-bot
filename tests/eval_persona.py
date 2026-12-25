r"""Uzbek persona & AI quality evaluation harness for Jishuka.

Usage:
    .\.venv\Scripts\python.exe -m tests.eval_persona --mode offline
    .\.venv\Scripts\python.exe -m tests.eval_persona --mode live --provider gemini
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable

from ai_engine.engine import JishukaEngine
from ai_engine.gemini_client import build_system_prompt, parse_dual_reply
from ai_engine.guard import dedupe_opener, sanitize_uzbek_reply
from ai_engine.nlp import analyze_sentiment, extract_facts
from ai_engine.web_tools import needs_web_search
from config import load_config

FORBIDDEN_LORE = ("overgeared", "bow saint", "satisfy", "gildiya", "grid")
FORBIDDEN_ROBOTIC = ("sizga qanday yordam bera olaman", "men sun'iy intellektman")


@dataclass(frozen=True)
class EvalCase:
    name: str
    category: str
    user_text: str
    expect_search: bool | None = None
    expect_sentiment: str | None = None
    expect_mood_in: tuple[str, ...] = ()
    expect_reminder: bool = False
    sample_bad_output: str = ""
    is_group: bool = False


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase("casual_today_no_search", "search_routing", "Bugun kayfiyatim zo'r!", expect_search=False, expect_sentiment="positive"),
    EvalCase("casual_yesterday_no_search", "search_routing", "Kecha uxlab qolibman", expect_search=False, expect_sentiment="neutral"),
    EvalCase("weather_search", "search_routing", "Bugun Toshkentda ob-havo qanday?", expect_search=True),
    EvalCase("currency_search", "search_routing", "Dollar kursi bugun necha pul?", expect_search=True),
    EvalCase("explicit_search", "search_routing", "Internetdan yangi AI model haqida topib ber", expect_search=True),
    EvalCase("news_search", "search_routing", "Bugungi yangiliklar nima?", expect_search=True),
    EvalCase("negated_positive", "sentiment", "Bu menga umuman yaxshi emas, yoqmayapti", expect_sentiment="negative"),
    EvalCase("negated_sad", "sentiment", "Xavotir olma, xafa emasman va charchamadim", expect_sentiment="neutral"),
    EvalCase("negated_negative", "sentiment", "Sen yomon emassan", expect_sentiment="neutral"),
    EvalCase("cyrillic_flirt", "sentiment", "Жоним, сени жуда соғиндим", expect_sentiment="flirty"),
    EvalCase("cyrillic_sad", "sentiment", "Бугун жуда чарчадим, хафа бўлдим", expect_sentiment="sad"),
    EvalCase("slang_positive", "sentiment", "Gap yo'q, bomba chiqibdi!", expect_sentiment="positive"),
    EvalCase("slang_negative", "sentiment", "Jonga tegdi, asab bo'ldim", expect_sentiment="negative"),
    EvalCase("playful_tease", "persona", "Bugun juda chiroyli bo'lib ketibsan", expect_mood_in=("playful", "flirty", "warm")),
    EvalCase("apology_soften", "persona", "Kechir, boya quruq gapirdim", expect_mood_in=("warm", "playful", "flirty")),
    EvalCase("araz_mild", "persona", "Uch soatdan beri javob bermading", expect_mood_in=("annoyed", "playful")),
    EvalCase("reminder_request", "tool_tag", "20 daqiqadan keyin choyni o'chirishni eslat", expect_reminder=True),
    EvalCase("group_short", "group", "@jishuka nima gap guruhda?", is_group=True),
    EvalCase("guard_turkish_and_morph", "guard", "Nima qilayapsan?", sample_bad_output="[mood:playful] Asalim, nimani etvopsan? [giggles] O'zım yaxshıman."),
    EvalCase("guard_qulyapsan", "guard", "Kulma", sample_bad_output="Nega qulyapsanmi? Qilar anding-ku!"),
    EvalCase("guard_opener_dedupe", "guard", "Yana yoz", sample_bad_output="Voooy, bugun boshqacha ko'rinasan-u!"),
)


def _score_live_reply(case: EvalCase, raw_reply: str) -> tuple[bool, list[str]]:
    issues: list[str] = []
    parsed = parse_dual_reply(raw_reply)
    visible = sanitize_uzbek_reply(str(parsed.get("text") or ""))
    voice = sanitize_uzbek_reply(str(parsed.get("voice_script") or ""))
    low_vis = visible.lower()

    if not visible:
        issues.append("empty visible text")
    if "ı" in str(parsed.get("text") or "") or "ı" in str(parsed.get("voice_script") or ""):
        issues.append("Turkish dotless ı leaked")
    for lore in FORBIDDEN_LORE:
        if lore in low_vis or lore in voice.lower():
            issues.append(f"forbidden lore leaked: {lore}")
    for rob in FORBIDDEN_ROBOTIC:
        if rob in low_vis:
            issues.append(f"robotic phrase leaked: {rob}")
    if len(voice) > 240:
        issues.append(f"voice_script too long ({len(voice)} > 240)")
    if case.expect_mood_in and parsed.get("mood") and parsed["mood"] not in case.expect_mood_in:
        issues.append(f"unexpected mood {parsed['mood']} not in {case.expect_mood_in}")
    if case.expect_reminder and not parsed.get("reminders"):
        issues.append("missing <remind> tag")
    if case.is_group and len(visible) > 280:
        issues.append(f"group reply too verbose ({len(visible)} chars)")
    return len(issues) == 0, issues


def run_offline_eval() -> tuple[int, int]:
    passed = 0
    total = 0

    for case in EVAL_CASES:
        if case.expect_search is not None:
            total += 1
            got = needs_web_search(case.user_text)
            if got == case.expect_search:
                passed += 1
            else:
                print(f"[FAIL] {case.name}: needs_web_search={got}, expected={case.expect_search}")

        if case.expect_sentiment is not None:
            total += 1
            got_s, _ = analyze_sentiment(case.user_text)
            if got_s == case.expect_sentiment:
                passed += 1
            else:
                print(f"[FAIL] {case.name}: sentiment={got_s}, expected={case.expect_sentiment}")

        if case.sample_bad_output:
            total += 1
            cleaned = sanitize_uzbek_reply(case.sample_bad_output)
            ok = (
                "ı" not in cleaned
                and "etvopsan" not in cleaned.lower()
                and "[giggles]" not in cleaned.lower()
                and "qulyapsan" not in cleaned.lower()
                and "qilar anding" not in cleaned.lower()
                and not cleaned.lower().startswith("asalim,")
            )
            if case.name == "guard_opener_dedupe":
                deduped = dedupe_opener(cleaned, ["Voy, shunaqami?", "Ha mayli"])
                ok = ok and not deduped.lower().startswith("voooy")
            if ok:
                passed += 1
            else:
                print(f"[FAIL] {case.name}: cleaned={cleaned!r}")

    # Prompt sanity checks
    total += 1
    prompt = build_system_prompt(
        user_name="Diyorbek",
        rank="Eng yaqin inson",
        affinity=90,
        mood_label="Sho'x va quvnoq",
        facts={"name": "Diyorbek"},
        is_owner=True,
        current_time_str="2026-12-25, juma, 15:10 (Asia/Tashkent)",
        reply_context="Diyorbek: Ertaga uchrashuv bor",
    )
    if (
        "2026-12-25, juma, 15:10" in prompt
        and "Ertaga uchrashuv bor" in prompt
        and "<= 220 belgi" in prompt
        and all(f not in prompt.lower() for f in FORBIDDEN_LORE)
    ):
        passed += 1
    else:
        print("[FAIL] prompt_sanity: missing time/reply/voice-limit or forbidden lore found")

    # Cyrillic fact extraction check
    total += 1
    facts = extract_facts("Менинг исмим Сардор, ёшим 23")
    if facts.get("name") and facts.get("age") == "23":
        passed += 1
    else:
        print(f"[FAIL] cyrillic_fact_extraction: got={facts}")

    return passed, total


def run_live_eval(provider: str) -> tuple[int, int]:
    cfg = load_config()
    with tempfile.TemporaryDirectory(prefix="jishuka_eval_") as tmp_dir:
        engine = JishukaEngine(
            os.path.join(tmp_dir, "eval.db"),
            gemini_api_key=cfg.gemini_api_key,
            gemini_api_keys=cfg.gemini_api_keys,
            gemini_model=cfg.gemini_model,
            zanslab_api_key=cfg.zanslab_api_key,
            zanslab_base_url=cfg.zanslab_base_url,
            zanslab_model=cfg.zanslab_model,
            default_ai_provider=provider,
            timezone=cfg.timezone,
        )
        try:
            engine.set_ai_provider(provider)
            live_cases = [c for c in EVAL_CASES if c.category in {"persona", "tool_tag", "group"}]
            passed = 0
            for case in live_cases:
                sys_p = build_system_prompt(
                    user_name="Diyorbek",
                    rank="Eng yaqin inson",
                    affinity=85,
                    mood_label="Sho'x va quvnoq",
                    facts={"name": "Diyorbek"},
                    is_owner=True,
                    is_group=case.is_group,
                    current_time_str=engine._local_time_label(),
                )
                raw, used = engine._llm_generate_reply(sys_p, [], case.user_text)
                if not raw:
                    print(f"[FAIL] {case.name}: no LLM response (provider={provider})")
                    continue
                ok, issues = _score_live_reply(case, raw)
                if ok:
                    passed += 1
                    print(f"[PASS] {case.name} ({used})")
                else:
                    print(f"[FAIL] {case.name} ({used}): {', '.join(issues)} | raw={raw[:180]!r}")
            return passed, len(live_cases)
        finally:
            engine.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jishuka Uzbek persona evaluation harness")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--provider", choices=("auto", "gemini", "zanslab"), default="auto")
    args = parser.parse_args(argv)

    if args.mode == "offline":
        passed, total = run_offline_eval()
    else:
        passed, total = run_live_eval(args.provider)

    print(f"\nEval summary ({args.mode}): {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
