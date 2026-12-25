"""Local terminal chat tester for Jishuka AI Engine (no Telegram token required)."""

from __future__ import annotations

from ai_engine import JishukaEngine
from config import load_config


def main() -> None:
    cfg = load_config()
    engine = JishukaEngine(
        cfg.db_path,
        gemini_api_key=cfg.gemini_api_key,
        gemini_model=cfg.gemini_model,
        database_url=cfg.database_url,
        owner_ids=cfg.admin_ids,
    )
    user_id = 1001
    tg_name = "Mehmon"

    print("Jishuka AI (Lokal Terminal Rejimi — Ada Wong xarakteri)")
    print("Buyruqlar: /profile, /teach savol | javob, /reset, exit")
    print("-" * 50)

    try:
        while True:
            try:
                user_text = input("Siz: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nXayr.")
                break

            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit", "chiqish"}:
                print("Jishuka: Ko'rishguncha. Ehtiyot bo'l.")
                break
            if user_text == "/profile":
                prof = engine.get_profile(user_id, tg_name)
                print(
                    f"[Profil] Ism: {prof['name']} | Maqom: {prof['rank']} ({prof['affinity']}/100) "
                    f"| Kayfiyat: {prof['mood_label']} | Rejim: {prof['ai_mode']} | Faktlar: {prof['facts']}"
                )
                continue
            if user_text == "/reset":
                engine.reset(user_id)
                print("Jishuka: Xotira tozalandi. Boshidan boshlaymiz.")
                continue
            if user_text.startswith("/teach "):
                payload = user_text[7:].strip()
                if "|" not in payload:
                    print("[Xato] Format: /teach savol | javob")
                    continue
                pattern, response = [p.strip() for p in payload.split("|", 1)]
                engine.teach(pattern, response, user_id)
                print("[O'rganildi] Yangi savol-javob saqlandi!")
                continue

            reply = engine.reply(user_id, tg_name, user_text)
            print(f"Jishuka: {reply}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
