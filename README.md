# Jishuka AI Roleplay Bot (*Overgeared*)

**Jishuka** (*Overgeared* / *Bow Saint*) roleplay Telegram boti — gibrid rejimda ishlaydi:
- **Gemini API** ulangan bo‘lsa, jonli va erkin javoblarni Gemini beradi (`ai_engine/gemini_client.py`);
- API kalit bo‘lmasa yoki tarmoq uzilsa, avtomatik ravishda **100% lokal o‘zbekcha NLP dvijogiga** (`ai_engine/nlp.py`) o‘tadi.

## Imkoniyatlari
- **Gibrid AI (Gemini + Lokal NLP):** `GEMINI_API_KEY` berilganda Jishuka xarakteri va foydalanuvchi xotirasini promptga qo‘shib Gemini orqali javob beradi; aks holda TF-IDF + fuzzy matching dvijogida ishlaydi.
- **Uzoq muddatli xotira (`ai_engine/memory.py`):** SQLite bazasida foydalanuvchi ismi, yoshi, yoqtirgan narsalari, suhbat tarixi va munosabat darajasini (0–100) saqlaydi.
- **Ko‘p qadamli kontekst:** Masalan, Jishuka *"Mashqni hozir boshlaymizmi?"* deb so‘rasa va siz *"ha"* desangiz, davomini tushunib javob beradi.
- **Kayfiyat va Munosabat tizimi:** Suhbat ohangiga qarab Jishukaning kayfiyati (*Sho‘x, O‘ziga ishongan, Jangovar, Samimiy, Biroz ranjigan*) va unvoningiz (*Yangi tanish → Gildiya yangisi → Ishonchli hamkor → Eng yaqin do‘st*) o‘zgarib boradi.
- **Takrorlanmas javoblar:** Oxirgi yuborilgan javoblarni eslab qolib, bir xil gapni ketma-ket qaytarmaydi.
- **Jonli o‘qitish (`/teach`):** Botni o‘chirmasdan Telegram’ning o‘zidan yangi savol-javob o‘rgatish mumkin.

---

## O‘rnatish va ishga tushirish

### 1. Virtual muhit va kutubxonalarni o‘rnatish
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Terminalda sinab ko‘rish (Telegram tokensiz)
```powershell
python cli_chat.py
```

### 3. Telegram botni ulash (`@BotFather`)
1. Telegram’da **@BotFather** ga kiring va `/newbot` buyrug‘ini bering.
2. Bot nomi va `username` kiriting, berilgan **API Token**ni nusxalang.
3. `.env.example` faylidan `.env` faylini yarating va tokenlarni joylang:
   ```env
   BOT_TOKEN=123456789:ABCdef...
   ADMIN_IDS=123456789
   DB_PATH=data/jishuka.db
   GEMINI_API_KEY=AI_STUDIO_KALITINGIZ
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   *(Izoh: `ADMIN_IDS` bo‘sh qoldirilsa, `/teach` hamma uchun ochiq bo‘ladi; `GEMINI_API_KEY` bo‘sh qoldirilsa, bot faqat lokal NLP rejimida ishlaydi.)*

4. Botni ishga tushiring:
   ```powershell
   python bot.py
   ```

---

## Render (Web Service) da 24/7 ishga tushirish
1. Loyihani **GitHub** repo’ga yuklang (`.env` fayli `.gitignore` orqali yashirilgan, uni GitHub’ga qo‘shmang!).
2. Render’da **New → Web Service** tanlang va GitHub repo’ni ulang.
3. Sozlamalarni kiriting:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python bot.py`
4. **Environment Variables** bo‘limiga qo‘shing:
   - `BOT_TOKEN` — `@BotFather` tokeni
   - `GEMINI_API_KEY` — Gemini API kaliti
   - `GEMINI_MODEL` — `gemini-3.5-flash-lite`
   - `ADMIN_IDS` — Telegram ID’ingiz (ixtiyoriy)
   *(Render avtomatik beradigan `PORT` o‘zgaruvchisini bot o‘zi ko‘rib, `/` manzilida healthcheck HTTP serverini yoqadi.)*

---

## Bot buyruqlari
- `/start` — Suhbatni boshlash
- `/help` — Buyruqlar ro‘yxati
- `/profile` — Munosabat darajasi, kayfiyat va saqlangan faktlarni ko‘rish
- `/mood` — Jishuka kayfiyatini tugmalar orqali almashtirish
- `/teach savol | javob` — Yangi savol-javob o‘rgatish
- `/unknowns` — Bot tushunmagan oxirgi xabarlarni ko‘rish (admin)
- `/reset` — Foydalanuvchi xotirasini tozalash

## Testlarni ishga tushirish
```powershell
python -m unittest discover -s tests -v
```
