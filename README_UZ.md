# S&P 500 + NASDAQ-100 Swing-Treyding Telegram Bot (GitHub Actions — 100% Bepul)

Ushbu loyiha GitHub Actions serverlarida **mutlaqo bepul** ishlaydi:
- Har **dushanba va chorshanba kuni Toshkent vaqti bilan soat 18:00 atrofida** (13:00 UTC) avtomatik ishga tushadi.
- **S&P 500 va NASDAQ-100** tarkibidagi 500+ likvid aksiyani texnik (60%) + fundamental (40%) + 15 kunlik Earnings filtri va tarixiy backtest bo'yicha tekshiradi.
- Eng kuchli **TOP 10 nomzod**ni Stop-Loss, Take-Profit, aksiyalar soni va tayyor Excel/CSV fayli bilan to'g'ridan-to'g'ri **Telegram**ingizga yuboradi.

---

## 5 daqiqalik sozlash qo'llanmasi

### 1-qadam: Telegram bot oching va Token oling
1. Telegram'da **@BotFather** ga kiring va `/newbot` buyrug'ini bering.
2. Botga nom va username bering (masalan, `mening_swing_bot`).
3. BotFather bergan **API Token** ni nusxalab oling (masalan: `7123456:AAH...`).
4. Yangi botingizga kirib **Start** tugmasini bosing (muhim: Start bosmasangiz bot sizga yoza olmaydi!).

### 2-qadam: O'zingizning Telegram Chat ID ingizni biling
1. Telegram'da **@userinfobot** ga kirib `/start` bosing.
2. U ko'rsatgan **Id** raqamini nusxalang (masalan: `123456789`).

### 3-qadam: Loyihani GitHub'ga yuklang
1. [github.com](https://github.com) saytida bepul akkaunt oching va **New repository** (Private qilib qo'ysangiz ham bo'ladi) yarating.
2. Ushbu ZIP ichidagi barcha fayllarni (`.github/workflows/swing_screener.yml`, `scanner.py`, `requirements.txt`, `README_UZ.md`) shu repository'ga yuklang.
   > **Diqqat:** `.github/workflows/swing_screener.yml` fayli aynan `.github/workflows/` papkasi ichida turishi shart.

### 4-qadam: GitHub Secrets ga Token va Chat ID ni kiriting
1. GitHub repository sahifasida **Settings** -> **Secrets and variables** -> **Actions** bo'limiga kiring.
2. **New repository secret** tugmasini bosib ikkita maxfiy kalit qo'shing:
   - Nomi: `TELEGRAM_BOT_TOKEN` | Qiymati: BotFather bergan token
   - Nomi: `TELEGRAM_CHAT_ID` | Qiymati: sizning Chat ID raqamingiz

### 5-qadam: Birinchi marta qo'lda sinab ko'ring
1. Repository'ning yuqori menyusidan **Actions** bo'limiga o'ting.
2. Chap tarafdan **10-15 Kunlik Swing Skriner (Telegram)** ni tanlang.
3. **Run workflow** tugmasini bosing (xohlasangiz kapital va risk foizini o'zgartiring) -> 2–3 daqiqada Telegram'ingizga TOP 10 hisobot va CSV fayl keladi!
