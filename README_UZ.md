# S&P 500 + NASDAQ-100 Swing-Treyding Telegram Bot (GitHub Actions — 100% Bepul)

Ushbu loyiha GitHub Actions serverlarida **mutlaqo bepul** ishlaydi:
- Har **dushanba va chorshanba kuni Toshkent vaqti bilan soat 18:00 atrofida** (13:00 UTC) avtomatik ishga tushadi.
- **S&P 500 va NASDAQ-100** tarkibidagi 500+ likvid aksiyani texnik (60%) + fundamental (40%) + hisobot (Earnings) filtri (21 kun) va tarixiy backtest bo'yicha tekshiradi.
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
3. **Ixtiyoriy:** har bir aksiyaga qisqa AI izoh qo'shish uchun uchinchi kalitni qo'shing:
   - Nomi: `GEMINI_API_KEY` | Qiymati: [Google AI Studio](https://aistudio.google.com/apikey) dan olingan bepul API kalit
   > Bu kalit bo'lmasa ham bot to'liq ishlaydi, faqat AI izohlari chiqmaydi.

### 5-qadam: Birinchi marta qo'lda sinab ko'ring
1. Repository'ning yuqori menyusidan **Actions** bo'limiga o'ting.
2. Chap tarafdan **10-15 Kunlik Swing Skriner (Telegram)** ni tanlang.
3. **Run workflow** tugmasini bosing (xohlasangiz kapital va risk foizini o'zgartiring) -> 2–3 daqiqada Telegram'ingizga TOP 10 hisobot va CSV fayl keladi!

---

## Qo'lda ishga tushirish sozlamalari (Run workflow)

**Run workflow** tugmasini bosganda quyidagi maydonlarni o'zgartirish mumkin. Avtomatik (dushanba/chorshanba) ishga tushishda standart qiymatlar ishlatiladi.

| Maydon | Standart | Ma'nosi |
|---|---|---|
| `capital` | `10000` | Savdo kapitali ($). Aksiyalar soni shunga qarab hisoblanadi. |
| `risk_pct` | `1.5` | Bitta savdoda kapitalning necha foizini xavf ostiga qo'yish. |
| `universe` | `all` | Qaysi aksiyalar tekshiriladi (pastga qarang). |
| `sector_filter` | `all` | Faqat bitta sohani tekshirish (pastga qarang). |
| `target_chat_id` | bo'sh | Natijani boshqa Telegram chat/guruhga yuborish. Bo'sh bo'lsa `TELEGRAM_CHAT_ID` ishlatiladi. |
| `check_ticker` | bo'sh | Faqat bitta aksiyani tekshirish, masalan `NVDA`. |
| `top_n` | `10` | Nechta aksiya tavsiya qilinadi. |
| `scoring` | `v1` | Ball tizimi. `v2` — yangi texnik ball va fundamental filtr (pastga qarang). |
| `max_portfolio_risk` | `6` | Barcha tavsiyalarni olsangiz jami risk necha foizdan oshmasin. Jami pozitsiya ham kapitaldan oshmaydi; limitga sig'maganlar "faqat kuzatuv" (0 dona) bo'ladi. |

### Bozor (`universe`)

| Qiymat | Nima tekshiriladi |
|---|---|
| `all` | S&P 500 + NASDAQ-100 (~500 ta aksiya) |
| `all900` | S&P 500 + S&P 400 MidCap + NASDAQ-100 (~900 ta aksiya). Ko'proq imkoniyat, lekin ishlash vaqti 2 barobar uzoqroq. |
| `sp500` | Faqat S&P 500 |
| `nasdaq100` | Faqat NASDAQ-100 |

### Soha filtri (`sector_filter`)

| Qiymat | Qaysi sohalar kiradi |
|---|---|
| `all` | Barcha sohalar (bitta sohadan ko'pi bilan 2 ta aksiya TOP 10 ga kiradi) |
| `it` | Texnologiya va Aloqa/Media |
| `energy` | Yoqilg'i va Energetika |
| `healthcare` | Tibbiyot |
| `consumer` | Iste'mol va Oziq-ovqat/Maishiy |
| `financials` | Moliya va Bank |
| `industrials` | Sanoat va Xomashyo |

Soha tanlanganda "bitta sohadan 2 ta" cheklovi olib tashlanadi va TOP 10 butunlay o'sha sohadan tuziladi.

---

## Backtest qanday hisoblanadi

Har bir nomzod uchun so'nggi ~18 oylik tarix bo'yicha xuddi shu texnik signal sinab ko'riladi:
- Kirish: signal kuni yopilish narxi. Stop: 1.5 × ATR, maqsad: 3 × ATR, +1.5 ATR dan keyin stop kirish narxiga suriladi, ko'pi bilan 15 kun ushlanadi.
- **RS vs SPY** har bir tarixiy kun uchun o'sha kungacha bo'lgan ma'lumotdan alohida hisoblanadi (oldin bitta qat'iy qiymat ishlatilardi).
- **Komissiya va sirpanish** kirishda ham, chiqishda ham ayiriladi. Standart: har bir tomonga 0.1%. O'zgartirish uchun workflow'dagi `env` bo'limiga `BT_COMMISSION_PCT: '0.05'` kabi qator qo'shing.

Natijada **Win rate** (yutuqli savdolar foizi) va **Profit factor** (jami foyda / jami zarar) hisobotda ko'rsatiladi.

---

## Ball tizimlari: v1 va v2

- **v1** (standart): texnik ball 60% + fundamental ball 40% (P/E, daromad o'sishi, qarz, ROE).
- **v2**: texnik ball silliq hisoblanadi (zinapoya yo'q) va qo'shimcha ravishda 6 oylik momentum, sokin (kam hajmli) pullback, qaytish tasdig'i (yopilish kechagi maksimumdan yuqori) va EMA50 o'sishini hisobga oladi. Fundamental endi vazn emas, **filtr**: zarar ko'rayotgan, daromadi 5% dan ko'p tushgan yoki qarzi juda yuqori (banklar/ko'chmas mulk/kommunaldan tashqari) kompaniyalar chiqariladi. Ustiga oxirgi hisobot kutilgandan yaxshi chiqqani va tahlilchilar prognozni oshirgani uchun +10 gacha bonus (⚡ qatorida ko'rinadi).

Backtest workflow har doim v1 va v2 ni yonma-yon solishtiradi. v2 yaxshiroq chiqsa, uni doimiy yoqish uchun: **Settings → Secrets and variables → Actions → Variables** bo'limida `SCORING` = `v2` o'zgaruvchisini qo'shing (jadvalli ishga tushishlar ham shuni ishlatadi).

---

## Strategiyani tarixda sinash (Backtest workflow)

**Actions → Backtest (strategiyani tarixda sinash) → Run workflow**. Jonli botning texnik qoidalari 3–5 yillik tarixda butun ro'yxat bo'yicha sinaladi (Dushanba/Chorshanba signal, portfel va pasayish bozori limitlari, komissiya) va natija **SPY ni ushlab turish** bilan solishtiriladi: yillik daromad, eng katta pasayish, yutuq foizi, yillar kesimi. `grid: true` bo'lsa ball chegarasi 60..80 solishtiriladi. Natija Telegram'ga keladi, savdolar CSV'si esa run sahifasidagi **Artifacts** bo'limida.

Cheklov: fundamental ko'rsatkichlar va hisobot sanalari tarixiy emas, ro'yxat esa bugungi S&P tarkibi, shuning uchun natija biroz optimistik bo'ladi.

Kompyuterda: `python backtest.py --demo --grid` (internetsiz) yoki `python backtest.py --years 5`.

---

## Kompyuterda sinash

```bash
pip install -r requirements.txt
python scanner.py --demo                 # internetsiz, sun'iy ma'lumot bilan sinov
python scanner.py --ticker NVDA          # bitta aksiya
python scanner.py --sector energy        # bitta soha
UNIVERSE=all900 python scanner.py        # 900 ta aksiya
```
Telegram'ga yuborish uchun `TELEGRAM_BOT_TOKEN` va `TELEGRAM_CHAT_ID` muhit o'zgaruvchilarini o'rnating.

---

## Telegram: faqat chiquvchi hisobotlar

Bot tokenining kiruvchi xabarlarini (buyruqlar, tugma bosishlar) boshqa xizmat **webhook** orqali qabul qiladi.
Shuning uchun aksiya Telegram'dan hech narsa o'qimaydi va webhookka tegmaydi: `getUpdates`, `setWebhook`,
`deleteWebhook` kodda taqiqlangan. Hisobotlarda faqat grafik havolalari bor, «Olindi» tugmalari va buyruqlar yo'q.

- Skaner hisobotlari jadval bo'yicha yuboriladi (o'zgarmagan).
- `.github/workflows/telegram_bot.yml` ("Telegram narx ogohlantirishlari") bozor soatlarida har 30 daqiqada ishlaydi.
  Shifrlangan holatda kuzatilayotgan pozitsiya bo'lsa, yopilgan 5 daqiqalik shamlar bo'yicha 🛡 / 🎯 / 🛑
  darajalarga yetganda bir martalik xabar yuboradi. Bu broker ijrosi emas va kechikishi mumkin.
- Holat yo'q va `init_state` so'ralmagan bo'lsa, bot hech narsa yaratmaydi va yashil tugaydi.
- **Amalda:** kiruvchi tugmalar yo'qligi sababli bot holatiga yangi pozitsiya qo'shilmaydi, shuning uchun narx
  ogohlantirishlari o'z-o'zidan ishlamaydi. Kutiladigan xabarlar faqat skaner hisobotlari. Paper savdolar
  alohida, shifrlangan paper jurnalda kuzatiladi (CSV hisobot bilan keladi).
- Portfel holati GitHub Actions keshida **shifrlangan** holda saqlanadi (AES-256-GCM, `bot_state/state.enc`).
  Public repoda kesh begonalarga ko'rinishi mumkin, shuning uchun ochiq matn keshga tushmaydi. Eski ochiq
  `state.json` birinchi ishga tushishda shifrlanadi, eski ochiq keshlar o'chiriladi. Oxirgi 5 nusxa zaxira sifatida qoladi.
  Bot workflow'i 7 kundan ortiq o'chirib qo'yilsa, kesh o'chib ketishi mumkin.
- **Kerakli secret: `STATE_KEY`.** Yaratish: `python state_store.py --new-key` (yoki
  `python -c "import base64,os;print(base64.b64encode(os.urandom(32)).decode())"`), natijani
  Settings → Secrets and variables → Actions → New repository secret → `STATE_KEY` ga qo'ying.
  Kalit yo'qolsa, shifrlangan portfel va jurnalni ochib bo'lmaydi. Kalit yo'q yoki holat buzilgan bo'lsa, bot
  hech narsani qayta ishlamaydi va holatga tegmaydi (fail-closed).

## Xarajat, likvidlik va hajm sozlamalari

Skaner, paper jurnal va backtest bitta dvigateldan (`engine.py`) foydalanadi. Qiymatlarni
Settings → Secrets and variables → Actions → **Variables** bo'limida o'zgartirish mumkin
(bo'sh bo'lsa standart ishlatiladi). Joriy qiymatlar har hisobotda "⚙️" qatorida ko'rinadi.

| Variable | Ma'nosi | Standart |
|---|---|---|
| `MIN_COMMISSION_USD` | buyurtma boshiga minimal komissiya, $ | 0 |
| `COMMISSION_PCT` | komissiya, % (har tomonga) | 0.1 |
| `FRACTIONAL_SHARES` | kasr aksiya (broker qo'llasa) | false |
| `MIN_DOLLAR_VOLUME` | 20 kunlik o'rtacha kunlik savdo hajmi, $ | 20000000 |
| `MAX_COST_RISK_PCT` | xarajat riskning necha foizidan oshsa savdo o'tkazib yuboriladi (0 = o'chiq) | 10 |
| `SLIPPAGE_PCT` | slippage, % (har tomonga; skaner, paper va backtest uchun bitta) | 0.05 |

Bajarilish qoidalari (hammasida bir xil): sotib olish limiti hech qachon limit narxidan qimmat bajarilmaydi,
maqsad (sotish limiti) maqsaddan arzon bajarilmaydi; stop, breakeven va muddat chiqishlari market deb
olinadi (to'liq slippage). Komissiya narxdan alohida hisoblanadi. Stop, breakeven va maqsad signal kunidagi
darajalarda qoladi (Telegram'da ko'rsatilgani); ochilish stopdan past bo'lsa savdo bekor qilinadi.

Kapital va risk foizi workflow'ni qo'lda ishga tushirishda kiritiladi.

## Paper rejim va jurnal

Hozircha skaner standart bo'yicha **PAPER** rejimida ishlaydi: Telegram'dagi ro'yxat savdo tavsiyasi emas,
«📥 Olindi» tugmalari chiqmaydi. Har bir skanerda:

- tanlangan signallar va rad etilganlar (sabablari, ballar, signal kunidagi hisobot sanasi bilan) jurnalga yoziladi;
- avvalgi virtual savdolar yangi kunlik barlar bo'yicha yangilanadi: keyingi ochilish yoki limit narxi, gap,
  avval stop (konservativ), maqsad, 15 kunlik muddat, komissiya va slippage hisobga olinadi;
- bir ticker ochiq yoki kutilayotgan bo'lsa, unga yangi buyurtma berilmaydi; mavjud pozitsiyalar qiymati va riski
  kapital/risk limitidan ayriladi;
- jurnal shifrlangan holda keshda saqlanadi, CSV nusxasi Telegram'ga yuboriladi.

LIVE rejim 4-bosqich (qabul mezoni + kamida 3 oylik paper natija) egasi tomonidan tasdiqlanmaguncha **kodda
qulflangan**: `TRADING_MODE=live` ham PAPER bo'lib qoladi, eski xabarlardagi «Olindi» tugmalari ham portfelga yozmaydi.

### Birinchi ishga tushirish va tiklash
- Holat yoki jurnal fayli yo'qligi hech qachon jim "bo'sh portfel" deb hisoblanmaydi.
- **Birinchi marta** (hech qanday holat va zaxira yo'q): Actions → "Telegram Bot" → Run workflow → `init_state: true`;
  Actions → "10-15 Kunlik Swing Skriner" → Run workflow → `init_journal: true`. Eski ochiq `state.json` keshi bo'lsa,
  bot uni o'zi shifrlaydi (init kerak emas).
- Mazmun o'zgargan har safar shifrlangan zaxira artifact sifatida 90 kun saqlanadi (`bot-state-backup-*`,
  `paper-journal-backup-*`). Kesh yo'qolsa yoki eski nusxaga qaytsa (seq kichik), bot/skaner to'xtaydi va xato beradi.
  Tiklash: Run workflow → `recover_from_backup: true` (bot) yoki `recover_journal: true` (skaner).
- Kalit yo'q, jurnal buzilgan yoki saqlanmasa: yangi signal berilmaydi (0 dona), Telegram'da xato aytiladi, run qizil.
- Diqqat: shu bot tokeni boshqa joyda webhook yoki boshqa bot dasturi bilan ishlatilmasligi kerak.
