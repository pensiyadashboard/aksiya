# V5 sinov versiyasi

V5 main branch'da standart ball tizimi (SCORING=v5). 35/25/15/15/10 ball tizimi hali tajriba bosqichida.
- 5 yillik OHLCV, yopilgan sessiya, RSI tuzatildi, support/resistance, OBV, MACD, haftalik trendning kunlik proksisi.
- Fundamental 10 mezon, qamrov >=75%. Bank/REIT mezonlari to‘liq emas; yetishmagan ko‘rsatkich ball olmaydi. Sektor nisbiy bahosi va tarixiy fundamental ma’lumot hali mavjud emas.
- Har bir aksiyaga texnik-only 5 yillik backtest: keyingi ochilish, gap, komissiya, stop-first, kamida 15 savdo. Bu butun V5 tarixiy sinovi emas.
- Yangilik: 7 kunlik sanali sarlavhalar va kalit-so‘z xavf filtri; Gemini mustaqil tahlil manbasi emas. To‘liq maqola va ko‘p manba verifikatsiyasi hali yo‘q.
- Earnings yaqin yoki noma’lum, fundamental qamrov past, yangilik noma’lum, tarixiy dalil zaif bo‘lsa savdo signali bloklanadi. TOP ro‘yxat majburan to‘ldirilmaydi.
- HALAL_REQUIRED hozir false (shariat filtri vaqtincha o‘chirilgan; workflow va scanner.py standarti). Yoqilganda: HALAL_VERIFIED_JSON GitHub Secret: {"TICKER":{"status":"pass","date":"YYYY-MM-DD","standard":"tanlangan standart","source":"tekshiruv manbasi"}}. Faqat oxirgi 90 kun ichida mustaqil tekshirilgan ma’lumotni kiriting. Tasdiqlanmagan aksiya KUZATUV; bu avtomatik shariat sertifikati emas. Mos emasligi tasdiqlangan aksiya har doim bloklanadi. Secret bo‘lmasa savdo tavsiyasi chiqmasligi normal.
- Mavjud portfel, CSV, Telegram callback va ogohlantirishlar saqlandi. Portfel va paper jurnal Actions keshida AES-256-GCM bilan shifrlangan (STATE_KEY secret). Kesh baribir doimiy ombor emas: uzoq muddat uchun private doimiy ombor tavsiya etiladi.
- Jadval dushanba/chorshanba 23:00 UTC (Toshkent seshanba/payshanba 04:00), AQSH yopilishidan keyin. Bayramlarda takror signal chiqishi mumkin.
- Sinov: pip install -r requirements-dev.txt; python -m pytest -v (barcha test fayllari, unittest ham). Smoke: SCORING=v5 python scanner.py --demo. Demo savdo tavsiyasi bermasligi normal.
- Butun V5 point-in-time backtest, tarixiy indeks tarkibi, sektor ETF taqqoslash, out-of-sample validatsiya, real broker execution va bir necha oylik paper trading hali tasdiqlanmagan. V5 ni real savdo uchun tayyor deb qabul qilmang.
