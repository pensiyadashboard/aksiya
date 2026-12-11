# V5 sinov versiyasi

Main o‘zgartirilmagan. V5 35/25/15/15/10 ball tizimi tajriba uchun.
- 5 yillik OHLCV, yopilgan sessiya, RSI tuzatildi, support/resistance, OBV, MACD, haftalik trendning kunlik proksisi.
- Fundamental 10 mezon, qamrov >=75%. Bank/REIT mezonlari to‘liq emas; yetishmagan ko‘rsatkich ball olmaydi. Sektor nisbiy bahosi va tarixiy fundamental ma’lumot hali mavjud emas.
- Har bir aksiyaga texnik-only 5 yillik backtest: keyingi ochilish, gap, komissiya, stop-first, kamida 15 savdo. Bu butun V5 tarixiy sinovi emas.
- Yangilik: 7 kunlik sanali sarlavhalar va kalit-so‘z xavf filtri; Gemini mustaqil tahlil manbasi emas. To‘liq maqola va ko‘p manba verifikatsiyasi hali yo‘q.
- Earnings yaqin yoki noma’lum, fundamental qamrov past, yangilik noma’lum, tarixiy dalil zaif bo‘lsa savdo signali bloklanadi. TOP ro‘yxat majburan to‘ldirilmaydi.
- HALAL_REQUIRED=true (standart). HALAL_VERIFIED_JSON GitHub Secret: {"TICKER":{"status":"pass","date":"YYYY-MM-DD","standard":"tanlangan standart","source":"tekshiruv manbasi"}}. Faqat oxirgi 90 kun ichida mustaqil tekshirilgan ma’lumotni kiriting. Tasdiqlanmagan aksiya KUZATUV; bu avtomatik shariat sertifikati emas. Mos emasligi tasdiqlangan aksiya har doim bloklanadi. Secret bo‘lmasa savdo tavsiyasi chiqmasligi normal.
- Mavjud portfel, CSV, Telegram callback va ogohlantirishlar saqlandi. GitHub Actions cache maxfiy moliyaviy ma’lumot uchun xavfsiz saqlash joyi emas. Real portfel uchun private repo yoki maxfiy doimiy ombor kerak.
- Jadval dushanba/chorshanba 23:00 UTC (Toshkent seshanba/payshanba 04:00), AQSH yopilishidan keyin. Bayramlarda takror signal chiqishi mumkin.
- Sinov: python -m unittest test_v5 test_backtest; SCORING=v5 python scanner.py --demo. Demo savdo tavsiyasi bermasligi normal.
- Butun V5 point-in-time backtest, tarixiy indeks tarkibi, sektor ETF taqqoslash, out-of-sample validatsiya, real broker execution va bir necha oylik paper trading hali tasdiqlanmagan. V5 ni real savdo uchun tayyor deb qabul qilmang.
