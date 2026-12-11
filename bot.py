#!/usr/bin/env python3
"""
Faqat CHIQUVCHI Telegram ogohlantirishlari (GitHub Actions uchun).
=================================================================
Shu bot tokenining kiruvchi yangilanishlarini boshqa xizmat (webhook) qabul qiladi,
shuning uchun bu skript Telegram'dan HECH NARSA O'QIMAYDI va webhookka tegmaydi:
getUpdates, setWebhook, deleteWebhook chaqiruvlari kod darajasida taqiqlangan
(Telegram.call). Tugma va buyruqlar qabul qilinmaydi.

Ishi: shifrlangan holatda (bot_state/state.enc, AES-256-GCM, kalit STATE_KEY) kuzatilayotgan
ochiq pozitsiyalar bo'lsa, 5 daqiqalik yopilgan shamlar bo'yicha Stopni nolga surish,
Maqsad yoki Stop-Loss darajasiga yetganda bir martalik ogohlantirish yuboradi
(sendMessage). Ogohlantirish belgisi faqat yetkazilgandan keyin yoziladi.

Holat yo'q va init so'ralmagan, zaxira ham yo'q bo'lsa: kuzatiladigan narsa yo'q, holat
YARATILMAYDI (run yashil). Zaxira bor-u holat yo'q, buzilgan yoki eski nusxa bo'lsa: fail-closed.
Kiruvchi qayta ishlash funksiyalari (handle_*) faqat kelajakda alohida bot tokeni uchun saqlangan
va hozir chaqirilmaydi.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import requests

import paper_journal as pj
import state_store
import tg_send

STATE_PATH = os.getenv("BOT_STATE_ENC_PATH", "bot_state/state.enc")
LEGACY_STATE_PATH = os.getenv("BOT_STATE_PATH", "bot_state/state.json")
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
}

# Bu token boshqa xizmatning webhooki bilan ishlaydi: kiruvchi yangilanishlar o'qilmaydi.
INBOUND_ENABLED = False
FORBIDDEN_METHODS = {"setWebhook", "deleteWebhook"}  # hech qachon
INBOUND_METHODS = {"getUpdates", "answerCallbackQuery", "editMessageReplyMarkup"}

HELP_TEXT = (
    "<b>🤖 Bot buyruqlari</b>\n"
    "/portfel — ochiq savdolar va joriy narxlar\n"
    "/sotildi TICKER — savdoni yopish (masalan: /sotildi NVDA)\n"
    "/narx TICKER NARX — haqiqiy kirish narxini yozish (masalan: /narx NVDA 182.40)\n"
    "/yordam — shu ro'yxat\n\n"
    "<i>Bot real vaqtda ishlamaydi: GitHub Actions jadvali bilan taxminan har 10 daqiqada "
    "ishga tushadi, lekin GitHub bu vaqtni KAFOLATLAMAYDI — javob 10–30 daqiqa, ba'zan undan "
    "ham ko'proq kechikishi mumkin. Narx ogohlantirishlari ham shunday kechikadi va broker "
    "ijrosi emas. Tezkor qaror uchun brokeringizdagi stop/limit buyruqlariga tayaning.</i>"
)


# --------------------------------------------------------------------------- #
# Holat (state)
# --------------------------------------------------------------------------- #
def empty_state() -> Dict:
    return {"offset": 0, "positions": {}, "closed": []}


def load_state(key: bytes, path: Optional[str] = None, legacy_path: Optional[str] = None,
               init: Optional[bool] = None, min_seq: Optional[int] = None) -> Dict:
    """Shifrlangan holatni o'qiydi. Eski ochiq faylni tasdiqlangan holda migratsiya qiladi.

    Fayl yo'q bo'lsa jim bo'sh holat qaytarilmaydi: aniq init (BOT_STATE_INIT=true) yoki
    zaxiradan tiklash kerak. Holat sxemadan o'tmasa yoki eski nusxaga qaytgan bo'lsa StateError.
    """
    path = path or STATE_PATH
    legacy_path = legacy_path or LEGACY_STATE_PATH
    if init is None:
        init = os.getenv("BOT_STATE_INIT", "").strip().lower() == "true"
    if min_seq is None:
        min_seq = state_store.min_seq_from_env("BOT_STATE_MIN_SEQ")

    def validate_legacy(d: Dict) -> None:
        base = empty_state()
        base.update(d)
        pj.validate_bot_state({k: v for k, v in base.items() if k != "updated_at"})

    if state_store.migrate_plaintext(legacy_path, path, key, "bot", validate=validate_legacy):
        print("Eski ochiq holat shifrlandi, tekshirildi va o'chirildi.")
    data = state_store.load_or_init(path, key, "bot", init=init, min_seq=min_seq, empty=empty_state())
    base = empty_state()
    base.update(data)
    pj.validate_bot_state(base)
    return base


def save_state(state: Dict, key: bytes, path: Optional[str] = None) -> Dict:
    pj.validate_bot_state(state)
    path = path or STATE_PATH
    res = state_store.write(path, state, key, "bot")
    state["seq"] = res["seq"]
    with open(path + ".seq", "w", encoding="utf-8") as f:
        f.write(str(res["seq"]))
    return res


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# --------------------------------------------------------------------------- #
# Telegram API
# --------------------------------------------------------------------------- #
class Telegram:
    def __init__(self, token: str):
        self.base = f"https://api.telegram.org/bot{token}"

    def call(self, method: str, **params) -> Optional[Dict]:
        if method in FORBIDDEN_METHODS or (method in INBOUND_METHODS and not INBOUND_ENABLED):
            # Mavjud webhook/xizmatni buzmaslik uchun: so'rov umuman yuborilmaydi.
            print(f"Telegram {method} chaqiruvi taqiqlangan (faqat chiquvchi rejim).")
            return None
        try:
            resp = requests.post(f"{self.base}/{method}", json=params, timeout=30)
            data = resp.json()
        except (requests.RequestException, ValueError) as e:
            print(f"Telegram {method} xatosi: {tg_send.redact(str(e))}")
            return None
        if not data.get("ok"):
            print(f"Telegram {method} javobi: {data.get('description')}")
            return None
        return data.get("result")

    def send(self, chat_id, text: str, reply_markup: Optional[Dict] = None) -> bool:
        """True faqat Telegram xabarni qabul qilganini tasdiqlasa."""
        params = {"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
        if reply_markup:
            params["reply_markup"] = reply_markup
        return self.call("sendMessage", **params) is not None


def allowed_chat_ids() -> set:
    raw = ",".join([os.getenv("TELEGRAM_CHAT_ID", ""), os.getenv("ALLOWED_CHAT_IDS", "")])
    return {c.strip() for c in raw.split(",") if c.strip()}


def is_allowed(chat_id, user_id, allowed: set) -> bool:
    if not allowed:
        return False
    return str(chat_id) in allowed or str(user_id) in allowed


# --------------------------------------------------------------------------- #
# Savdolar bilan ishlash
# --------------------------------------------------------------------------- #
def parse_buy_callback(data: str) -> Optional[Dict]:
    """scanner.py dagi format: buy:TICKER:entry:stop:target:shares"""
    parts = data.split(":")
    if len(parts) != 6 or parts[0] != "buy":
        return None
    try:
        entry, stop, target, shares = float(parts[2]), float(parts[3]), float(parts[4]), int(parts[5])
        if not all(math.isfinite(x) for x in (entry, stop, target)) or not 0 < stop < entry < target or shares <= 0:
            return None
        return {
            "ticker": parts[1].upper(),
            "entry": float(parts[2]),
            "stop": float(parts[3]),
            "target": float(parts[4]),
            "shares": int(parts[5]),
        }
    except ValueError:
        return None


def breakeven_of(pos: Dict) -> float:
    # scanner.py: stop = close - 1.5*ATR, breakeven = close + 1.5*ATR => +1R
    return round(pos["entry"] + (pos["entry"] - pos["stop"]), 2)


def add_position(state: Dict, info: Dict, chat_id) -> str:
    t = info["ticker"]
    if t in state["positions"]:
        return f"ℹ️ <b>{html.escape(t)}</b> allaqachon portfelda bor."
    pos = dict(info)
    pos["breakeven"] = breakeven_of(pos)
    pos["opened_at"] = now_iso()
    pos["chat_id"] = chat_id
    pos["alerts"] = []
    pos["opened_ts"] = int(time.time())
    state["positions"][t] = pos
    return (
        f"✅ <b>{html.escape(t)}</b> savdosi portfelga yozildi\n"
        f"📍 Kirish: <b>${pos['entry']:.2f}</b> · 📦 {pos['shares']} dona\n"
        f"🛡 Stopni nolga surish: ${pos['breakeven']:.2f}\n"
        f"🎯 Maqsad: ${pos['target']:.2f} · 🛑 Stop: ${pos['stop']:.2f}\n"
        f"<i>Narx shu darajalarga yetsa xabar beraman. Kirish narxingiz boshqacha bo'lsa: "
        f"/narx {html.escape(t)} NARX</i>"
    )


def close_position(state: Dict, ticker: str, price: Optional[float]) -> str:
    t = ticker.upper()
    pos = state["positions"].pop(t, None)
    if pos is None:
        return f"ℹ️ <b>{html.escape(t)}</b> portfelda topilmadi."
    pos["closed_at"] = now_iso()
    pnl_line = ""
    if price:
        pos["exit"] = price
        pnl = (price - pos["entry"]) * pos["shares"]
        pct = (price / pos["entry"] - 1) * 100 if pos["entry"] else 0.0
        pos["pnl"] = round(pnl, 2)
        pnl_line = f"\nTaxminiy natija: <b>{pnl:+,.2f}$</b> ({pct:+.1f}%, narx ${price:.2f})"
    state["closed"] = (state.get("closed") or [])[-49:] + [pos]
    return f"📤 <b>{html.escape(t)}</b> savdosi yopildi.{pnl_line}"


def sell_keyboard(ticker: str) -> Dict:
    return {"inline_keyboard": [[{"text": f"📤 {ticker} sotildi", "callback_data": f"sell:{ticker}"}]]}


def mark_button_done(tg: Telegram, message: Dict, callback_data: str, ticker: str) -> None:
    """Bosilgan tugma matnini «✅ TICKER olindi» ga almashtiradi."""
    markup = message.get("reply_markup") or {}
    rows = markup.get("inline_keyboard")
    if not rows:
        return
    changed = False
    for row in rows:
        for btn in row:
            if btn.get("callback_data") == callback_data:
                btn["text"] = f"✅ {ticker} olindi"
                btn["callback_data"] = f"done:{ticker}"
                changed = True
    if changed:
        tg.call(
            "editMessageReplyMarkup",
            chat_id=message["chat"]["id"],
            message_id=message["message_id"],
            reply_markup={"inline_keyboard": rows},
        )


# --------------------------------------------------------------------------- #
# Narxlar
# --------------------------------------------------------------------------- #
def fetch_prices(tickers: List[str]) -> Dict[str, float]:
    prices: Dict[str, float] = {}
    for t in tickers:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t}"
        try:
            resp = requests.get(url, params={"range": "1d", "interval": "5m"}, headers=HTTP_HEADERS, timeout=15)
            meta = resp.json()["chart"]["result"][0]["meta"]
            price = meta.get("regularMarketPrice")
            if price:
                prices[t] = float(price)
        except Exception as e:  # noqa: BLE001 - narx olinmasa shunchaki o'tkazib yuboramiz
            print(f"{t} narxini olib bo'lmadi: {e}")
    return prices


BAR_SECONDS = 300
ALERT_NOTE = ("\n<i>⚠️ Bu 5 daqiqalik yopilgan sham asosidagi ogohlantirish (kechikishi mumkin), broker ijrosi emas. "
              "Bot faqat xabar yuboradi, buyruq va tugmalarni qabul qilmaydi.</i>")


def opened_epoch(pos: Dict) -> int:
    """Pozitsiya ochilgan vaqt (epoch). Eski yozuvlarda opened_at matnidan olinadi."""
    if isinstance(pos.get("opened_ts"), int):
        return pos["opened_ts"]
    try:
        dt = datetime.strptime(str(pos.get("opened_at")), "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (TypeError, ValueError):
        return 0


def fetch_bars(ticker: str, since_ts: int, get=None) -> Optional[List[tuple]]:
    """since_ts dan keyingi 5 daqiqalik OHLC shamlar: [(ts, open, high, low, close)], xatoda None."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    try:
        resp = (get or requests.get)(
            url, params={"range": "5d", "interval": "5m"}, headers=HTTP_HEADERS, timeout=15
        )
        res = resp.json()["chart"]["result"][0]
        ts = res.get("timestamp") or []
        q = res["indicators"]["quote"][0]
        bars = []
        for i, t in enumerate(ts):
            o, h, lo, c = (q.get(k, [None] * len(ts))[i] for k in ("open", "high", "low", "close"))
            if None in (o, h, lo, c) or int(t) <= since_ts:
                continue
            vals = tuple(float(x) for x in (o, h, lo, c))
            if all(math.isfinite(v) for v in vals):
                bars.append((int(t),) + vals)
        bars.sort()
        return bars
    except Exception as e:  # noqa: BLE001
        print(f"{ticker} shamlarini olib bo'lmadi: {type(e).__name__}")
        return None


def check_alerts(state: Dict, bars_by_ticker: Dict[str, List[tuple]], now: Optional[int] = None) -> List[Dict]:
    """Yuborilishi kerak bo'lgan ogohlantirishlar. Holatni O'ZGARTIRMAYDI:
    alert belgisi va kursor faqat muvaffaqiyatli yetkazilgandan keyin commit_alerts orqali yoziladi.
    Bitta shamda ham stop, ham maqsad bo'lsa — konservativ: stop."""
    now = int(time.time()) if now is None else now
    out = []
    for t, pos in state["positions"].items():
        bars = bars_by_ticker.get(t)
        if bars is None:
            continue
        done = set(pos.get("alerts") or [])
        start = max(int(pos.get("last_bar_ts") or 0), opened_epoch(pos))
        cursor = int(pos.get("last_bar_ts") or 0)
        safe = html.escape(t)
        found = []
        for ts, _o, high, low, _c in bars:
            if ts <= start:
                continue
            if ts + BAR_SECONDS > now:
                # Yopilmagan sham: high/low hali o'zgarishi mumkin — signal ham, kursor ham yo'q.
                break
            cursor = max(cursor, ts)
            if "stop" in done:
                continue  # stop yuborilgan: boshqa ogohlantirish yo'q, kursor yopilgan shamlar bo'ylab suriladi
            hit_stop = low <= pos["stop"]
            hit_target = high >= pos["target"]
            when = datetime.fromtimestamp(ts, timezone.utc).strftime("%m-%d %H:%M UTC")
            if hit_stop:
                note = " (shu shamda maqsad ham bor edi — konservativ: stop deb olindi)" if hit_target else ""
                found.append(("stop", f"🛑 <b>{safe}</b> Stop-Loss darajasiga tushdi: past ${low:.2f} (stop ${pos['stop']:.2f}), sham {when}{note}."))
                done.add("stop")
                break
            if hit_target and "target" not in done:
                found.append(("target", f"🎯 <b>{safe}</b> Maqsad narxiga yetdi: yuqori ${high:.2f} (maqsad ${pos['target']:.2f}), sham {when}. Foydani olishni o'ylab ko'ring."))
                done.add("target")
                done.add("breakeven")
            elif high >= pos["breakeven"] and "breakeven" not in done:
                found.append(("breakeven", f"🛡 <b>{safe}</b> ${high:.2f} ga yetdi (sham {when}). Stop-Loss ni kirish narxiga (${pos['entry']:.2f}) ko'taring."))
                done.add("breakeven")
        out.append({"ticker": t, "chat_id": pos["chat_id"], "cursor": cursor,
                    "alerts": [(lvl, text + ALERT_NOTE) for lvl, text in found]})
    return out


def deliver_alerts(tg, state: Dict, pending: List[Dict]) -> int:
    """Yuboradi; belgini faqat yetkazilgandan keyin qo'yadi. Biror xabar yetmasa, kursor surilmaydi
    (keyingi ishga tushishda qayta uriniladi). Yuborilganlar soni."""
    sent = 0
    for item in pending:
        pos = state["positions"].get(item["ticker"])
        if pos is None:
            continue
        all_ok = True
        for lvl, text in item["alerts"]:
            if tg.send(item["chat_id"], text):
                alerts = pos.setdefault("alerts", [])
                if lvl not in alerts:
                    alerts.append(lvl)
                if lvl == "target" and "breakeven" not in alerts:
                    alerts.append("breakeven")
                sent += 1
            else:
                all_ok = False
                break
        if all_ok:
            pos["last_bar_ts"] = item["cursor"]
    return sent


def portfolio_text(state: Dict, prices: Dict[str, float]) -> str:
    if not state["positions"]:
        return "📭 Portfel bo'sh. Hisobotdagi «📥 Olindi» tugmasini bosib savdo qo'shing."
    lines = ["<b>💼 Ochiq savdolar</b>"]
    total = 0.0
    for t, pos in sorted(state["positions"].items()):
        p = prices.get(t)
        if p is not None:
            pnl = (p - pos["entry"]) * pos["shares"]
            total += pnl
            pct = (p / pos["entry"] - 1) * 100 if pos["entry"] else 0.0
            now_s = f"hozir ${p:.2f} → <b>{pnl:+,.0f}$</b> ({pct:+.1f}%)"
        else:
            now_s = "narx noma'lum"
        lines.append(
            f"• <b>{html.escape(t)}</b> {pos['shares']} dona @ ${pos['entry']:.2f} · {now_s}\n"
            f"   🛑 ${pos['stop']:.2f} · 🛡 ${pos['breakeven']:.2f} · 🎯 ${pos['target']:.2f}"
        )
    lines.append(f"\nJami ochiq natija: <b>{total:+,.0f}$</b>")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Yangilanishlarni qayta ishlash
# --------------------------------------------------------------------------- #
def delay_prefix(msg_date, now: Optional[float] = None, threshold_min: int = 2) -> str:
    """Buyruq yozilgan vaqtdan beri o'tgan daqiqalar sezilarli bo'lsa, ochiq aytamiz."""
    try:
        sent = int(msg_date)
    except (TypeError, ValueError):
        return ""
    now = time.time() if now is None else now
    minutes = int((now - sent) // 60)
    if minutes < threshold_min:
        return ""
    return f"⏱ <i>Buyruqingiz {minutes} daqiqa kechikib bajarildi (bot real vaqtda ishlamaydi).</i>\n"


def handle_callback(tg: Telegram, state: Dict, cq: Dict, allowed: set) -> None:
    data = cq.get("data") or ""
    msg = cq.get("message") or {}
    chat_id = (msg.get("chat") or {}).get("id") or (cq.get("from") or {}).get("id")
    user_id = (cq.get("from") or {}).get("id")
    # Kechikkan javoblarda Telegram "query is too old" deydi — bu normal.
    tg.call("answerCallbackQuery", callback_query_id=cq.get("id"),
            text="Qabul qilindi. Bot real vaqtda emas: javob kechikishi mumkin.")

    if not is_allowed(chat_id, user_id, allowed):
        print(f"Ruxsatsiz foydalanuvchi: chat={tg_send.mask_chat(chat_id)} user={tg_send.mask_chat(user_id)}")
        return

    if data.startswith("buy:"):
        if not pj.LIVE_ENABLED:
            # PAPER qulfi: eski xabarlardagi «Olindi» tugmalari ham portfelga yozmaydi.
            tg.send(chat_id, "📝 Bot hozir PAPER rejimda: «Olindi» tugmasi o'chirilgan, portfelga hech narsa yozilmadi.")
            return
        info = parse_buy_callback(data)
        if not info:
            return
        text = add_position(state, info, chat_id)
        tg.send(chat_id, text, sell_keyboard(info["ticker"]))
        if msg:
            mark_button_done(tg, msg, data, info["ticker"])
    elif data.startswith("sell:"):
        ticker = data.split(":", 1)[1]
        price = fetch_prices([ticker]).get(ticker.upper())
        tg.send(chat_id, close_position(state, ticker, price))


def handle_message(tg: Telegram, state: Dict, m: Dict, allowed: set) -> None:
    text = (m.get("text") or "").strip()
    if not text.startswith("/"):
        return
    chat_id = m["chat"]["id"]
    user_id = (m.get("from") or {}).get("id")
    if not is_allowed(chat_id, user_id, allowed):
        print(f"Ruxsatsiz foydalanuvchi: chat={tg_send.mask_chat(chat_id)} user={tg_send.mask_chat(user_id)}")
        return

    prefix = delay_prefix(m.get("date"))

    def reply(text: str, markup: Optional[Dict] = None) -> bool:
        return tg.send(chat_id, prefix + text, markup)

    parts = text.split()
    cmd = parts[0].split("@")[0].lower()
    args = parts[1:]

    if cmd in ("/start", "/yordam", "/help"):
        reply(HELP_TEXT)
    elif cmd in ("/portfel", "/portfolio"):
        prices = fetch_prices(list(state["positions"]))
        reply(portfolio_text(state, prices))
    elif cmd == "/sotildi":
        if not args:
            reply("Foydalanish: /sotildi TICKER (masalan: /sotildi NVDA)")
            return
        ticker = args[0].upper()
        price = None
        if len(args) > 1:
            try:
                price = float(args[1].replace(",", "."))
            except ValueError:
                price = None
        if price is None:
            price = fetch_prices([ticker]).get(ticker)
        reply(close_position(state, ticker, price))
    elif cmd == "/narx":
        if len(args) < 2:
            reply("Foydalanish: /narx TICKER NARX (masalan: /narx NVDA 182.40)")
            return
        ticker = args[0].upper()
        pos = state["positions"].get(ticker)
        if pos is None:
            reply(f"ℹ️ <b>{html.escape(ticker)}</b> portfelda topilmadi.")
            return
        try:
            new_entry = float(args[1].replace(",", "."))
        except ValueError:
            reply("Narx noto'g'ri. Masalan: /narx NVDA 182.40")
            return
        if not math.isfinite(new_entry) or new_entry <= 0 or new_entry <= pos["entry"] - pos["stop"]:
            reply("Narx noto‘g‘ri.")
            return
        risk = pos["entry"] - pos["stop"]
        reward = pos["target"] - pos["entry"]
        pos["entry"] = new_entry
        pos["stop"] = round(new_entry - risk, 2)
        pos["target"] = round(new_entry + reward, 2)
        pos["breakeven"] = breakeven_of(pos)
        pos["alerts"] = []
        pos["opened_ts"] = int(time.time())
        pos["last_bar_ts"] = 0
        reply(
            f"✏️ <b>{html.escape(ticker)}</b> kirish narxi ${new_entry:.2f} ga o'zgartirildi.\n"
            f"🛑 Stop ${pos['stop']:.2f} · 🛡 ${pos['breakeven']:.2f} · 🎯 ${pos['target']:.2f}",
        )


def process_updates(tg: Telegram, state: Dict, updates: List[Dict], allowed: set) -> None:
    for upd in updates:
        state["offset"] = max(state.get("offset", 0), upd["update_id"] + 1)
        try:
            if "callback_query" in upd:
                handle_callback(tg, state, upd["callback_query"], allowed)
            elif "message" in upd:
                handle_message(tg, state, upd["message"], allowed)
        except Exception as e:  # noqa: BLE001 - bitta xato butun navbatni to'xtatmasin
            print(f"Yangilanish {upd.get('update_id')} xatosi: {tg_send.redact(str(e))}")


def state_exists(path: Optional[str] = None, legacy_path: Optional[str] = None) -> bool:
    return os.path.exists(path or STATE_PATH) or os.path.exists(legacy_path or LEGACY_STATE_PATH)


def run(no_prices: bool = False) -> int:
    """Faqat chiquvchi: getUpdates yo'q. 0 = ok/kuzatiladigan narsa yo'q, 1 = token yo'q, 2 = holat xatosi."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN kiritilmagan.")
        return 1
    try:
        key = state_store.load_key()
        init = os.getenv("BOT_STATE_INIT", "").strip().lower() == "true"
        min_seq = state_store.min_seq_from_env("BOT_STATE_MIN_SEQ")
        if not state_exists() and not init and min_seq == 0:
            # Holat hech qachon yaratilmagan: bu xato emas, lekin bo'sh holat jimgina YARATILMAYDI.
            print("Bot holati yo'q (init qilinmagan, zaxira yo'q): kuzatiladigan pozitsiya yo'q, "
                  "ogohlantirish yuborilmaydi, holat yaratilmadi.")
            return 0
        state = load_state(key, init=init, min_seq=min_seq)
    except state_store.StateError as e:
        print(f"XATO: portfel holatini ochib bo'lmadi: {e}. Bot to'xtadi, holat o'zgartirilmadi.")
        return 2
    tg = Telegram(token)
    print("Rejim: faqat chiquvchi (Telegram yangilanishlari o'qilmaydi, webhookka tegilmaydi)")

    if state["positions"] and not no_prices:
        bars = {}
        for t, pos in state["positions"].items():
            b = fetch_bars(t, max(int(pos.get("last_bar_ts") or 0), opened_epoch(pos)))
            if b is not None:
                bars[t] = b
            else:
                print(f"{t}: shamlar olinmadi, keyingi ishga tushishda qayta uriniladi")
        n = deliver_alerts(tg, state, check_alerts(state, bars))
        print(f"Narx ogohlantirishlari yuborildi: {n}")

    try:
        save_state(state, key)
    except state_store.StateError as e:
        print(f"XATO: holatni saqlab bo'lmadi: {e}. Eski holat o'zgarmadi.")
        return 2
    print(f"Kuzatilayotgan pozitsiyalar: {len(state['positions'])}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Faqat chiquvchi Telegram narx ogohlantirishlari")
    parser.add_argument("--no-prices", action="store_true", help="Narxlarni tekshirmaslik")
    args = parser.parse_args()
    sys.exit(run(no_prices=args.no_prices))


if __name__ == "__main__":
    main()
