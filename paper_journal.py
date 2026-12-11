"""
Paper-trading jurnali va portfel nazorati.
==========================================
Bot hozircha faqat PAPER rejimida ishlaydi: signallar haqiqiy savdo tavsiyasi emas,
ular virtual hisobda kuzatiladi va natijasi jurnalga yoziladi.

Jurnal har skanerda:
1. Avvalgi kutilayotgan/ochiq virtual savdolarni yangi kunlik barlar bo'yicha yangilaydi
   (keyingi bajariladigan narx, gap, stop birinchi, komissiya va slippage bilan).
2. Yangi signallarni (tanlanganlar) va rad etilganlarni sabablari bilan yozadi.
3. Bir kunda bir ticker faqat bir marta yoziladi (qayta ishga tushirishda takrorlanmaydi).

Portfel nazorati (fail-closed):
- Mavjud ochiq va kutilayotgan pozitsiyalar qiymati va riski kapital/risk limitidan ayriladi.
- Portfelda yoki kutilayotgan ro'yxatda bor ticker uchun yangi buyurtma berilmaydi.
- LIVE rejim faqat bot holati mavjud, o'qiladigan va yangi bo'lsa ishlaydi. Aks holda PAPER.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

LIMIT_VALID_DAYS = 3
MAX_HOLD_DAYS = 15
COMMISSION_PCT = float(os.getenv("PAPER_COMMISSION_PCT", "0.1")) / 100.0
SLIPPAGE_PCT = float(os.getenv("PAPER_SLIPPAGE_PCT", "0.05")) / 100.0
JOURNAL_LIMIT = 5000  # eng eski yopilgan/rad etilgan yozuvlar shundan keyin tashlanadi

ACTIVE = ("pending", "open")


# --------------------------------------------------------------------------- #
# Rejim va portfel
# --------------------------------------------------------------------------- #
@dataclass
class Exposure:
    value: float = 0.0
    risk: float = 0.0
    tickers: Set[str] = field(default_factory=set)
    source: str = "yo'q"


def resolve_mode(requested: str, bot_state_ok: bool, reason: str) -> Tuple[str, str]:
    """(rejim, izoh). LIVE faqat bot holati ishonchli bo'lsa."""
    req = (requested or "paper").strip().lower()
    if req != "live":
        return "paper", "PAPER rejim (standart)"
    if not bot_state_ok:
        return "paper", f"LIVE so'ralgan, lekin portfel holati ishonchsiz ({reason}) — PAPER rejimga o'tildi"
    return "live", "LIVE rejim"


def exposure_from_positions(positions: Dict[str, Dict]) -> Exposure:
    """bot.py holatidagi ochiq pozitsiyalar (haqiqiy portfel)."""
    ex = Exposure(source="bot holati")
    for t, pos in (positions or {}).items():
        try:
            shares = float(pos["shares"])
            entry = float(pos["entry"])
            stop = float(pos["stop"])
        except (KeyError, TypeError, ValueError):
            # Noma'lum pozitsiya: xavfsiz tomonga — ticker band, qiymat noma'lum.
            ex.tickers.add(str(t).upper())
            continue
        ex.tickers.add(str(t).upper())
        ex.value += shares * entry
        ex.risk += shares * max(entry - stop, 0.0)
    return ex


def exposure_from_journal(journal: Dict) -> Exposure:
    """Virtual portfel: ochiq va kutilayotgan paper savdolar."""
    ex = Exposure(source="paper jurnal")
    for e in journal.get("entries", []):
        if e.get("status") not in ACTIVE:
            continue
        price = e.get("fill") or e["entry"]
        stop = e.get("active_stop") or e["stop"]
        ex.tickers.add(e["ticker"])
        ex.value += e["shares"] * price
        ex.risk += e["shares"] * max(price - stop, 0.0)
    return ex


def bot_state_status(data: Optional[Dict], error: Optional[str], max_age_h: float, age_h: Optional[float]) -> Tuple[bool, str]:
    if error:
        return False, error
    if data is None:
        return False, "bot holati topilmadi"
    if age_h is None:
        return False, "holat vaqti noma'lum"
    if age_h > max_age_h:
        return False, f"holat eskirgan ({age_h:.1f} soat)"
    if not isinstance(data.get("positions"), dict):
        return False, "positions maydoni yo'q"
    return True, "holat yangi"


# --------------------------------------------------------------------------- #
# Jurnal
# --------------------------------------------------------------------------- #
def empty_journal() -> Dict:
    return {"version": 1, "entries": []}


def _key(e: Dict) -> Tuple[str, str]:
    return e["signal_date"], e["ticker"]


def record_scan(
    journal: Dict,
    signal_date: str,
    mode: str,
    market: str,
    selected: Iterable,
    evaluated: Iterable,
    scoring: str,
) -> Dict[str, int]:
    """Signallar va rad etilganlarni jurnalga yozadi. Hisob qaytaradi."""
    entries = journal.setdefault("entries", [])
    seen = {_key(e) for e in entries}
    active = {e["ticker"] for e in entries if e.get("status") in ACTIVE}
    sel = list(selected)
    sel_ids = {id(r) for r in sel}
    counts = {"signal": 0, "rejected": 0, "duplicate": 0, "skipped": 0}

    def base(r, status: str, reason: str) -> Dict:
        entry = float(r.entry_price or r.close)
        return {
            "signal_date": signal_date,
            "ticker": r.ticker,
            "status": status,
            "mode": mode,
            "scoring": scoring,
            "market": market,
            "sector": r.sector,
            "order": "market" if entry >= float(r.close) - 1e-9 else "limit",
            "close": float(r.close),
            "entry": round(entry, 4),
            "stop": float(r.stop_loss),
            "breakeven": float(r.breakeven_price),
            "target": float(r.take_profit),
            "shares": int(r.shares),
            "total_score": r.total_score,
            "tech_score": r.tech_score,
            "fund_score": r.fund_score,
            "history_score": getattr(r, "history_score", 0.0),
            "news_score": getattr(r, "news_score", 0.0),
            "market_score": getattr(r, "market_score", 0.0),
            "coverage": getattr(r, "coverage", 0.0),
            "earnings_as_known": r.earnings_15d,
            "earnings_known": bool(r.earnings_known),
            "signal": r.signal,
            "reason": reason,
        }

    for r in sel:
        if (signal_date, r.ticker) in seen:
            counts["skipped"] += 1
            continue
        if r.ticker in active:
            entries.append(base(r, "duplicate", "ticker allaqachon ochiq yoki kutilmoqda"))
            counts["duplicate"] += 1
        elif r.shares <= 0:
            entries.append(base(r, "rejected", r.size_note or "hajm 0 (portfel/risk limiti)"))
            counts["rejected"] += 1
        else:
            entries.append(base(r, "pending", ""))
            active.add(r.ticker)
            counts["signal"] += 1
        seen.add((signal_date, r.ticker))
    for r in evaluated:
        if id(r) in sel_ids or (signal_date, r.ticker) in seen:
            continue
        reason = getattr(r, "decision_reason", "") or f"tanlanmadi ({r.signal})"
        entries.append(base(r, "rejected", reason))
        seen.add((signal_date, r.ticker))
        counts["rejected"] += 1
    _trim(journal)
    return counts


def _trim(journal: Dict) -> None:
    entries = journal["entries"]
    if len(entries) <= JOURNAL_LIMIT:
        return
    keep_active = [e for e in entries if e.get("status") in ACTIVE]
    rest = [e for e in entries if e.get("status") not in ACTIVE]
    journal["entries"] = rest[-(JOURNAL_LIMIT - len(keep_active)):] + keep_active


def _close(e: Dict, price: float, date, reason: str) -> None:
    exit_px = price * (1 - SLIPPAGE_PCT)
    fill = e["fill"]
    fees = (fill + exit_px) * COMMISSION_PCT
    risk_ps = max(fill - e["stop"], 0.01)
    e.update(
        status="closed",
        exit=round(exit_px, 4),
        exit_date=str(pd.Timestamp(date).date()),
        exit_reason=reason,
        r_multiple=round((exit_px - fill - fees) / risk_ps, 3),
        pnl=round((exit_px - fill - fees) * e["shares"], 2),
    )


def update_outcomes(journal: Dict, price_map: Dict[str, pd.DataFrame]) -> int:
    """Kutilayotgan va ochiq virtual savdolarni yangi barlar bo'yicha yangilaydi.

    Faqat signal kunidan keyingi barlar ishlatiladi. O'zgargan yozuvlar sonini qaytaradi.
    """
    changed = 0
    for e in journal.get("entries", []):
        if e.get("status") not in ACTIVE:
            continue
        df = price_map.get(e["ticker"])
        if df is None or df.empty:
            # Kutilayotgan buyurtma uchun 2 haftadan beri narx yo'q bo'lsa, abadiy band qilib turmasin.
            if e["status"] == "pending" and (pd.Timestamp.now() - pd.Timestamp(e["signal_date"])).days > 14:
                e.update(status="expired", exit_reason="narx ma'lumoti yo'q")
                changed += 1
            continue
        last_seen = pd.Timestamp(e.get("last_bar") or e["signal_date"])
        bars = df[df.index.normalize() > last_seen.normalize()]
        if bars.empty:
            continue
        before = e.get("last_bar")
        for dt, row in bars.iterrows():
            o, h, l, c = (float(row[k]) for k in ("Open", "High", "Low", "Close"))
            if any(math.isnan(x) for x in (o, h, l, c)):
                continue
            e["last_bar"] = str(pd.Timestamp(dt).date())
            if e["status"] == "pending":
                e["bars_waited"] = e.get("bars_waited", 0) + 1
                if e["order"] == "market":
                    fill = o
                elif l <= e["entry"]:
                    fill = min(o, e["entry"])
                else:
                    if e["bars_waited"] >= LIMIT_VALID_DAYS:
                        e.update(status="expired", exit_reason="limit bajarilmadi")
                        break
                    continue
                fill *= 1 + SLIPPAGE_PCT
                if fill <= e["stop"]:
                    e.update(status="cancelled", exit_reason="ochilish stopdan past (gap)")
                    break
                e.update(status="open", fill=round(fill, 4), fill_date=e["last_bar"], active_stop=e["stop"], held=0)
                # Kirish kunining o'zida: avval stop (konservativ), maqsad keyingi kundan.
                if l <= e["active_stop"]:
                    _close(e, e["active_stop"], dt, "stop (kirish kuni)")
                    break
                if h >= e["breakeven"]:
                    e["active_stop"] = max(e["active_stop"], e["fill"])
                e["held"] = 1
                continue
            # open
            if o <= e["active_stop"]:
                _close(e, o, dt, "stop (gap)")
                break
            if l <= e["active_stop"]:
                _close(e, e["active_stop"], dt, "stop" if e["active_stop"] < e["fill"] else "breakeven")
                break
            if o >= e["target"]:
                _close(e, o, dt, "maqsad (gap)")
                break
            if h >= e["target"]:
                _close(e, e["target"], dt, "maqsad")
                break
            if h >= e["breakeven"]:
                e["active_stop"] = max(e["active_stop"], e["fill"])
            e["held"] = e.get("held", 0) + 1
            if e["held"] >= MAX_HOLD_DAYS:
                _close(e, c, dt, "muddat")
                break
        if e.get("last_bar") != before:
            changed += 1
    return changed


def summary(journal: Dict) -> Dict[str, float]:
    entries = journal.get("entries", [])
    closed = [e for e in entries if e.get("status") == "closed"]
    rs = [e["r_multiple"] for e in closed]
    wins = [r for r in rs if r > 0]
    losses = [-r for r in rs if r < 0]
    return {
        "signals": sum(1 for e in entries if e.get("status") not in ("rejected", "duplicate")),
        "rejected": sum(1 for e in entries if e.get("status") == "rejected"),
        "pending": sum(1 for e in entries if e.get("status") == "pending"),
        "open": sum(1 for e in entries if e.get("status") == "open"),
        "closed": len(closed),
        "expired": sum(1 for e in entries if e.get("status") in ("expired", "cancelled")),
        "win_rate": (len(wins) / len(rs) * 100.0) if rs else 0.0,
        "avg_r": (sum(rs) / len(rs)) if rs else 0.0,
        "pf": (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0),
    }


def summary_line(journal: Dict) -> str:
    s = summary(journal)
    pf = "∞" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (
        f"📒 Paper jurnal: {s['signals']:.0f} signal, {s['closed']:.0f} yopilgan "
        f"(yutuq {s['win_rate']:.0f}%, o'rtacha {s['avg_r']:+.2f}R, PF {pf}), "
        f"{s['open']:.0f} ochiq, {s['pending']:.0f} kutilmoqda"
    )


def to_csv(journal: Dict, path: str) -> None:
    entries = journal.get("entries", [])
    cols: List[str] = []
    for e in entries:
        for k in e:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols or ["signal_date"])
        w.writeheader()
        for e in entries:
            w.writerow(e)
