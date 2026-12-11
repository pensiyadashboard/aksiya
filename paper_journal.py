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
- LIVE rejim 4-bosqich (qabul mezoni + 3 oylik paper) egasi tomonidan tasdiqlanmaguncha
  kodda qulflangan: TRADING_MODE=live ham PAPER bo'lib qoladi.
- Kutilayotgan buyurtma uchun gap, slippage va komissiya zaxirasi ajratiladi; bajarilganda
  haqiqiy narx zaxiradan oshsa, dona soni kamaytiriladi.
- Jurnal append-only: hech qanday yozuv o'chirilmaydi (3 oylik audit va dedup uchun).
"""

from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Set, Tuple

if TYPE_CHECKING:  # pandas faqat narx bilan ishlaganda kerak (bot.py uni o'rnatmaydi)
    import pandas as pd

import engine
import state_store
from state_store import StateError

LIMIT_VALID_DAYS = 3
MAX_HOLD_DAYS = 15
COMMISSION_PCT = float(os.getenv("PAPER_COMMISSION_PCT") or os.getenv("COMMISSION_PCT") or "0.1") / 100.0
# Slippage zanjiri engine.EngineConfig.from_env bilan bir xil: SLIPPAGE_PCT -> PAPER_SLIPPAGE_PCT -> 0.05.
SLIPPAGE_PCT = float(os.getenv("SLIPPAGE_PCT", "").strip() or os.getenv("PAPER_SLIPPAGE_PCT", "").strip() or "0.05") / 100.0
# Umumiy dvigatel: minimal komissiya va kasr aksiya (egasi sozlaydi, standart: $0, yo'q).
MIN_COMMISSION_USD = engine._env_float("MIN_COMMISSION_USD", 0.0)
FRACTIONAL = engine._env_bool("FRACTIONAL_SHARES", False)
GAP_RESERVE_PCT = float(os.getenv("PAPER_GAP_RESERVE_PCT", "2")) / 100.0  # market buyurtma uchun
LIVE_ENABLED = False  # 4-bosqich tasdig'igacha o'zgartirilmaydi
STATUSES = ("pending", "open", "closed", "expired", "cancelled", "rejected", "duplicate")
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")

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
    """(rejim, izoh). LIVE qulflangan: 4-bosqich tasdig'igacha har doim PAPER."""
    req = (requested or "paper").strip().lower()
    if req != "live":
        return "paper", "PAPER rejim (standart)"
    if not LIVE_ENABLED:
        return "paper", "LIVE so'ralgan, lekin 4-bosqich tasdig'igacha qulflangan — PAPER rejim"
    if not bot_state_ok:
        return "paper", f"LIVE so'ralgan, lekin portfel holati ishonchsiz ({reason}) — PAPER rejimga o'tildi"
    return "live", "LIVE rejim"


# --------------------------------------------------------------------------- #
# Sxema tekshiruvi (buzilgan yozuv jim o'tkazib yuborilmaydi)
# --------------------------------------------------------------------------- #
def _ticker(t) -> str:
    if not isinstance(t, str) or not TICKER_RE.match(t):
        raise StateError(f"ticker noto'g'ri: {t!r}")
    return t


def _int(x, what: str, minimum: int) -> int:
    if isinstance(x, bool) or not isinstance(x, int) or x < minimum:
        raise StateError(f"{what} butun son >= {minimum} emas")
    return x


def _shares(x, what: str, positive: bool) -> None:
    """Butun son; kasr aksiya yoqilgan bo'lsa musbat chekli son ham bo'ladi."""
    if FRACTIONAL and isinstance(x, float) and not isinstance(x, bool):
        state_store.finite(x, what, positive=positive)
        if positive and x <= 0:
            raise StateError(f"{what} musbat emas")
        return
    _int(x, what, 1 if positive else 0)


def validate_position(t: str, pos: Dict) -> None:
    _ticker(t)
    if not isinstance(pos, dict):
        raise StateError(f"{t}: pozitsiya obyekt emas")
    _int(pos.get("shares"), f"{t}.shares", 1)
    entry = state_store.finite(pos.get("entry"), f"{t}.entry")
    stop = state_store.finite(pos.get("stop"), f"{t}.stop")
    target = state_store.finite(pos.get("target"), f"{t}.target")
    if not stop < entry < target:
        raise StateError(f"{t}: stop < kirish < maqsad emas")
    if "breakeven" in pos:
        state_store.finite(pos["breakeven"], f"{t}.breakeven")
    if pos.get("opened_at") is not None and not isinstance(pos["opened_at"], str):
        raise StateError(f"{t}.opened_at matn emas")
    for k in ("opened_ts", "last_bar_ts"):
        if k in pos:
            _int(pos[k], f"{t}.{k}", 0)
    alerts = pos.get("alerts", [])
    if not isinstance(alerts, list) or any(a not in ("stop", "target", "breakeven") for a in alerts):
        raise StateError(f"{t}.alerts noto'g'ri")


def validate_bot_state(data: Dict) -> None:
    if not isinstance(data, dict):
        raise StateError("bot holati obyekt emas")
    _int(data.get("offset", 0), "offset", 0)
    positions = data.get("positions")
    if not isinstance(positions, dict):
        raise StateError("positions obyekt emas")
    for t, pos in positions.items():
        validate_position(t, pos)
    if not isinstance(data.get("closed", []), list):
        raise StateError("closed ro'yxat emas")
    if data.get("updated_at") is not None:
        state_store.parse_time(data["updated_at"])


def validate_entry(e: Dict) -> None:
    if not isinstance(e, dict):
        raise StateError("jurnal yozuvi obyekt emas")
    _ticker(e.get("ticker"))
    try:
        date.fromisoformat(str(e.get("signal_date")))
    except (ValueError, TypeError) as ex:
        raise StateError(f"signal_date noto'g'ri: {e.get('signal_date')!r}") from ex
    st = e.get("status")
    if st not in STATUSES:
        raise StateError(f"status noto'g'ri: {st!r}")
    for k in ("entry", "stop", "target"):
        state_store.finite(e.get(k), f"{e['ticker']}.{k}")
    _shares(e.get("shares"), f"{e['ticker']}.shares", st in ACTIVE)
    if st in ACTIVE:
        state_store.finite(e.get("reserved_cash"), f"{e['ticker']}.reserved_cash")
        state_store.finite(e.get("reserved_risk"), f"{e['ticker']}.reserved_risk")
    if st == "open" or st == "closed":
        state_store.finite(e.get("fill"), f"{e['ticker']}.fill")
    if st == "open":
        state_store.finite(e.get("active_stop"), f"{e['ticker']}.active_stop")
    if st == "closed":
        state_store.finite(e.get("exit"), f"{e['ticker']}.exit")
        state_store.finite(e.get("r_multiple"), f"{e['ticker']}.r_multiple", positive=False)
        state_store.finite(e.get("pnl"), f"{e['ticker']}.pnl", positive=False)


def validate_journal(data: Dict) -> None:
    if not isinstance(data, dict) or data.get("version") != 1:
        raise StateError("jurnal versiyasi noto'g'ri")
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise StateError("jurnal entries ro'yxat emas")
    keys = set()
    for e in entries:
        validate_entry(e)
        k = (str(e["signal_date"]), e["ticker"])
        if k in keys:
            raise StateError(f"jurnalda takroriy yozuv: {k}")
        keys.add(k)
    if data.get("updated_at") is not None:
        state_store.parse_time(data["updated_at"])


# --------------------------------------------------------------------------- #
# Buyurtma zaxirasi (narx, gap, slippage, komissiya)
# --------------------------------------------------------------------------- #
def order_reserve(entry: float, stop: float, order: str) -> Tuple[float, float]:
    """Bir dona uchun ajratiladigan (pul, risk). Market buyurtmada gap zaxirasi ham bor."""
    return engine.order_reserve(entry, stop, order == "market", costs(), GAP_RESERVE_PCT)


def order_type(entry: float, close: float) -> str:
    return "market" if entry >= close - 1e-9 else "limit"


def exposure_from_positions(positions: Dict[str, Dict]) -> Exposure:
    """bot.py holatidagi ochiq pozitsiyalar (haqiqiy portfel)."""
    ex = Exposure(source="bot holati")
    for t, pos in (positions or {}).items():
        validate_position(t, pos)  # buzilgan pozitsiya jim o'tkazilmaydi: StateError
        shares, entry, stop = pos["shares"], float(pos["entry"]), float(pos["stop"])
        ex.tickers.add(t)
        ex.value += shares * entry * (1 + COMMISSION_PCT)
        ex.risk += shares * (max(entry - stop, 0.0) + (entry + stop) * COMMISSION_PCT + stop * SLIPPAGE_PCT)
    return ex


def exposure_from_journal(journal: Dict) -> Exposure:
    """Virtual portfel: ochiq va kutilayotgan paper savdolar."""
    ex = Exposure(source="paper jurnal")
    for e in journal.get("entries", []):
        st = e.get("status")
        if st not in ACTIVE:
            continue
        ex.tickers.add(e["ticker"])
        if st == "pending":
            # Bajarilmagan buyurtma: to'liq zaxira (gap/slippage/komissiya bilan) band.
            ex.value += e["reserved_cash"]
            ex.risk += e["reserved_risk"]
        else:
            fill, stop, n = e["fill"], e["active_stop"], e["shares"]
            c = costs()
            ex.value += n * fill + c.commission(fill, n)
            # Qolgan risk: narx farqi + chiqish xarajati (minimal komissiya bilan); backtest._open_risk bilan bir xil.
            ex.risk += n * max(fill - stop, 0.0) + engine.exit_cost(stop, n, c)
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


EXIT_RULES_VERSION = 2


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
        cash_ps, risk_ps = order_reserve(entry, float(r.stop_loss), order_type(entry, float(r.close)))
        return {
            "signal_date": signal_date,
            "ticker": r.ticker,
            "status": status,
            "mode": mode,
            "scoring": scoring,
            "market": market,
            "sector": r.sector,
            "order": order_type(entry, float(r.close)),
            "close": float(r.close),
            "entry": round(entry, 4),
            "stop": float(r.stop_loss),
            "breakeven": float(r.breakeven_price),
            "target": float(r.take_profit),
            "shares": engine.floor_shares(r.shares, FRACTIONAL) if r.shares > 0 else 0,
            "reserved_cash": round(cash_ps * max(r.shares, 0), 4),
            "reserved_risk": round(risk_ps * max(r.shares, 0), 4),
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
            # Chiqish qoidalari versiyasi: 2 = ochilishdagi maqsad gapi kun ichidagi stopdan oldin (2B).
            # Eski yozuvlar (kalitsiz) eski tartibda qoladi — mavjud jurnal natijalari o'zgarmaydi.
            "exit_rules": EXIT_RULES_VERSION,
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
    return counts


def costs() -> "engine.Costs":
    # Har chaqiruvda modul qiymatlaridan (testlar va muhit o'zgarishini hisobga oladi).
    return engine.Costs(COMMISSION_PCT, MIN_COMMISSION_USD, SLIPPAGE_PCT)


def fill_cfg() -> "engine.EngineConfig":
    """Paper bajarilishida hajm: haqiqiy risk/naqd (minimal komissiya bilan) zaxiradan oshmaydi.

    Xarajat/risk chegarasi faqat signal paytida (skaner hajmida) qo'llanadi, bajarilishda EMAS:
    ochilish stopga yaqin gap bo'lganda savdoni bekor qilish yomon savdolarni tanlab tashlab,
    natijani sun'iy yaxshilaydi (tanlov xatosi)."""
    return engine.EngineConfig(costs=costs(), fractional=FRACTIONAL, max_cost_risk=None, risk_includes_costs=True)


def _close(e: Dict, price: float, when, reason: str) -> None:
    import pandas as pd
    COSTS = costs()

    exit_px = engine.exit_fill(price, reason, float(e.get("target", price)), COSTS)  # maqsad = sotish limiti
    fill = e["fill"]
    n = e["shares"]
    fees = COSTS.round_trip(fill, exit_px, n)  # minimal komissiya buyurtma boshiga
    risk_ps = max(fill - e["stop"], 0.01)
    pnl = (exit_px - fill) * n - fees
    # R maxraji backtest bilan bir xil: rejalashtirilgan to'liq risk (narx farqi + stopdagi xarajatlar).
    planned = risk_ps * n + engine.fee_risk(fill, fill - risk_ps, n, COSTS, slip_on_entry=False)
    e.update(
        status="closed",
        exit=round(exit_px, 4),
        exit_date=str(pd.Timestamp(when).date()),
        exit_reason=reason,
        r_multiple=round(pnl / planned, 3) if n else 0.0,
        pnl=round(pnl, 2),
    )


def update_outcomes(journal: Dict, price_map: Dict[str, pd.DataFrame]) -> int:
    """Kutilayotgan va ochiq virtual savdolarni yangi barlar bo'yicha yangilaydi.

    Faqat signal kunidan keyingi barlar ishlatiladi. O'zgargan yozuvlar sonini qaytaradi.
    """
    import pandas as pd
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
                    fill = engine.buy_fill(o, costs())
                elif l <= e["entry"]:
                    # Limit: hech qachon limitdan qimmat emas (slippage limitgacha cheklanadi).
                    fill = engine.buy_fill(min(o, e["entry"]), costs(), limit=e["entry"])
                else:
                    if e["bars_waited"] >= LIMIT_VALID_DAYS:
                        e.update(status="expired", exit_reason="limit bajarilmadi")
                        break
                    continue
                if fill <= e["stop"]:
                    e.update(status="cancelled", exit_reason="ochilish stopdan past (gap)")
                    break
                # Haqiqiy narx zaxiradan oshsa, dona soni zaxiraga sig'adigan qilib kamaytiriladi.
                # Umumiy dvigatel: minimal komissiya ham hisobga olinadi, haqiqiy risk/naqd zaxiradan oshmaydi.
                at_open = e["order"] == "market" or o <= e["entry"]
                fit, why = engine.size_position(fill, e["stop"], e["reserved_risk"], e["reserved_cash"], fill_cfg(),
                                                slip_on_entry=False)
                fit = min(e["shares"], fit)
                if fit <= 0:
                    e.update(status="cancelled", exit_reason="gap: narx zaxiradan oshdi")
                    break
                if fit < e["shares"]:
                    e["planned_shares"] = e["shares"]
                    e["shares"] = fit
                e.update(status="open", fill=round(fill, 4), fill_date=e["last_bar"], active_stop=e["stop"], held=0)
                first_day = True
            else:
                first_day = False
            # Umumiy chiqish qoidalari (backtest bilan bir xil): engine.step_exit.
            t = engine.OpenTrade(e["fill"], e["stop"], e["target"], e["breakeven"], e["active_stop"], e.get("held", 0))
            ex = engine.step_exit(t, o, h, l, c, first_day=first_day, max_hold=MAX_HOLD_DAYS,
                                  entry_at_open=at_open if first_day else True,
                                  gap_target_first=e.get("exit_rules", 1) >= 2)
            e["active_stop"], e["held"] = t.active_stop, t.held
            if ex is not None:
                reason = "stop (kirish kuni)" if first_day and ex[1] in ("stop", "breakeven") else ex[1]
                _close(e, ex[0], dt, reason)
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
    usd = [e["pnl"] for e in closed]
    usd_w = sum(x for x in usd if x > 0)
    usd_l = -sum(x for x in usd if x < 0)
    return {
        "signals": sum(1 for e in entries if e.get("status") not in ("rejected", "duplicate")),
        "rejected": sum(1 for e in entries if e.get("status") == "rejected"),
        "pending": sum(1 for e in entries if e.get("status") == "pending"),
        "open": sum(1 for e in entries if e.get("status") == "open"),
        "closed": len(closed),
        "expired": sum(1 for e in entries if e.get("status") in ("expired", "cancelled")),
        "win_rate": (len(wins) / len(rs) * 100.0) if rs else 0.0,
        "avg_r": (sum(rs) / len(rs)) if rs else 0.0,
        "pf_r": (sum(wins) / sum(losses)) if losses else (float("inf") if wins else 0.0),
        "pf_usd": (usd_w / usd_l) if usd_l else (float("inf") if usd_w else 0.0),
        "pnl_usd": sum(usd),
    }


def summary_line(journal: Dict) -> str:
    s = summary(journal)
    fmt = lambda v: "∞" if v == float("inf") else f"{v:.2f}"  # noqa: E731
    return (
        f"📒 Paper jurnal: {s['signals']:.0f} signal, {s['closed']:.0f} yopilgan "
        f"(yutuq {s['win_rate']:.0f}%, o'rtacha {s['avg_r']:+.2f}R, PF(R) {fmt(s['pf_r'])}, "
        f"PF($) {fmt(s['pf_usd'])}, natija ${s['pnl_usd']:+,.0f}), "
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
