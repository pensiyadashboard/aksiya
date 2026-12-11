"""Telegram uchun ma'lumot xarakteridagi TOP-10 kuzatuv ro'yxati.

Bu modul PAPER order/savdo signalini YARATMAYDI; faqat allaqachon hisoblangan
nomzodlarni foydalanuvchiga tushunarli qilib ko'rsatadi.
"""
from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from typing import Any, List, Optional


def _num(value: Any) -> Optional[float]:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError, OverflowError):
        return None


def rank_watchlist(candidates: list, top_n: int = 10) -> list:
    """Faol savdo filtrlari bilan emas, mavjud tadqiqot balli bilan reyting.

    Faqat narxi, tickeri va reytingi mavjud nomzodlar ko'rsatiladi.
    Bo'sh fundamental/yangilik alohida oshkor qilinadi; soxta ball qo'shilmaydi.
    """
    valid = []
    seen = set()
    for c in candidates:
        ticker = str(getattr(c, "ticker", "")).strip().upper()
        price = _num(getattr(c, "close", None))
        score = _num(getattr(c, "total_score", None))
        if not ticker or ticker in seen or price is None or price <= 0 or score is None:
            continue
        seen.add(ticker)
        valid.append(c)
    valid.sort(key=lambda c: (
        _num(getattr(c, "total_score", 0)) or 0,
        _num(getattr(c, "tech_score", 0)) or 0,
        _num(getattr(c, "rs_vs_spy_pct", 0)) or 0,
    ), reverse=True)
    return valid[:max(0, min(top_n, 20))]


def _format_candidate(c: Any, index: int, scoring_mode: str) -> str:
    ticker = html.escape(str(getattr(c, "ticker", "")))
    sector = html.escape(str(getattr(c, "sector", "") or "Soha noma'lum"))
    price = _num(getattr(c, "close", None))
    score = _num(getattr(c, "total_score", None))
    tech = _num(getattr(c, "tech_score", None))
    fund = _num(getattr(c, "fund_score", None))
    news = _num(getattr(c, "news_score", None))
    hist = _num(getattr(c, "history_score", None))
    rs = _num(getattr(c, "rs_vs_spy_pct", None))
    pe = _num(getattr(c, "pe_ratio", None))
    rev = _num(getattr(c, "rev_growth_pct", None))
    roe = _num(getattr(c, "roe_pct", None))
    price_date = html.escape(str(getattr(c, "price_date", "") or "sana ko'rsatilmagan"))
    decision = html.escape(str(getattr(c, "decision_reason", "") or "batafsil sabab mavjud emas"))
    news_note = html.escape(str(getattr(c, "catalyst_note", "") or "yangilik izohi mavjud emas"))
    news_status = str(getattr(c, "news_status", "") or "")
    fund_ok = bool(getattr(c, "fund_ok", False))
    ready = getattr(c, "signal", "") == "KUCHLI KIRISH" and (_num(getattr(c, "shares", 0)) or 0) > 0
    fmt = lambda x, suffix="": (f"{x:.1f}{suffix}" if x is not None else "—")
    lines = [
        f"<b>{index}. {ticker}</b> · {sector}",
        f"Narx: <b>${price:.2f}</b> ({price_date}) · Umumiy ball: <b>{fmt(score)}/100</b>",
        f"Texnik: {fmt(tech)} · SPY ga nisbatan: {fmt(rs, '%')}",
        f"Fundamental: {'ma’lumot bor' if fund_ok else 'to‘liq emas'} · P/E: {fmt(pe)} · Daromad o‘sishi: {fmt(rev, '%')} · ROE: {fmt(roe, '%')}",
    ]
    if scoring_mode == "v5":
        lines.append(f"V5 qismlar: Fund {fmt(fund)} · Yangilik {fmt(news)} · Tarix {fmt(hist)}")
    lines.extend([
        f"Yangiliklar: {'olinmadi' if news_status == 'error' else ('sarlavha topilmadi' if news_status == 'empty' else news_note)}",
        f"Holat: <b>{'PAPER mezonlariga mos' if ready else 'KUZATUV, xarid signali emas'}</b>",
        f"Risk / cheklovlar: {decision}",
        f"<a href=\"https://finance.yahoo.com/quote/{ticker}\">Yahoo</a> · <a href=\"https://www.tradingview.com/chart/?symbol={ticker}\">Grafik</a>",
    ])
    return "\n".join(lines)


def build_watchlist_messages(candidates: list, *, top_n: int = 10,
                             scoring_mode: str = "v5", scanned: int = 0,
                             shortlisted: int = 0, trade_count: int = 0,
                             degraded: bool = False, scan_failed: bool = False) -> List[str]:
    """Bitta Telegram xabari 3800 belgidan oshmasin; ma'lumot yetishmasa aniqlik bilan aytsin."""
    ranked = rank_watchlist(candidates, top_n)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    status = ("⚠️ Manba to‘liq emas — tavsiyalar cheklangan."
              if degraded else "⛔ Skan to‘liq bajarilmadi — mavjud natijalar diagnostika uchun."
              if scan_failed else "")
    header = (f"<b>🔎 TOP {len(ranked)} KUZATUV AKSIYASI — XARID SIGNALI EMAS</b>\n"
              f"<i>📅 {timestamp} · Tekshirildi: {scanned} · Baholandi: {shortlisted} · PAPER savdo signali: {trade_count}</i>\n"
              f"{status}\n"
              "<i>Bu reyting tadqiqot uchun. Ball yuqori bo‘lishi foyda kafolati yoki sinovdan o‘tgan savdo strategiyasi emas.</i>")
    if not ranked:
        return [header + "\n\n⚠️ Ishonchli narx va ballga ega kuzatuv nomzodi topilmadi. Ma’lumot manbalarini tekshiring."]
    messages = []
    current = header
    for i, candidate in enumerate(ranked, start=1):
        block = _format_candidate(candidate, i, scoring_mode)
        if len(current) + len(block) + 3 > 3400:
            messages.append(current)
            current = f"<b>🔎 KUZATUV DAVOMI ({timestamp})</b>\n\n" + block
        else:
            current += "\n\n" + block
    messages.append(current)
    return messages
