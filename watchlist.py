"""Telegram research watchlist. Not trade signals and never a quota.

ONLY date-verified DATA_COMPLETE V5 candidates are ranked. A high score is not
a validated investing edge. This module cannot place orders or alter PAPER.
"""
from __future__ import annotations

import html
import math
import re
from datetime import date, datetime, timezone
from typing import Any, Optional
from urllib.parse import quote

from evidence_quality import assess_evidence

_SYMBOL = re.compile(r"^[A-Z][A-Z0-9\-]{0,6}$")
_MAX_MESSAGE = 3500
_DIAG_PIECE = 600  # xom belgilar; eng yomon holatda escape 5x (&amp;) => 3000 < _MAX_MESSAGE


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _escape_short(value: Any, limit: int = 180) -> str:
    """Truncate BEFORE HTML escaping, avoiding overflowing Telegram messages."""
    return html.escape(str(value or "")[:limit], quote=True)


def _score(c: Any) -> float:
    v = _finite(getattr(c, "total_score", None))
    return v if v is not None else -1.0


def verified_source_coverage(status: dict, expected: int, scanned: int) -> bool:
    """Source lists and actual usable-price coverage must both be checked.

    The 90% usable-price threshold is a conservative OPERATIONAL assumption,
    not statistical evidence of performance. Partial scans show diagnostics.
    """
    sources = status.get("sources") or {}
    if not sources or status.get("degraded") or status.get("fallback"):
        return False
    if any(not str(value).startswith("ok (") for value in sources.values()):
        return False
    if not expected or expected <= 0 or scanned <= 0 or scanned > expected:
        return False
    return scanned / expected >= 0.90


def rank_watchlist(candidates: list, top_n: int = 10, *,
                   asof: Optional[date] = None, market_data_ok: bool = False,
                   universe_complete: bool = False, scoring_mode: str = "v5") -> list:
    """Return 0..top_n data-complete observations, never a PAPER recommendation."""
    if scoring_mode != "v5" or not market_data_ok or not universe_complete:
        return []
    result = []
    seen = set()
    for c in candidates:
        ticker = str(getattr(c, "ticker", "")).strip().upper()
        if not _SYMBOL.fullmatch(ticker) or ticker in seen:
            continue
        if _score(c) < 0:
            continue
        quality = assess_evidence(
            c, asof=asof, scoring_mode=scoring_mode,
            market_data_ok=market_data_ok, universe_complete=universe_complete
        )
        if quality.tier != "DATA_COMPLETE":
            continue
        seen.add(ticker)
        result.append(c)
    result.sort(
        key=lambda c: (_score(c),
                       _finite(getattr(c, "tech_score", None)) or 0,
                       _finite(getattr(c, "rs_vs_spy_pct", None)) or 0),
        reverse=True,
    )
    return result[:max(0, min(20, int(top_n)))]


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    n = _finite(value)
    return f"{n:.{digits}f}{suffix}" if n is not None else "nomaʼlum"


def _candidate_block(c: Any, idx: int, asof: date) -> str:
    ticker = str(c.ticker).strip().upper()
    safe = _escape_short(ticker, 10)
    quality = assess_evidence(c, asof=asof, scoring_mode="v5",
                              market_data_ok=True, universe_complete=True)
    # No PAPER label here: even KUCHLI KIRISH does NOT prove a journal entry.
    price_date = _escape_short(getattr(c, "price_date", ""), 10)
    note = "Savdo uchun ishonchlilik tasdiqlanmagan; batafsil risklar quyida."
    news_status = getattr(c, "news_status", "")
    if news_status == "empty":
        news = "7 kunda sanali xabar yoʻq (ijobiy dalil emas)"
    elif news_status == "ok":
        news = _escape_short(getattr(c, "catalyst_note", "") or
                             "Sarlavhalar tekshirildi, mustaqil tasdiq emas", 160)
    else:
        news = "manba holati nomaʼlum"
    history = ("In-sample tarixiy diagnostika mavjud (natija tasdiqlanmagan)"
               if quality.has_historical_support else
               "In-sample tarixiy dalil zaif; strategiya ustunligi tasdiqlanmagan")
    yf = quote(ticker, safe="-")
    tv = quote(ticker.replace("-", "."), safe=".")
    return (
        f"<b>{idx}. {safe}</b> · {_escape_short(getattr(c, 'sector', ''), 45)}\n"
        f"Narx: <b>USD {_fmt(getattr(c, 'close', None), 2)}</b> · narx sanasi {price_date}\n"
        f"V5 saralash balli: {_fmt(getattr(c, 'total_score', None), 0)}/100 "
        f"(foyda ehtimoli emas)\n"
        f"Texnik: {_fmt(getattr(c, 'tech_score', None), 0)} · SPY ga nisbatan: "
        f"{_fmt(getattr(c, 'rs_vs_spy_pct', None), 1, '%')}\n"
        f"Fundamental: qamrov {_fmt(getattr(c, 'coverage', None), 0, '%')}; "
        f"P/E {_fmt(getattr(c, 'pe_ratio', None))}; "
        f"daromad oʻsishi {_fmt(getattr(c, 'rev_growth_pct', None), 1, '%')}\n"
        f"Yangiliklar: {news}\n"
        f"Tarix: {history}\n"
        f"Cheklov: {note}\n"
        f"<i>Faqat tadqiqot kuzatuvi. Xarid signali yoki PAPER order emas.</i>\n"
        f'<a href="https://finance.yahoo.com/quote/{yf}">Yahoo</a> · '
        f'<a href="https://www.tradingview.com/chart/?symbol={tv}">Grafik</a>'
    )



def historical_ranges(frame, price_date):
    """Completed, non-overlapping historical returns; NOT forecasts or probabilities."""
    result = {}
    try:
        close = frame.loc[:str(price_date), "Close"]
        if (close.empty or not close.index.is_monotonic_increasing
                or not close.index.is_unique or str(close.index[-1].date()) != str(price_date)):
            return result
        prices = [_finite(x) for x in close]
    except (AttributeError, KeyError, TypeError, ValueError):
        return result
    if any(x is None or x <= 0 for x in prices):
        return result
    for horizon in (5, 15, 60):
        values = sorted(100 * (prices[end] / prices[end-horizon] - 1)
                        for end in range(len(prices)-1, horizon-1, -horizon))
        if len(values) < 12:
            continue
        def percentile(q):
            pos = (len(values)-1)*q
            lo = int(pos)
            hi = min(lo+1, len(values)-1)
            return values[lo]+(pos-lo)*(values[hi]-values[lo])
        result[horizon] = (len(values), percentile(.1), percentile(.5), percentile(.9))
    return result


def research_detail(c, frame=None, headlines=(), halal=None, spy=None):
    """Read-only facts and descriptive historical ranges, independent of order eligibility."""
    lines = [
        f"RSI14: {_fmt(getattr(c, 'rsi14', None))}; EMA20: {_fmt(getattr(c, 'ema20_support', None), 2)} USD",
        f"52 hafta choʻqqisidan: {_fmt(getattr(c, 'dist_52w_high_pct', None), 1, '%')}; nisbiy hajm: {_fmt(getattr(c, 'rel_volume', None), 2)}x",
        f"ROE: {_fmt(getattr(c, 'roe_pct', None), 1, '%')}; D/E: {_fmt(getattr(c, 'debt_to_equity', None), 2)}; hisobot: {_escape_short(getattr(c, 'earnings_15d', None) or 'nomaʼlum', 80)}",
        f"Shariat (tashqi tekshiruv): {_escape_short(halal if halal in ('Tasdiqlangan', 'Mos emas') else 'Nomaʼlum', 30)}",
    ]
    if getattr(c, "news_status", "") == "ok":
        seen = set()
        for title in headlines or ():
            raw = str(title).strip()
            if not raw or raw.casefold() in seen:
                continue
            seen.add(raw.casefold())
            lines.append("• Sarlavha (tasdiqlanmagan): " + _escape_short(raw, 105))
            if len(seen) == 2:
                break
    ranges = historical_ranges(frame, getattr(c, "price_date", "")) if frame is not None else {}
    lines.append("<b>Tarixiy diapazon (10/50/90-percentil; prognoz emas)</b>")
    for h, label in ((5, "3–5 kun (5)"), (15, "10–15 kun (15)"), (60, "60 kun")):
        if h in ranges:
            n, low, mid, high = ranges[h]
            lines.append(f"{label}: {low:+.1f}% / {mid:+.1f}% / {high:+.1f}% (n={n})")
        else:
            lines.append(f"{label}: yetarli tarixiy namuna yoʻq")
    lines.append("Kelajak prognozi: mustaqil validatsiya yoʻq; tarixiy diapazon kelajak ehtimoli emas.")
    if frame is not None and spy is not None:
        from conditional_forecast import forecasts
        model = forecasts(frame, spy, str(getattr(c, "price_date", "")))
        lines.append("<b>Tajriba modeli: oʻxshash tarixiy holatlar</b>")
        for h in (5, 15, 60):
            p = model.get(h)
            if not p:
                lines.append(f"{h} sessiya: model uchun maʼlumot yetarli emas")
                continue
            quality = ("bazadan xatosi kichik (ichki sinov)" if p["better_baseline"]
                       else "ustunligi tasdiqlanmagan")
            # Weak estimates are still shown for research, explicitly not targets.
            lines.append(f"{h} sessiya: {p['estimate']:+.1f}% tajriba bahosi; "
                         f"analoglar {p['low']:+.1f}..{p['high']:+.1f}%; "
                         f"OOS n={p['eval_n']}, MAE {_fmt(p['mae'],1,'%')} "
                         f"(baza {_fmt(p['baseline_mae'],1,'%')}); {quality}")
        lines.append("Model faqat narx tarixiga asoslangan; analog diapazon kafolatli interval emas. Savdo uchun tasdiqlanmagan.")
    return "\n".join(lines)


def build_research_messages(ranked, histories, headlines, halal_checks):
    """Separate bounded detail messages; no mutation, orders or network calls."""
    title = "<b>📊 Kengaytirilgan tahlil — xarid signali emas</b>"
    messages, current = [], title
    for c in ranked:
        ticker = str(c.ticker)
        block = f"<b>{_escape_short(ticker, 10)}</b>\n" + research_detail(
            c, histories.get(ticker), headlines.get(ticker, ()), halal_checks.get(ticker), histories.get('SPY'))
        if len(current)+len(block)+2 > _MAX_MESSAGE:
            messages.append(current)
            current = title + "\n\n" + block
        else:
            current += "\n\n" + block
    if current != title:
        messages.append(current)
    return messages

def build_watchlist_messages(
    candidates: list, *, top_n: int = 10, scoring_mode: str = "v5",
    scanned: int = 0, shortlisted: int = 0, expected: int = 0,
    asof: Optional[date] = None,
    market_data_ok: bool = False, universe_complete: bool = False,
    scan_failed: bool = False, degraded: bool = False,
) -> list[str]:
    """No ranked results on failed scans. All HTML segments stay under limit."""
    day = asof or datetime.now(timezone.utc).date()
    if scan_failed or degraded or not market_data_ok or not universe_complete:
        reasons = []
        if scan_failed:
            reasons.append("Skan xatosi")
        if degraded or not universe_complete:
            reasons.append("Indeks manbasi yoki 90% narx qamrovi talabi bajarilmadi")
        if not market_data_ok:
            reasons.append("Bozor maʼlumoti yetarli emas")
        return ["<b>⛔ KUZATUV REYTINGI BLOKLANDI</b>\n"
                + "; ".join(reasons)
                + f"\nNarx qamrovi: {scanned}/{expected or 'nomaʼlum'}"
                + "\nYangi reyting berilmadi."]
    if scoring_mode != "v5":
        return ["<b>⚠️ Kuzatuv reytingi mavjud emas</b>\n"
                "Bu maʼlumot sifati filtri faqat V5 rejimi uchun tekshirilgan."]
    ranked = rank_watchlist(
        candidates, top_n=top_n, asof=day, market_data_ok=market_data_ok,
        universe_complete=universe_complete, scoring_mode=scoring_mode
    )
    excluded = len(candidates) - len(ranked)
    header = (
        f"<b>🔎 TOP {len(ranked)} MAʼLUMOTI TEKSHIRILGAN KUZATUV</b>\n"
        f"<i>Hisobot sanasi {day.isoformat()} | Narx sanasi har bir tikerda alohida</i>\n"
        f"<i>Tekshirildi {scanned} · Chuqur baholandi {shortlisted} · "
        f"Roʻyxatga kirmagan {max(0, excluded)}</i>\n"
        "<i>Ball — faqat saralash ko'rsatkichi; tarixiy PF ham V5 balliga taʼsir qiladi. Tarixiy strategiya "
        "SPYdan yomon natija bergan; prognoz kuchi isbotlanmagan. "
        "TOP 10 kvota emas, hech biri mos kelmasligi mumkin.</i>"
    )
    if not ranked:
        return [header + "\n\n⚠️ Talab etilgan maʼlumot sifati mezonlariga javob beradigan nomzod topilmadi."]
    messages, current = [], header
    for i, c in enumerate(ranked, 1):
        block = _candidate_block(c, i, day)
        # Bounded candidate components; never generate an oversized single block.
        if len(block) + len(current) + 2 > _MAX_MESSAGE:
            messages.append(current)
            current = f"<b>🔎 KUZATUV DAVOMI ({day.isoformat()})</b>\n\n{block}"
        else:
            current += "\n\n" + block
    messages.append(current)
    # To'liq diagnostika matni saqlanadi, lekin har tiker uchun alohida xabar EMAS:
    # hammasi bitta matnga yig'ilib, Telegram chegarasidan kichik bo'laklarga bo'linadi
    # (10 nomzod ~1-2 xabar; ko'p mayda xabar 429 rate-limit va noqulaylik keltiradi).
    title = "<b>🧾 Batafsil diagnostika (xarid tasdigʻi emas)</b>"
    chunk = title
    for c in ranked:
        raw = str(getattr(c, "decision_reason", "") or "")
        if not raw:
            continue
        raw = raw.replace("Majburiy filtrlar o‘tdi", "Texnik filtr natijasi (xarid tasdigʻi emas)").replace("Majburiy filtrlar o'tdi", "Texnik filtr natijasi (xarid tasdigʻi emas)")
        label = f"\n\n<b>{html.escape(str(c.ticker))}:</b> "
        # Juda uzun matn xom holatda bo'linadi (escape'dan oldin), HTML entity buzilmaydi.
        pieces = [raw[i:i + _DIAG_PIECE] for i in range(0, len(raw), _DIAG_PIECE)]
        for k, piece in enumerate(pieces):
            part = (label if k == 0 else "\n") + html.escape(piece)
            if len(chunk) + len(part) > _MAX_MESSAGE:
                messages.append(chunk)
                chunk = title + " (davomi)" + (label if k > 0 else "") + part
            else:
                chunk += part
    if chunk != title:
        messages.append(chunk)
    return messages
