"""Evidence-quality classification: not a trading recommendation.

DATA_COMPLETE means the *available data inputs* are sufficiently populated,
not that a strategy is profitable or a trade is justified. In-sample backtest
performance is ALWAYS diagnostic, never a data-quality admission requirement.
This module has no trading side effects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional


@dataclass(frozen=True)
class EvidenceAssessment:
    tier: str
    reasons: tuple[str, ...]
    has_current_price: bool
    has_fundamentals: bool
    has_news: bool
    has_historical_support: bool
    has_market_data: bool

    @property
    def data_complete(self) -> bool:
        """Input completeness only; never implies BUY or expected return."""
        return self.tier == "DATA_COMPLETE"


def finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def parse_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def assess_evidence(candidate: Any, *, asof: Optional[date] = None,
                    max_price_age_days: int = 4,
                    min_fund_coverage: float = 75.0,
                    min_history_trades: int = 15,
                    market_data_ok: bool = True,
                    universe_complete: bool = True,
                    scoring_mode: str = "v5") -> EvidenceAssessment:
    """Missing inputs are always unknown, never treated as favorable.

    Calendar days are an approximation, not an exchange-session calendar.
    An empty news feed is not evidence of absence of negative news.
    Historical in-sample profit factor does not establish predictive edge.
    """
    from datetime import timezone
    asof = asof or datetime.now(timezone.utc).date()
    reasons: list[str] = []
    close = finite(getattr(candidate, "close", None))
    price_date = parse_date(getattr(candidate, "price_date", None))
    age = (asof - price_date).days if price_date is not None else None
    current = bool(close is not None and close > 0 and age is not None
                   and 0 <= age <= max_price_age_days)
    if not current:
        reasons.append("Narx, uning sanasi yoki yangiligi tasdiqlanmagan")

    coverage = finite(getattr(candidate, "coverage", None))
    fund = bool(getattr(candidate, "fund_ok", False)
                and coverage is not None and coverage >= min_fund_coverage)
    if not fund:
        reasons.append("Fundamental maʼlumot qamrovi yetarli emas yoki nomaʼlum")

    news_status = getattr(candidate, "news_status", None)
    # 'empty' = successful feed with no recent dated headlines: data available,
    # but NOT positive news or an independent safety signal.
    news = news_status in ("ok", "empty")
    if news_status == "empty":
        reasons.append("7 kunda sanali yangilik yoʻq; bu ijobiy dalil emas")
    elif not news:
        reasons.append("Yangilik manbasi ishlamadi yoki holati nomaʼlum")

    trades = finite(getattr(candidate, "bt_trades", None))
    wins = finite(getattr(candidate, "bt_win_rate", None))
    pf = finite(getattr(candidate, "bt_profit_factor", None))
    # Diagnostic only. Match apply_v5 minimums, and reject sentinel PF=9.99
    # (produced by no-loss samples). Do NOT allow in-sample PF to justify a trade.
    history = bool(trades is not None and trades >= max(15, min_history_trades)
                   and wins is not None and wins >= 40
                   and pf is not None and 1.2 <= pf < 9.99)
    if not history:
        reasons.append("Tarixiy diagnostika zaif, 9.99 sentinel yoki hisob ko'rsatkichlari yetarli emas")
    reasons.append("Tarixiy natija faqat in-sample diagnostika; foyda ustunligi isbotlanmagan")

    market = bool(market_data_ok)
    if not market:
        reasons.append("Bozor maʼlumotlari yetarli emas")
    if not universe_complete:
        reasons.append("Indeks tarkibi roʻyxati toʻliq emas")
    if scoring_mode != "v5":
        reasons.append("Maʼlumot sifati tekshiruvi faqat v5 rejimi uchun mavjud")

    # Never use the in-sample history as a gate for data completeness.
    # It is exposed separately in has_historical_support for diagnosis only.
    complete = current and fund and news and market and universe_complete and scoring_mode == "v5"
    if complete:
        tier = "DATA_COMPLETE"
    elif not current or not fund or not market or not universe_complete or not news or scoring_mode != "v5":
        tier = "INSUFFICIENT"
    else:
        tier = "RESEARCH_ONLY"
    return EvidenceAssessment(tier, tuple(reasons), current, fund, news, history, market)
