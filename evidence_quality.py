"""Evidence-quality classification: not a trading recommendation.

EVIDENCE_READY means required data is present, not that a strategy is
profitable or that any trade should be entered. This module has no side effects.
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
    def qualified(self) -> bool:
        """Data completeness only; never implies BUY or expected return."""
        return self.tier == "EVIDENCE_READY"


def finite(value: Any) -> Optional[float]:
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
                    universe_complete: bool = True) -> EvidenceAssessment:
    """Missing inputs are always unknown, never treated as favorable.

    Calendar days are an approximation, not an exchange-session calendar.
    An empty news feed is not evidence of absence of negative news.
    Historical in-sample profit factor does not establish predictive edge.
    """
    asof = asof or date.today()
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
    news = news_status == "ok"
    if not news:
        reasons.append("Yangilik olinmagan yoki sanali sarlavha yoʻq (empty — xavfsizlik isboti emas)")

    trades = finite(getattr(candidate, "bt_trades", None))
    pf = finite(getattr(candidate, "bt_profit_factor", None))
    history = bool(trades is not None and trades >= min_history_trades
                   and pf is not None and pf >= 0)
    if not history:
        reasons.append("Tarixiy sinov hajmi yoki hisobi yetarli emas")
    elif pf < 1:
        reasons.append("Tarixiy profit factor 1 dan past; ustunlik koʻrinmaydi")

    market = bool(market_data_ok)
    if not market:
        reasons.append("Bozor maʼlumotlari yetarli emas")
    if not universe_complete:
        reasons.append("Indeks tarkibi roʻyxati toʻliq emas")

    supported_history = bool(history and pf is not None and pf >= 1)
    complete = current and fund and news and supported_history and market and universe_complete
    if complete:
        tier = "EVIDENCE_READY"
    elif not current or not fund or not market or not universe_complete:
        tier = "INSUFFICIENT"
    else:
        tier = "RESEARCH_ONLY"
    return EvidenceAssessment(tier, tuple(reasons), current, fund, news, history, market)
