"""Evidence quality tests: no false confidence or signals from missing data."""
from datetime import date
from types import SimpleNamespace
import evidence_quality as eq

ASOF = date(2026, 12, 11)

def candidate(**changes):
    fields = dict(ticker="AAA", close=123.45, price_date="2026-12-10",
                  fund_ok=True, coverage=90.0, news_status="ok",
                  bt_trades=25, bt_profit_factor=1.20)
    fields.update(changes)
    return SimpleNamespace(**fields)

def test_full_evidence_is_not_a_trade_recommendation():
    x = eq.assess_evidence(candidate(), asof=ASOF)
    assert x.tier == "EVIDENCE_READY" and x.qualified
    assert not hasattr(x, "shares") and not hasattr(x, "buy")

def test_missing_and_stale_prices_fail_closed():
    for changes in ({"price_date": ""}, {"price_date": "2026-12-01"},
                    {"price_date": "2026-12-13"}, {"close": float("nan")},
                    {"close": 0}, {"price_date": "not-a-date"}):
        x = eq.assess_evidence(candidate(**changes), asof=ASOF)
        assert x.tier == "INSUFFICIENT" and not x.has_current_price

def test_missing_fundamentals_never_inherit_a_high_score():
    for changes in ({"fund_ok": False}, {"coverage": 74.9},
                    {"coverage": None}, {"coverage": float("inf")}):
        x = eq.assess_evidence(candidate(total_score=99, **changes), asof=ASOF)
        assert x.tier == "INSUFFICIENT" and not x.has_fundamentals

def test_empty_news_is_not_positive_evidence():
    for status in ("empty", "error", "", None):
        x = eq.assess_evidence(candidate(news_status=status), asof=ASOF)
        assert x.tier == "RESEARCH_ONLY" and not x.has_news

def test_history_weak_is_research_only():
    for changes in ({"bt_trades": 3}, {"bt_profit_factor": 0.8},
                    {"bt_profit_factor": float("nan")}, {"bt_trades": None}):
        x = eq.assess_evidence(candidate(**changes), asof=ASOF)
        assert x.tier == "RESEARCH_ONLY" and not x.qualified

def test_broken_market_or_universe_is_insufficient():
    c = candidate()
    assert eq.assess_evidence(c, asof=ASOF, market_data_ok=False).tier == "INSUFFICIENT"
    assert eq.assess_evidence(c, asof=ASOF, universe_complete=False).tier == "INSUFFICIENT"

def test_unknown_fields_fail_closed():
    x = eq.assess_evidence(SimpleNamespace(total_score=100), asof=ASOF)
    assert x.tier == "INSUFFICIENT"
    assert not x.qualified and len(x.reasons) >= 3

def test_incomplete_news_does_not_get_promoted_if_score_high():
    x = eq.assess_evidence(candidate(news_status="empty", total_score=100), asof=ASOF)
    assert x.tier == "RESEARCH_ONLY"
