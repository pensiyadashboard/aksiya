"""Evidence quality tests: no false confidence or signals from missing data."""
from datetime import date
from types import SimpleNamespace
import evidence_quality as eq

ASOF = date(2026, 12, 11)

def candidate(**changes):
    fields = dict(ticker="AAA", close=123.45, price_date="2026-12-10",
                  fund_ok=True, coverage=90.0, news_status="ok",
                  bt_trades=25, bt_profit_factor=1.20, bt_win_rate=50)
    fields.update(changes)
    return SimpleNamespace(**fields)

def test_data_complete_is_not_a_trade_recommendation():
    x = eq.assess_evidence(candidate(), asof=ASOF)
    assert x.tier == "DATA_COMPLETE" and x.data_complete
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

def test_empty_news_is_data_complete_but_not_positive_evidence():
    x = eq.assess_evidence(candidate(news_status="empty"), asof=ASOF)
    assert x.tier == "DATA_COMPLETE" and x.has_news
    assert any("ijobiy dalil emas" in r for r in x.reasons)
    for status in ("error", "", None):
        x = eq.assess_evidence(candidate(news_status=status), asof=ASOF)
        assert x.tier == "INSUFFICIENT" and not x.has_news

def test_history_is_diagnostic_only_never_qualification():
    for changes in ({"bt_trades": 3}, {"bt_profit_factor": 0.8},
                    {"bt_profit_factor": float("nan")}, {"bt_trades": None},
                    {"bt_profit_factor": 9.99}, {"bt_profit_factor": 1.0},
                    {"bt_win_rate": 39}):
        x = eq.assess_evidence(candidate(**changes), asof=ASOF)
        assert x.tier == "DATA_COMPLETE" and not x.has_historical_support
        assert any("ustunligi isbotlanmagan" in r for r in x.reasons)

def test_broken_market_or_universe_is_insufficient():
    c = candidate()
    assert eq.assess_evidence(c, asof=ASOF, market_data_ok=False).tier == "INSUFFICIENT"
    assert eq.assess_evidence(c, asof=ASOF, universe_complete=False).tier == "INSUFFICIENT"

def test_unknown_fields_fail_closed():
    x = eq.assess_evidence(SimpleNamespace(total_score=100), asof=ASOF)
    assert x.tier == "INSUFFICIENT"
    assert not x.data_complete and len(x.reasons) >= 3

def test_failed_news_does_not_get_promoted_if_score_high():
    x = eq.assess_evidence(candidate(news_status="error", total_score=100), asof=ASOF)
    assert x.tier == "INSUFFICIENT"

def test_boolean_price_and_pf_are_not_numbers():
    assert eq.finite(True) is None
    assert eq.assess_evidence(candidate(close=True), asof=ASOF).tier == "INSUFFICIENT"
    assert not eq.assess_evidence(candidate(bt_profit_factor=True), asof=ASOF).has_historical_support


def test_research_evidence_defaults_and_bad_market():
    x = eq.assess_evidence(candidate(), asof=ASOF)
    assert x.data_complete and x.tier == "DATA_COMPLETE"
    assert eq.assess_evidence(candidate(), asof=ASOF, universe_complete=False).tier == "INSUFFICIENT"

def test_non_v5_data_does_not_qualify_even_if_fields_present():
    result = eq.assess_evidence(candidate(), asof=ASOF, scoring_mode="v2")
    assert result.tier == "INSUFFICIENT"
    assert any("faqat v5" in r for r in result.reasons)


def test_missing_news_status_is_insufficient_not_research_only():
    assert eq.assess_evidence(candidate(news_status=None), asof=ASOF).tier == "INSUFFICIENT"
