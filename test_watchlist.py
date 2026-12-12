"""Only data-complete observations are published; never a trading recommendation."""
from datetime import date
from types import SimpleNamespace

import watchlist

ASOF = date(2026, 12, 11)


def stock(ticker="AAA", score=80, **changes):
    fields = {
        "ticker": ticker, "close": 112.34, "price_date": "2026-12-10",
        "total_score": score, "tech_score": 80, "sector": "Technology",
        "rs_vs_spy_pct": 3.5, "fund_score": 75,
        "fund_ok": True, "coverage": 90,
        "pe_ratio": 20, "rev_growth_pct": 12,
        "news_status": "empty", "catalyst_note": "",
        "bt_trades": 25, "bt_win_rate": 60, "bt_profit_factor": 1.4,
        "signal": "KUZATUV", "shares": 0,
        "decision_reason": "Tarixiy strategiya ustunligi isbotlanmagan",
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def ranked(candidates, top_n=10, **flags):
    opts = dict(asof=ASOF, market_data_ok=True, universe_complete=True)
    opts.update(flags)
    return watchlist.rank_watchlist(candidates, top_n=top_n, **opts)


def messages(candidates, top_n=10, **flags):
    opts = dict(asof=ASOF, market_data_ok=True, universe_complete=True)
    opts.update(flags)
    return watchlist.build_watchlist_messages(candidates, top_n=top_n, **opts)


def test_top10_is_maximum_not_quota():
    items = [stock(f"AA{i}", 70 + i) for i in range(12)]
    output = ranked(items)
    assert len(output) == 10
    assert output[0].ticker == "AA11"
    out = "\n".join(messages(items))
    assert "TOP 10" in out and "AA11" in out
    assert "AA0" not in out
    assert "foyda ehtimoli emas" in out


def test_only_good_data_enters_ranked_watchlist():
    items = [
        stock("FUND", 100, fund_ok=False, coverage=20),
        stock("STALE", 99, price_date="2026-12-01"),
        stock("NODATE", 98, price_date=""),
        stock("NEWS", 97, news_status="error"),
        stock("BAD", 96, close=float("nan")),
        stock("CLEAR", 80),
    ]
    assert [c.ticker for c in ranked(items)] == ["CLEAR"]
    out = "\n".join(messages(items))
    assert "CLEAR" in out and "FUND" not in out and "STALE" not in out
    assert "TOP 1" in out


def test_empty_feed_is_not_positive_and_is_not_penalized_for_no_headlines():
    out = "\n".join(messages([stock("QUIET", 99, news_status="empty")]))
    assert "QUIET" in out
    assert "ijobiy dalil emas" in out


def test_explicitly_no_paper_ready_label_even_when_candidate_flagged():
    out = "\n".join(messages([stock("UNUSED", 99, signal="KUCHLI KIRISH", shares=10)]))
    assert "PAPER mezonlariga mos" not in out
    assert "PAPER order emas" in out
    assert "foyda ehtimoli emas" in out


def test_scan_failure_or_degraded_returns_diagnostic_only():
    items = [stock("AAPL", 95)]
    for flags in ({"scan_failed": True}, {"degraded": True},
                  {"market_data_ok": False}, {"universe_complete": False}):
        out = "\n".join(messages(items, **flags))
        assert "BLOKLANDI" in out
        assert "AAPL" not in out and "USD" not in out


def test_default_market_and_universe_are_fail_closed():
    assert watchlist.rank_watchlist([stock("AAA")], asof=ASOF) == []
    assert "BLOKLANDI" in "\n".join(
        watchlist.build_watchlist_messages([stock("AAA")], asof=ASOF)
    )


def test_non_v5_is_diagnostic_not_a_ranked_list():
    assert ranked([stock("AAA")], scoring_mode="v1") == []
    assert "faqat V5" in "\n".join(messages([stock("AAA")], scoring_mode="v1"))


def test_invalid_duplicate_ticker_and_nonfinite_scores_are_excluded():
    items = [stock("AAA", 99), stock("AAA", 98),
             stock("<script>", 100), stock("NAN", float("nan")),
             stock("BBB", 70)]
    assert [c.ticker for c in ranked(items)] == ["AAA", "BBB"]


def test_html_escaping_limits_and_broker_urls():
    data = stock("BRK-B", 88, sector="<script>bad</script>",
                 catalyst_note="<script>" * 600,
                 decision_reason="<b>BUY</b>" * 900,
                 news_status="ok")
    out = "\n".join(messages([data]))
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "<b>BUY</b>" not in out
    assert "symbol=BRK.B" in out
    assert "quote/BRK-B" in out
    assert all(len(m) < 3500 for m in messages([data]))


def test_large_batch_is_split_under_telegram_limits():
    data = [stock(f"V{i}", 99 - i, news_status="ok",
                  catalyst_note="Long headline " * 100,
                  decision_reason="Risk " * 500) for i in range(10)]
    ms = messages(data)
    assert len(ms) >= 2
    assert all(len(m) <= 3500 for m in ms)


def test_all_incomplete_means_zero_not_filler_picks():
    data = [stock(f"X{i}", 99 - i, coverage=10, fund_ok=False) for i in range(20)]
    assert not ranked(data)
    out = "\n".join(messages(data))
    assert "TOP 0" in out and "nomzod topilmadi" in out


def test_research_only_format_does_not_mutate_orders_or_candidate():
    original = stock("SAFE", 98, shares=7, signal="KUCHLI KIRISH")
    before = vars(original).copy()
    _ = messages([original])
    assert vars(original) == before
    # A displayed research observation must never create or confirm a paper order.
    assert "PAPER order emas" in "\n".join(messages([original]))


def test_source_status_and_price_coverage_are_both_required():
    ok = {"sources": {"S&P 500": "ok (503)", "NASDAQ-100": "ok (101)"},
          "degraded": [], "fallback": False}
    assert watchlist.verified_source_coverage(ok, 518, 510)
    assert not watchlist.verified_source_coverage(ok, 518, 400)
    assert not watchlist.verified_source_coverage(ok, 518, 519)
    assert not watchlist.verified_source_coverage({}, 518, 510)
    assert not watchlist.verified_source_coverage(
        {"sources": {"NASDAQ-100": "to'liq emas (40)"}}, 100, 99
    )
    assert not watchlist.verified_source_coverage(
        {"sources": {"NASDAQ-100": "ok (101)"}, "degraded": ["NASDAQ-100"]}, 101, 100
    )
    assert not watchlist.verified_source_coverage(
        {"sources": {"NASDAQ-100": "ok (101)"}, "fallback": True}, 101, 100
    )


def test_blocked_message_explains_coverage():
    out = "\n".join(messages([], scanned=400, expected=518, universe_complete=False))
    assert "400/518" in out and "90%" in out


def test_full_risk_tail_and_pf_disclosure():
    out = "\n".join(messages([stock("AAA", decision_reason="Majburiy filtrlar o'tdi; " + "risk " * 200 + "FINAL_RISK")]))
    assert "FINAL_RISK" in out and "tarixiy PF" in out
    assert "Majburiy filtrlar o'tdi" not in out


def test_diagnostics_are_batched_not_one_message_per_ticker():
    # Claude review: 10 nomzod 17 ta alohida xabar berardi (Telegram 429 xavfi).
    long_reason = "earnings sanasi nomaʼlum yoki yaqin; tarixiy dalil zaif; " + "x" * 500
    cands = [stock(f"T{i}", score=90 - i, decision_reason=long_reason if i % 2 else
                   "Majburiy filtrlar o'tdi; keyingi sessiyada narxni qayta tekshiring") for i in range(12)]
    out = messages(cands)
    assert len(out) <= 5
    assert all(len(m) <= 4096 for m in out)
    joined = "\n".join(out)
    for i in range(10):
        assert f"T{i}:" in joined
    assert "T10:" not in joined and "T11:" not in joined  # TOP 10 dan tashqaridagilar diagnostikada ham yo'q


def test_huge_single_diagnostic_is_split_safely():
    out = messages([stock("AAA", decision_reason="<risk&> " * 2000 + "FINAL_RISK")])
    assert all(len(m) <= 4096 for m in out)
    joined = "".join(out)
    assert "FINAL_RISK" in joined and "<risk" not in joined.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "").replace("<a ", "").replace("</a>", "")


def test_worst_case_escaping_stays_under_telegram_limit():
    out = messages([stock("AAA", decision_reason="&" * 5000)])
    assert all(len(m) <= 4096 for m in out)


def test_continuation_identifies_ticker_across_message_boundary():
    out = messages([stock("AAA", decision_reason="&" * 5000 + "LAST_RISK")])
    risk_msgs = [m for m in out if "Batafsil diagnostika" in m]
    assert len(risk_msgs) > 1
    assert all("<b>AAA:</b>" in m for m in risk_msgs)
    assert "LAST_RISK" in "".join(out)
    assert all(len(m) <= 3500 for m in out)


def test_research_history_has_three_horizons_and_no_future_leakage():
    import pandas as pd
    dates = pd.bdate_range(end="2026-12-10", periods=800)
    frame = pd.DataFrame({"Close": [100+i*.1 for i in range(800)]}, index=dates)
    base = watchlist.historical_ranges(frame, "2026-12-10")
    assert set(base) == {5, 15, 60}
    assert base[60][0] == 13
    future = pd.DataFrame({"Close": [1000000.]}, index=pd.to_datetime(["2026-12-11"]))
    assert watchlist.historical_ranges(pd.concat([frame, future]), "2026-12-10") == base
    assert watchlist.historical_ranges(frame, "2026-12-11") == {}
    assert 60 not in watchlist.historical_ranges(frame.tail(300), "2026-12-10")
    assert all(0 < low <= mid <= high for _, low, mid, high in base.values())


def test_research_output_all_ten_no_order_and_html_safe():
    import pandas as pd
    dates = pd.bdate_range(end="2026-12-10", periods=800)
    frame = pd.DataFrame({"Close": [100+i*.1 for i in range(800)]}, index=dates)
    candidates = [stock(f"T{i}", 99-i, news_status="ok") for i in range(10)]
    before = [vars(c).copy() for c in candidates]
    histories = {c.ticker: frame for c in candidates}
    headlines = {c.ticker: ["<script>" * 100, "<script>" * 100, "Another headline"] for c in candidates}
    result = watchlist.build_research_messages(candidates, histories, headlines, {})
    out = "\n".join(result)
    assert all(f"<b>T{i}</b>" in out for i in range(10))
    assert all(len(m) <= 3500 for m in result)
    assert "3–5 kun" in out and "10–15 kun" in out and "60 kun" in out
    assert "prognoz emas" in out and "Shariat" in out and "Nomaʼlum" in out
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert [vars(c) for c in candidates] == before


def test_research_missing_history_and_sharia_status():
    out = watchlist.research_detail(stock("ABC"), halal="Tasdiqlangan")
    assert out.count("yetarli tarixiy namuna yoʻq") == 3
    assert "Tasdiqlangan" in out
    assert "validatsiya yoʻq" in out
