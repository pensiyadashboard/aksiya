"""TOP-10 kuzatuv ro'yxatining ma'lumot xarakteri va formatini testlash."""
from types import SimpleNamespace

import watchlist


def stock(ticker, score, **kw):
    data = dict(
        ticker=ticker, total_score=score, tech_score=score,
        close=100.0, price_date="2026-12-10", sector="Technology",
        rs_vs_spy_pct=4.0, fund_score=65.0, pe_ratio=18,
        rev_growth_pct=8.0, roe_pct=14.0, fund_ok=True,
        news_score=55, history_score=50, catalyst_note="Yangilik yo'q",
        news_status="ok", signal="KUZATUV", shares=0,
        decision_reason="tarixiy dalil zaif",
    )
    data.update(kw)
    return SimpleNamespace(**data)


def test_zero_paper_entries_still_shows_ranked_watchlist():
    candidates = [stock(f"T{i}", 70 + i) for i in range(12)]
    ranked = watchlist.rank_watchlist(candidates)
    assert len(ranked) == 10 and ranked[0].ticker == "T11"
    txt = "\n".join(watchlist.build_watchlist_messages(
        candidates, top_n=10, trade_count=0, scanned=500, shortlisted=50))
    assert "TOP 10 KUZATUV" in txt
    assert "PAPER savdo signali: 0" in txt
    assert "KUZATUV, xarid signali emas" in txt
    assert "T11" in txt and "T0" not in txt


def test_invalid_data_excluded_and_missing_fields_disclosed():
    candidates = [
        stock("A", 99, close=float("nan")),
        stock("B", 98, total_score=float("nan")),
        stock("C", 95, fund_ok=False, pe_ratio=None,
              news_status="error", decision_reason="fundamental ma'lumot yetarli emas"),
        stock("C", 70),
    ]
    ranked = watchlist.rank_watchlist(candidates)
    assert [c.ticker for c in ranked] == ["C"]
    text = "\n".join(watchlist.build_watchlist_messages(candidates))
    assert "to‘liq emas" in text
    assert "Yangiliklar: olinmadi" in text
    assert "fundamental ma&#x27;lumot" in text


def test_output_escaped_and_not_a_buy_recommendation():
    data = stock("AAPL", 99, sector="<script>boom</script>",
                 decision_reason="<b>BUY NOW</b>", catalyst_note="<tag>")
    out = "\n".join(watchlist.build_watchlist_messages([data]))
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "<b>BUY NOW</b>" not in out
    assert "XARID SIGNALI EMAS" in out


def test_empty_candidates_dont_fabricate_tickers():
    msgs = watchlist.build_watchlist_messages([], scanned=500)
    assert len(msgs) == 1
    assert "TOP 0" in msgs[0]
    assert "nomzodi topilmadi" in msgs[0]


def test_long_output_split_below_telegram_limit():
    candidates = [
        stock(f"X{i}", 99 - i,
              decision_reason=("risk va noaniqlik; " * 12),
              catalyst_note=("yangiliklar cheklangan; " * 6))
        for i in range(10)
    ]
    msgs = watchlist.build_watchlist_messages(candidates)
    assert len(msgs) > 1
    assert all(len(msg) < 3800 for msg in msgs)
    assert "X0" in msgs[0] and "X9" in msgs[-1]


def test_paper_ready_and_rejected_are_not_conflated():
    candidates = [stock("READY", 85, signal="KUCHLI KIRISH", shares=4),
                  stock("NOTREADY", 83, signal="KUZATUV", shares=0)]
    text = "\n".join(watchlist.build_watchlist_messages(candidates))
    assert "PAPER mezonlariga mos" in text
    assert "KUZATUV, xarid signali emas" in text


def test_pipeline_sends_watchlist_without_new_paper_orders(monkeypatch, tmp_path):
    """Zero signal =/= zero watchlist. PAPER journal still has no pending buy."""
    import base64
    import scanner
    import state_store
    from test_fail_closed_paths import _setup

    jpath, sent = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(scanner, "select_diversified_top", lambda *a, **k: [])
    signals = scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)
    assert signals == []
    assert any("KUZATUV AKSIYASI" in t for t, _ in sent)
    assert any("PAPER savdo signali: 0" in t for t, _ in sent)
    assert any("bugun shartlarga mos aksiya topilmadi" in t for t, _ in sent)
    key = base64.b64decode(__import__("os").environ["STATE_KEY"])
    journal = state_store.read(str(jpath), key, "journal")
    assert not any(e.get("status") == "pending" for e in journal["entries"])
