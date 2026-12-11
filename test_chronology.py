"""2B: kunlik xronologiya va bir nechta pozitsiya (backtest._simulate_bot).

- Bugungi chiqishdan tushgan pul bugungi yangi buyurtmaga ishlatilmaydi (chiqish kun ichida keyin bo'lishi mumkin).
- Bugun yopilgan tickerga bugun qayta kirilmaydi (kelajakdagi chiqishga tayanib).
- Kutilayotgan limit buyurtma pul va riskni zaxiralaydi.
- Ochilishdagi maqsad gapi kun ichidagi stopdan oldin.
- Paper va backtest zaxira qoidasi bitta funksiya.
"""
import numpy as np
import pandas as pd
import pytest

import backtest as bt
import engine
import paper_journal as pj

DATES = pd.bdate_range("2026-01-05", periods=12)  # 0=Du, 2=Ch, 4=Ju, 7=Ch, 9=Ju


def _panel(spec):
    """spec: {ticker: (rows[(o,h,l,c)], atr, ema, eligible_k_list)}"""
    tickers = sorted(spec)
    n = len(next(iter(spec.values()))[0])
    dates = DATES[:n]
    arr = {k: np.full((n, len(tickers)), np.nan) for k in ("o", "h", "l", "c", "atr", "ema")}
    elig = np.zeros((n, len(tickers)), bool)
    for j, t in enumerate(tickers):
        rows, atr, ema, ks = spec[t]
        a = np.array(rows, float)
        for col, key in enumerate(("o", "h", "l", "c")):
            arr[key][:, j] = a[:, col]
        arr["atr"][:, j], arr["ema"][:, j] = atr, ema
        for k in ks:
            elig[k, j] = True
    z = np.full((n, len(tickers)), 99.0)
    return bt.Panel(dates, tickers, arr["o"], arr["h"], arr["l"], arr["c"], arr["atr"], arr["ema"], z, z.copy(), z.copy(),
                    np.zeros((n, len(tickers))), elig, np.ones(n), np.zeros(n, bool), np.full(n, 100.0))


def _params(**kw):
    base = dict(min_score=0, warmup_days=1, signal_weekdays=(DATES[2].weekday(), DATES[4].weekday()),
                commission_pct=0.001, slippage_pct=0.0005, risk_includes_costs=True, risk_pct=1.0,
                max_portfolio_risk_pct=1.0, top_n=5)
    base.update(kw)
    return bt.Params(**base)


FLAT = (100.0, 100.5, 99.5, 100.0)


def test_same_day_exit_proceeds_not_reused():
    # A: Ch (2) kirish, butun pul; Ju (4) kun ichida stop. B (narx 500): Ju signali — pul ertaga bo'shaydi.
    a = [FLAT] * 4 + [(100.0, 100.2, 90.0, 91.0)] + [(91, 91.5, 90.5, 91)] * 5
    b = [(500.0, 501.0, 499.0, 500.0)] * 10
    panel = _panel({"A": (a, 10 / 3, 100.0, [1]), "B": (b, 10.0, 500.0, [3])})
    r = bt.simulate(panel, _params())
    assert [t.ticker for t in r.trades] == ["A"]
    assert r.skipped.get("budjet/pul yetmaydi") == 1
    # Eski simulyatsiya bu pulni shu kuni qayta ishlatardi.
    old = bt.simulate(panel, _params(bot_parity=False))
    assert "B" in {t.ticker for t in old.trades}


def test_no_same_day_reentry_after_exit():
    # A: Ch kirish, Ju stop; Ju signali ham A ni tanlaydi -> bugun qayta kirmaydi.
    a = [FLAT] * 4 + [(100.0, 100.2, 90.0, 91.0)] + [(91, 91.5, 90.5, 91)] * 5
    panel = _panel({"A": (a, 10 / 3, 100.0, [1, 3])})
    r = bt.simulate(panel, _params(risk_pct=0.01))
    assert [t.entry_date for t in r.trades] == [DATES[2]]


def test_pending_limit_reserves_cash():
    # A: limit (narx EMA dan uzoq), hech bajarilmaydi, lekin pulni band qiladi; B Ju kuni pul topolmaydi.
    a = [(110.0, 110.5, 109.8, 110.0)] * 10
    b = [(500.0, 501.0, 499.0, 500.0)] * 10
    panel = _panel({"A": (a, 10 / 3, 100.0, [1]), "B": (b, 10.0, 500.0, [3])})
    r = bt.simulate(panel, _params())
    assert not r.trades
    assert r.skipped.get("budjet/pul yetmaydi") == 1 and r.skipped.get("limit bajarilmadi") == 1


def test_portfolio_risk_includes_reserved_pending():
    a = [(110.0, 110.5, 109.8, 110.0)] * 10  # limit, bajarilmaydi
    b = [FLAT] * 10
    panel = _panel({"A": (a, 10 / 3, 100.0, [1]), "B": (b, 10 / 3, 100.0, [3])})
    p = _params(risk_pct=0.05, max_portfolio_risk_pct=0.05)  # bitta savdo butun portfel riskini oladi
    r = bt.simulate(panel, p)
    assert not r.trades and r.skipped.get("budjet/pul yetmaydi") == 1


def test_gap_target_before_intraday_stop():
    t = engine.OpenTrade(100.0, 95.0, 110.0, 105.0)
    assert engine.step_exit(t, 111.0, 112.0, 94.0, 95.0, first_day=False, max_hold=15) == (111.0, "maqsad (gap)")
    t = engine.OpenTrade(100.0, 95.0, 110.0, 105.0)  # eski tartib (historical_v5)
    assert engine.step_exit(t, 111.0, 112.0, 94.0, 95.0, first_day=False, max_hold=15,
                            gap_target_first=False) == (95.0, "stop")
    t = engine.OpenTrade(100.0, 95.0, 110.0, 105.0)  # noaniq kun ichida: stop avval
    assert engine.step_exit(t, 100.0, 112.0, 94.0, 95.0, first_day=False, max_hold=15) == (95.0, "stop")


def test_backtest_gap_target_first():
    a = [FLAT] * 3 + [(100.0, 100.5, 99.5, 100.0), (112.0, 113.0, 94.0, 96.0)] + [FLAT] * 5
    panel = _panel({"A": (a, 10 / 3, 100.0, [1])})
    r = bt.simulate(panel, _params(risk_pct=0.01))
    assert r.trades[0].reason == "maqsad (gap)" and r.trades[0].exit == pytest.approx(112.0 * (1 - 0.0005))


def test_reserve_rule_shared(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0005)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    for order, market in (("market", True), ("limit", False)):
        assert pj.order_reserve(100.0, 95.0, order) == pytest.approx(
            engine.order_reserve(100.0, 95.0, market, pj.costs(), pj.GAP_RESERVE_PCT))
    assert bt.Params().gap_reserve == pytest.approx(pj.GAP_RESERVE_PCT)


def test_market_gap_shrinks_to_reserve_like_paper(monkeypatch):
    # Ochilish +5% gap: dona zaxiraga sig'diriladi (paper bilan bir xil son).
    a = [FLAT] * 2 + [(105.0, 106.0, 104.5, 105.5)] + [FLAT] * 7
    panel = _panel({"A": (a, 10 / 3, 100.0, [1])})
    p = _params(risk_pct=0.01, slippage_pct=0.0005)
    r = bt.simulate(panel, p)
    tr = r.trades[0]
    entry, stop = 100.0, round(100.0 - 1.5 * 10 / 3, 2)
    cfg = p.engine_cfg()
    sig, _ = engine.size_position(entry, stop, p.capital * p.risk_pct, p.capital, cfg)
    cash_ps, risk_ps = engine.order_reserve(entry, stop, True, cfg.costs, p.gap_reserve)
    sig = min(sig, int(p.capital / cash_ps), int(p.capital * p.risk_pct / risk_ps))
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0005)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    monkeypatch.setattr(pj, "MIN_COMMISSION_USD", 0.0)
    e = {"signal_date": str(DATES[1].date()), "ticker": "A", "status": "pending", "order": "market", "close": 100.0,
         "entry": entry, "stop": stop, "breakeven": round(entry + 5, 2), "target": round(entry + 10, 2),
         "shares": sig, "reserved_cash": cash_ps * sig, "reserved_risk": risk_ps * sig}
    df = pd.DataFrame([a[2]], columns=["Open", "High", "Low", "Close"], index=[DATES[2]])
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    assert e["shares"] < sig and tr.shares == e["shares"]
