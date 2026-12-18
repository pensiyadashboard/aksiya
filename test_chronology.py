"""2B: kunlik xronologiya va bir nechta pozitsiya (backtest._simulate_bot).

- Bugungi chiqishdan tushgan pul bugungi yangi buyurtmaga ishlatilmaydi (chiqish kun ichida keyin bo'lishi mumkin).
- Bugun yopilgan tickerga bugun qayta kirilmaydi (kelajakdagi chiqishga tayanib).
- Kutilayotgan limit buyurtma pul va riskni zaxiralaydi.
- Ochilishdagi maqsad gapi kun ichidagi stopdan oldin.
- Paper va backtest zaxira qoidasi bitta funksiya.
"""
from dataclasses import replace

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


def test_limit_cannot_fill_from_signal_day_bar():
    # k (=1) kuni past limitdan past, lekin buyurtma faqat i=2 dan faol; keyingi shamlar limitga tushmaydi.
    a = [FLAT, (110.0, 110.5, 95.0, 110.0)] + [(110.0, 110.5, 109.8, 110.0)] * 8
    panel = _panel({"A": (a, 10 / 3, 100.0, [1])})
    r = bt.simulate(panel, _params(risk_pct=0.01))
    assert not r.trades and r.skipped.get("limit bajarilmadi") == 1


def test_nan_bar_not_counted_for_limit_expiry_like_paper(monkeypatch):
    nan = (float("nan"),) * 4
    lim_bar = (110.0, 110.5, 109.8, 110.0)
    a = [FLAT, (110.0, 110.5, 109.5, 110.0), nan, lim_bar, lim_bar, (109.0, 109.5, 105.0, 106.0)] + [FLAT] * 4
    panel = _panel({"A": (a, 10 / 3, 100.0, [1])})
    r = bt.simulate(panel, _params(risk_pct=0.01))
    assert r.trades and r.trades[0].entry_date == DATES[5]  # NaN kun hisoblanmadi: 3-to'liq shamda bajarildi
    # paper jurnal ham xuddi shunday
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0005)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    limit = round(min(110.0, max(100 * 1.015, 110 - 0.15 * 10 / 3)), 2)
    e = {"signal_date": str(DATES[1].date()), "ticker": "A", "status": "pending", "order": "limit", "close": 110.0,
         "entry": limit, "stop": round(limit - 5, 2), "breakeven": round(limit + 5, 2), "target": round(limit + 10, 2),
         "shares": 5, "reserved_cash": 1e6, "reserved_risk": 1e6, "exit_rules": 2}
    df = pd.DataFrame(a[2:6], columns=["Open", "High", "Low", "Close"], index=DATES[2:6])
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    assert e["fill_date"] == str(DATES[5].date())


def test_min_commission_fits_opening_reserve():
    a = [FLAT] * 3 + [(100.5, 101.0, 99.9, 100.2)] * 7
    panel = _panel({"A": (a, 10 / 3, 100.0, [1])})
    p = _params(capital=1_000.0, risk_pct=1.0, min_commission=5.0)
    r = bt.simulate(panel, p)
    tr = r.trades[0]
    assert tr.entry * tr.shares + 5.0 <= p.capital + 1e-9
    assert r.equity.min() > 0


def test_exec_cost_stress_keeps_selection():
    pm = bt.demo_price_map(n_days=600, n_stocks=10, seed=4)
    panel = bt.build_panel(pm)
    base = bt.Params(commission_pct=0.001, slippage_pct=0.0005, risk_includes_costs=True, max_cost_risk=0.10)
    a, b = bt.simulate(panel, base), bt.simulate(panel, replace(base, exec_cost_mult=2.0))
    ka = [(t.ticker, t.entry_date) for t in a.trades]
    kb = [(t.ticker, t.entry_date) for t in b.trades]
    assert len(set(ka) & set(kb)) >= 0.9 * len(ka)  # tanlov deyarli bir xil (faqat naqd yo'li farq qiladi)
    fa = sum(t.fees / (t.entry * t.shares) for t in a.trades) / len(a.trades)
    fb = sum(t.fees / (t.entry * t.shares) for t in b.trades) / len(b.trades)
    assert fb == pytest.approx(2 * fa, rel=0.05)  # komissiya (notionalga nisbatan) 2 baravar


@pytest.mark.parametrize("seed", [1, 4, 7])
def test_exec_cost_stress_never_overdraws_cash(seed):
    # 2B real run: bot_2x da exposure > 1 (naqd manfiy) chiqqan edi — bajarilishda haqiqiy xarajat zaxiradan oshmasin.
    pm = bt.demo_price_map(n_days=600, n_stocks=12, seed=seed)
    panel = bt.build_panel(pm)
    p = bt.Params(commission_pct=0.001, slippage_pct=0.0005, risk_includes_costs=True, max_cost_risk=0.10,
                  bot_parity=True, exec_cost_mult=3.0, risk_pct=0.05, max_portfolio_risk_pct=0.5, min_score=0)
    r = bt.simulate(panel, p)
    assert r.exposure is not None and (r.exposure <= 1 + 1e-9).all()


def test_paper_old_entries_keep_old_exit_order():
    bars = pd.DataFrame([[112.0, 113.0, 94.0, 96.0]], columns=["Open", "High", "Low", "Close"],
                        index=[pd.Timestamp("2026-01-07")])
    base = {"signal_date": "2026-01-02", "ticker": "A", "status": "open", "order": "market", "close": 100.0,
            "entry": 100.0, "stop": 95.0, "breakeven": 105.0, "target": 110.0, "shares": 5, "fill": 100.0,
            "fill_date": "2026-01-05", "active_stop": 95.0, "held": 1, "last_bar": "2026-01-06",
            "reserved_cash": 1e4, "reserved_risk": 1e4}
    old, new = dict(base), dict(base, exit_rules=2)
    pj.update_outcomes({"version": 1, "entries": [old, new]}, {"A": bars})
    assert old["exit_reason"] == "stop" and new["exit_reason"] == "maqsad (gap)"
