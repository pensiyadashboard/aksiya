"""Oddiy tekshiruvlar: python -m pytest -q (yoki python test_backtest.py)."""

import numpy as np
import pandas as pd

import backtest
import scanner


def test_vector_score_matches_scanner():
    pm = backtest.demo_price_map(n_days=400, n_stocks=5)
    spy = pm["SPY"]["Close"]
    for t in ("S00", "S01", "S02"):
        ind = scanner.compute_indicators(pm[t])
        rs = backtest.rolling_rs(ind["Close"], spy).fillna(0.0)
        high252 = ind["High"].rolling(252, min_periods=60).max()
        d52 = ((ind["Close"] - high252) / high252 * 100.0).round(1).fillna(0.0)
        vec = backtest.technical_score_series(ind, rs, d52)
        for i in range(210, len(ind), 7):
            row = ind.iloc[i]
            assert vec.iloc[i] == scanner.score_technical(row, rs_vs_spy=float(rs.iloc[i]), dist_52w=float(d52.iloc[i]))


def test_simulation_respects_limits():
    pm = backtest.demo_price_map(n_days=700, n_stocks=25)
    panel = backtest.build_panel(pm)
    p = backtest.Params(capital=10_000, top_n=5)
    res = backtest.simulate(panel, p)
    assert len(res.equity) > 100
    assert (res.equity > 0).all()
    # Bir vaqtda ochiq pozitsiyalar soni TOP_N dan oshmasligi kerak
    events = []
    for tr in res.trades:
        events.append((tr.entry_date, 1))
        events.append((tr.exit_date, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    open_cnt = peak = 0
    for _, d in events:
        open_cnt += d
        peak = max(peak, open_cnt)
    assert peak <= p.top_n


def test_allocate_portfolio_caps_capital():
    prices, funds = scanner.generate_demo_universe()
    cands = []
    for t, df in prices.items():
        if t in ("SPY", "QQQ"):
            continue
        last = scanner.compute_indicators(df).iloc[-1]
        cands.append(scanner.build_candidate(t, df, 80, 3.0, -2.0, last, funds[t], 10_000, 0.015, 1.0, 60, 2.0, 8))
    value, risk = scanner.allocate_portfolio(cands, 10_000, 1.0)
    assert value <= 10_000 + 1e-6
    assert risk <= 10_000 * scanner.MAX_PORTFOLIO_RISK_PCT + 1e-6


if __name__ == "__main__":
    test_vector_score_matches_scanner()
    test_simulation_respects_limits()
    test_allocate_portfolio_caps_capital()
    print("OK")
