"""2a review (2): buyurtma narxlari va backtest = paper jurnal bajarilish tengligi.

- Sotib olish limiti hech qachon limitdan qimmat bajarilmaydi (slippage limitgacha).
- Maqsad (sotish limiti) hech qachon maqsaddan arzon bajarilmaydi.
- Backtest bot bilan bir xil: darajalar signal narxidan, limit signaldan keyingi birinchi kundan faol,
  ochilish stopdan past bo'lsa bekor.
- Tasodifiy ssenariylarda backtest va paper jurnal bir xil kirish/chiqish narxi, kun va sababni beradi.
"""
import math
import random

import numpy as np
import pandas as pd
import pytest

import backtest as bt
import engine
import paper_journal as pj

SLIP, COMM, MINC = 0.0005, 0.001, 1.0


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def test_buy_limit_never_above_limit():
    c = engine.Costs(0.001, 0.0, SLIP)
    raw = engine.limit_fill(100.0, 103.0, 99.0)  # ochilish 103, kun ichida 99 -> limit 100
    assert raw == 100.0
    assert engine.buy_fill(raw, c, limit=100.0) == pytest.approx(100.0)
    # Ochilish limitdan past: ochilishda bajariladi, slippage limitgacha cheklanadi.
    assert engine.buy_fill(engine.limit_fill(100.0, 99.98, 99.5), c, limit=100.0) == pytest.approx(100.0)
    assert engine.buy_fill(engine.limit_fill(100.0, 98.0, 97.5), c, limit=100.0) == pytest.approx(98.0 * (1 + SLIP))
    # Market: to'liq slippage.
    assert engine.buy_fill(103.0, c) == pytest.approx(103.0 * (1 + SLIP))


def test_target_sell_limit_never_below_target():
    c = engine.Costs(0.001, 0.0, SLIP)
    assert engine.exit_fill(110.0, "maqsad", 110.0, c) == pytest.approx(110.0)
    assert engine.exit_fill(110.03, "maqsad (gap)", 110.0, c) == pytest.approx(110.0)  # 110.03*(1-s) < 110
    assert engine.exit_fill(115.0, "maqsad (gap)", 110.0, c) == pytest.approx(115.0 * (1 - SLIP))
    for reason in ("stop", "stop (gap)", "breakeven", "muddat", "stop (kirish kuni)"):
        assert engine.exit_fill(95.0, reason, 110.0, c) == pytest.approx(95.0 * (1 - SLIP))


# --------------------------------------------------------------------------- #
# Paper jurnal: ChatGPT so'ragan aniq misol (limit 100, ochilish 103, past 99)
# --------------------------------------------------------------------------- #
def _costs(monkeypatch, slip=SLIP, comm=COMM, minc=MINC):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", slip)
    monkeypatch.setattr(pj, "COMMISSION_PCT", comm)
    monkeypatch.setattr(pj, "MIN_COMMISSION_USD", minc)


def test_paper_limit_100_open_103_low_99(monkeypatch):
    _costs(monkeypatch)
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending", "order": "limit", "close": 104.0,
         "entry": 100.0, "stop": 95.0, "breakeven": 105.0, "target": 110.0, "shares": 10,
         "reserved_cash": 1e5, "reserved_risk": 1e5}
    df = pd.DataFrame([[103.0, 104.0, 99.0, 101.0], [101.0, 111.0, 100.5, 110.5]],
                      columns=["Open", "High", "Low", "Close"], index=pd.bdate_range("2026-01-05", periods=2))
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    assert e["fill"] <= 100.0 and e["fill"] == pytest.approx(100.0)
    assert e["exit_reason"] == "maqsad" and e["exit"] == pytest.approx(110.0)  # sotish limiti maqsaddan arzon emas
    fees = max(MINC, 100.0 * 10 * COMM) + max(MINC, 110.0 * 10 * COMM)  # komissiya alohida
    assert e["pnl"] == pytest.approx((110.0 - 100.0) * 10 - fees, abs=0.01)


# --------------------------------------------------------------------------- #
# Backtest: aniq misol va naqd buxgalteriyasi
# --------------------------------------------------------------------------- #
N_WARM = 3


def _panel(bars, close_k=100.0, ema=100.0, atr=10 / 3):
    rows = [(close_k, close_k + 0.5, close_k - 0.5, close_k)] * N_WARM + list(bars)
    dates = pd.bdate_range("2026-01-01", periods=len(rows))
    arr = np.array(rows, float)
    col = lambda k: arr[:, k:k + 1].copy()  # noqa: E731
    z = lambda v: np.full((len(rows), 1), v)  # noqa: E731
    panel = bt.Panel(dates, ["A"], col(0), col(1), col(2), col(3), z(atr), z(ema), z(99.0), z(99.0), z(99.0),
                     np.zeros((len(rows), 1)), np.zeros((len(rows), 1), bool), np.ones(len(rows)),
                     np.zeros(len(rows), bool), np.full(len(rows), 100.0))
    panel.eligible[N_WARM - 1, 0] = True
    return panel


def _params(panel, **kw):
    base = dict(min_score=0, warmup_days=1, signal_weekdays=(panel.dates[N_WARM].weekday(),),
                commission_pct=COMM, min_commission=MINC, slippage_pct=SLIP, risk_includes_costs=True)
    base.update(kw)
    return bt.Params(**base)


def test_backtest_limit_100_open_103_low_99():
    # limit = min(close, max(ema*1.015, close-0.15*atr)) = min(100.5, max(98.455, 100.0)) = 100.0
    close_k, atr = 100.5, 10 / 3
    ema = 97.0
    limit = min(close_k, max(ema * 1.015, close_k - 0.15 * atr))
    assert limit == pytest.approx(100.0)
    panel = _panel([(103.0, 104.0, 99.0, 101.0), (101.0, 106.0, 100.5, 105.5)] + [(105, 105.5, 104.5, 105)] * 20,
                   close_k=close_k, ema=ema, atr=atr)
    p = _params(panel)
    r = bt.simulate(panel, p)
    tr = r.trades[0]
    assert tr.entry <= limit + 1e-9 and tr.entry == pytest.approx(limit)
    assert tr.entry_date == panel.dates[N_WARM]  # limit signaldan keyingi birinchi kundan faol (paper kabi)
    # Naqd = boshlang'ich + Σpnl (komissiya alohida, slippage narxda).
    assert r.equity.iloc[-1] == pytest.approx(p.capital + sum(t.pnl for t in r.trades), abs=1e-6)


def test_backtest_target_exit_not_below_target():
    panel = _panel([(100.2, 100.8, 99.8, 100.5), (100.5, 111, 100.4, 110.8)] + [(110, 110.5, 109.5, 110)] * 20)
    r = bt.simulate(panel, _params(panel))
    tr = r.trades[0]
    target = 100.0 + 3.0 * 10 / 3  # signal kuni yopilishidan (bot kabi)
    assert tr.reason == "maqsad" and tr.exit == pytest.approx(target)


def test_backtest_levels_anchored_to_signal_close():
    # Ochilish 102 ga gap: stop skaner/paper kabi 100-5=95 da (ochilishdan 97 emas).
    panel = _panel([(102.0, 102.5, 96.5, 97.0), (97, 98, 94.5, 95)] + [(95, 95.5, 94.5, 95)] * 20)
    r = bt.simulate(panel, _params(panel))
    tr = r.trades[0]
    assert tr.exit == pytest.approx(95.0 * (1 - SLIP)) and tr.exit_date == panel.dates[N_WARM + 1]
    legacy = bt.simulate(panel, _params(panel, bot_parity=False))
    assert legacy.trades[0].exit_date == panel.dates[N_WARM]  # eski: stop 97 dan, kirish kuniyoq


def test_backtest_gap_below_stop_cancelled():
    panel = _panel([(94.0, 95.0, 93.0, 94.5)] + [(94, 94.5, 93.5, 94)] * 20)
    r = bt.simulate(panel, _params(panel))
    assert not r.trades and r.skipped.get("gap stopdan past") == 1


def test_paper_slippage_env_chain(monkeypatch):
    import importlib
    monkeypatch.setenv("SLIPPAGE_PCT", "0.2")
    monkeypatch.setenv("PAPER_SLIPPAGE_PCT", "0.05")
    try:
        m = importlib.reload(pj)
        assert m.SLIPPAGE_PCT == pytest.approx(0.002)
        assert engine.EngineConfig.from_env().costs.slippage_pct == pytest.approx(0.002)
    finally:
        monkeypatch.delenv("SLIPPAGE_PCT")
        monkeypatch.delenv("PAPER_SLIPPAGE_PCT")
        importlib.reload(pj)


# --------------------------------------------------------------------------- #
# Fuzz: backtest == paper (narx, kun, sabab) tasodifiy ssenariylarda
# --------------------------------------------------------------------------- #
def _scenario(rng: random.Random):
    atr = rng.uniform(2.0, 5.0)
    market = rng.random() < 0.5
    ema = 100.0 if market else 100.0 / 1.05
    bars, px = [], 100.0 + rng.uniform(-6, 6) * (rng.random() < 0.3)  # ba'zan gap
    for _ in range(24):
        o = px
        c = o + rng.gauss(0, atr * 0.6)
        h = max(o, c) + abs(rng.gauss(0, atr * 0.4))
        low = min(o, c) - abs(rng.gauss(0, atr * 0.4))
        bars.append((round(o, 2), round(h, 2), round(low, 2), round(c, 2)))
        px = c + rng.gauss(0, atr * 0.3) * (rng.random() < 0.3)
    return atr, ema, bars


def _bt_trade(atr, ema, bars):
    panel = _panel(bars, ema=ema, atr=atr)
    r = bt.simulate(panel, _params(panel, max_hold_days=15))
    if not r.trades:
        return None
    t = r.trades[0]
    off = list(panel.dates).index(t.entry_date) - N_WARM, list(panel.dates).index(t.exit_date) - N_WARM
    return off, round(t.entry, 6), round(t.exit, 6), t.reason.replace(" (kirish kuni)", "")


def _paper_trade(atr, ema, bars, monkeypatch):
    _costs(monkeypatch)
    close_k = 100.0
    dist = (close_k - ema) / ema * 100
    # Skaner kabi: limit va darajalar sentgacha yaxlitlanadi.
    entry = close_k if dist <= 2.0 else round(min(close_k, max(ema * 1.015, close_k - 0.15 * atr)), 2)
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending",
         "order": pj.order_type(entry, close_k), "close": close_k, "entry": entry, "stop": round(entry - 1.5 * atr, 2),
         "breakeven": round(entry + 1.5 * atr, 2), "target": round(entry + 3.0 * atr, 2), "shares": 10,
         "reserved_cash": 1e7, "reserved_risk": 1e7}
    idx = pd.bdate_range("2026-01-05", periods=len(bars))
    df = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"], index=idx)
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    if e["status"] != "closed":
        return None
    off = list(idx).index(pd.Timestamp(e["fill_date"])), list(idx).index(pd.Timestamp(e["exit_date"]))
    return off, round(e["fill"], 6), round(e["exit"], 6), e["exit_reason"].replace(" (kirish kuni)", "")


def test_fuzz_backtest_equals_paper(monkeypatch):
    rng = random.Random(20261211)
    checked = 0
    for _ in range(500):
        atr, ema, bars = _scenario(rng)
        b, p = _bt_trade(atr, ema, bars), _paper_trade(atr, ema, bars, monkeypatch)
        if b is not None and b[3] == "muddat" and p is None:
            continue  # oxirgi sham: backtest yopadi, paper ochiq qoladi
        assert (b is None) == (p is None), (bars[:3], b, p)
        if b is None:
            continue
        assert b[0] == p[0] and b[3] == p[3], (b, p)
        assert b[1] == pytest.approx(p[1], abs=1e-4) and b[2] == pytest.approx(p[2], abs=1e-4), (b, p)
        assert not math.isnan(b[1])
        checked += 1
    assert checked > 300


# --------------------------------------------------------------------------- #
# Demo ma'lumotda invariantlar (to'liq simulyatsiya, xarajatlar bilan)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scoring", ["v1", "v5"])
def test_demo_invariants(scoring):
    pm = bt.demo_price_map(n_days=700, n_stocks=15, seed=3)
    panel = bt.build_panel(pm, liquidity=engine.EngineConfig(min_dollar_volume=0.0))
    p = bt.Params(scoring=scoring, min_score=bt.default_min_score(scoring), commission_pct=COMM,
                  min_commission=MINC, slippage_pct=SLIP, risk_includes_costs=True, max_cost_risk=0.10)
    r = bt.simulate(panel, p)
    assert r.trades
    # Naqd buxgalteriyasi: oxirgi kapital = boshlang'ich + Σpnl (hamma pozitsiya yopilgan).
    assert r.equity.iloc[-1] == pytest.approx(p.capital + sum(t.pnl for t in r.trades), abs=1e-6)
    for t in r.trades:
        assert all(math.isfinite(x) for x in (t.entry, t.exit, t.pnl, t.r_multiple)) and t.shares > 0
        if t.reason in ("stop", "stop (kirish kuni)"):  # gapsiz stop: risk xarajatlar bilan <= 1R
            assert t.r_multiple >= -1.0 - 1e-6, t
        if t.reason == "maqsad":
            assert t.r_multiple > 0, t
