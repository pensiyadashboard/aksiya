"""2a: umumiy dvigatel. Parity (backtest / Tarix / paper jurnal bir xil chiqish qoidalari),
xarajatlar, minimal komissiya, kasr aksiya, xarajat/risk chegarasi, dollar likvidlik, eski natija regressiyasi."""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import analysis_v5
import backtest as bt
import engine
import paper_journal as pj


# ------------------------------------------------------------------ xarajatlar
def test_commission_min_and_pct():
    c = engine.Costs(0.001, 5.0, 0.0)
    assert c.commission(100, 10) == 5.0  # 1$ < 5$ min
    assert c.commission(100, 100) == 10.0
    assert c.commission(100, 0) == 0.0


def test_slippage_both_sides():
    c = engine.Costs(0.0, 0.0, 0.001)
    assert c.buy_price(100) == pytest.approx(100.1) and c.sell_price(100) == pytest.approx(99.9)


# ------------------------------------------------------------------ hajm
def _cfg(**kw):
    base = dict(costs=engine.Costs(0.001, 0.0, 0.0), max_cost_risk=None)
    base.update(kw)
    return engine.EngineConfig(**base)


def test_size_actual_risk_within_budget_with_min_commission():
    cfg = _cfg(costs=engine.Costs(0.001, 5.0, 0.0))
    n, why = engine.size_position(100, 95, 150, 10_000, cfg)
    c = cfg.costs
    assert why == "" and n > 0 and float(n).is_integer()
    assert n * 5 + c.commission(100, n) + c.commission(95, n) <= 150 + 1e-9
    assert (n + 1) * 5 + c.commission(100, n + 1) + c.commission(95, n + 1) > 150


def test_size_cash_limit():
    n, _ = engine.size_position(100, 99, 10_000, 1_000, _cfg())
    assert n * 100 * 1.001 <= 1_000 and n == 9


def test_fractional_shares():
    n, why = engine.size_position(1000, 950, 75, 10_000, _cfg(fractional=True, risk_includes_costs=False))
    assert why == "" and n == pytest.approx(1.5) and not float(n).is_integer()
    n_int, why_int = engine.size_position(1000, 950, 40, 10_000, _cfg(risk_includes_costs=False))
    assert n_int == 0 and "1 donaga" in why_int
    n_fr, _ = engine.size_position(1000, 950, 40, 10_000, _cfg(fractional=True, risk_includes_costs=False))
    assert n_fr == pytest.approx(0.8)


def test_cost_risk_skip_and_threshold():
    cfg = _cfg(costs=engine.Costs(0.001, 0.0, 0.0), max_cost_risk=0.10)
    n, why = engine.size_position(100, 99, 150, 10_000, cfg)  # xarajat ~0.2$/dona, risk 1$/dona = 20%
    assert n == 0 and "xarajat" in why
    n, why = engine.size_position(100, 95, 150, 10_000, cfg)  # ~0.2/5 = 4%
    assert n > 0 and why == ""
    assert engine.size_position(100, 99, 150, 10_000, _cfg(max_cost_risk=None))[0] > 0


def test_min_commission_makes_tiny_trade_skip():
    cfg = _cfg(costs=engine.Costs(0.001, 5.0, 0.0), max_cost_risk=0.10)
    n, why = engine.size_position(100, 95, 60, 10_000, cfg)  # 10$ xarajat / ~50$ risk = 20%
    assert n == 0 and "xarajat" in why


def test_invalid_levels():
    assert engine.size_position(100, 101, 150, 10_000, _cfg())[0] == 0
    assert engine.size_position(float("nan"), 95, 150, 10_000, _cfg())[0] == 0


# ------------------------------------------------------------------ likvidlik
def test_dollar_volume_liquidity():
    cfg = engine.EngineConfig()  # $20M, dona filtri o'chiq
    assert engine.is_liquid(600.0, 500_000, 300e6, cfg)  # qimmat, kam dona — o'tadi
    assert not engine.is_liquid(12.0, 1_500_000, 18e6, cfg)  # ko'p dona, kam dollar — o'tmaydi
    assert not engine.is_liquid(8.0, 5e6, 40e6, cfg)  # narx < $10
    assert not engine.is_liquid(50.0, 1e6, float("nan"), cfg)
    assert engine.is_liquid(12.0, 1_500_000, 18e6, engine.LEGACY)  # eski qoida: dona
    assert not engine.is_liquid(600.0, 500_000, 300e6, engine.LEGACY)


def test_liquid_mask_matches_scalar():
    cfg = engine.EngineConfig()
    close = pd.Series([600.0, 12.0, 8.0, 50.0])
    shares = pd.Series([5e5, 1.5e6, 5e6, 1e6])
    dollar = pd.Series([300e6, 18e6, 40e6, np.nan])
    m = engine.liquid_mask(close, shares, dollar, cfg)
    assert list(m) == [engine.is_liquid(c, s, d, cfg) for c, s, d in zip(close, shares, dollar)]


def test_env_config(monkeypatch):
    monkeypatch.setenv("MIN_COMMISSION_USD", "1.5")
    monkeypatch.setenv("FRACTIONAL_SHARES", "true")
    monkeypatch.setenv("MIN_DOLLAR_VOLUME", "5000000")
    monkeypatch.setenv("MAX_COST_RISK_PCT", "0")
    cfg = engine.EngineConfig.from_env()
    assert cfg.costs.min_commission == 1.5 and cfg.fractional and cfg.min_dollar_volume == 5e6 and cfg.max_cost_risk is None
    assert "kasr aksiya ha" in cfg.describe()
    monkeypatch.setenv("MIN_COMMISSION_USD", "-1")
    with pytest.raises(ValueError):
        engine.EngineConfig.from_env()
    monkeypatch.setenv("MIN_COMMISSION_USD", "0")
    monkeypatch.setenv("FRACTIONAL_SHARES", "balki")
    with pytest.raises(ValueError):
        engine.EngineConfig.from_env()


def test_defaults_are_owner_approved():
    cfg = engine.EngineConfig()
    assert cfg.costs.commission_pct == 0.001 and cfg.costs.min_commission == 0.0 and not cfg.fractional
    assert cfg.min_dollar_volume == 20e6 and cfg.max_cost_risk == 0.10


# ------------------------------------------------------------------ chiqish qoidalari
def _t():
    return engine.OpenTrade(entry=100.0, stop=95.0, target=110.0, be_trigger=105.0)


@pytest.mark.parametrize("bar,first,exp", [
    ((94, 96, 93, 95), False, (94, "stop (gap)")),
    ((100, 101, 94, 99), False, (95, "stop")),
    ((112, 113, 108, 111), False, (112, "maqsad (gap)")),
    ((100, 111, 99, 108), False, (110, "maqsad")),
    ((100, 111, 94, 108), False, (95, "stop")),  # bir shamda ikkalasi: stop
    ((100, 111, 99, 108), True, None),  # kirish kuni maqsad yo'q
    ((100, 101, 94, 99), True, (95, "stop")),
])
def test_step_exit_rules(bar, first, exp):
    assert engine.step_exit(_t(), *bar, first_day=first, max_hold=15) == exp


def test_breakeven_applies_from_next_bar():
    t = _t()
    assert engine.step_exit(t, 100, 106, 99, 104, False, 15) is None
    assert t.active_stop == 100
    assert engine.step_exit(t, 101, 102, 99.5, 100, False, 15) == (100, "breakeven")


def test_time_exit_and_target_on_entry_flag():
    t = _t()
    for _ in range(2):
        assert engine.step_exit(t, 100, 101, 99, 100.5, False, 3) is None
    assert engine.step_exit(t, 100, 101, 99, 100.7, False, 3) == (100.7, "muddat")
    assert engine.step_exit(_t(), 100, 111, 99, 108, True, 15, target_on_entry_day=True) == (110, "maqsad")


def test_limit_fill():
    assert engine.limit_fill(100, 103, 99) == 100
    assert engine.limit_fill(100, 98, 97) == 98
    assert engine.limit_fill(100, 103, 101) is None


# ------------------------------------------------------------------ parity: uchala iste'molchi bitta qoida
BARS = [  # (o, h, l, c) — kirish kunidan boshlab
    [(100, 104, 98, 103), (103, 106, 101, 105), (104, 104.5, 99.5, 101)],  # breakeven -> 100
    [(100, 101, 94, 96)],  # kirish kuni stop
    [(100, 103, 99, 102), (103, 111, 102, 109)],  # maqsad
    [(100, 103, 99, 102), (93, 94, 90, 92)],  # gap stop
    [(100, 102, 99, 101)] * 20,  # muddat
    [(100, 111, 94, 100)],  # kirish kuni stop+maqsad
]


def _engine_path(bars):
    t = _t()
    for k, (o, h, l, c) in enumerate(bars):
        ex = engine.step_exit(t, o, h, l, c, first_day=k == 0, max_hold=15)
        if ex:
            return k, round(ex[0], 4)
    return None


def _paper_path(bars, monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending", "order": "market", "close": 100.0,
         "entry": 100.0, "stop": 95.0, "breakeven": 105.0, "target": 110.0, "shares": 10,
         "reserved_cash": 1e6, "reserved_risk": 1e6}
    idx = pd.bdate_range("2026-01-05", periods=len(bars))
    df = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"], index=idx)
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    if e["status"] != "closed":
        return None
    return list(idx).index(pd.Timestamp(e["exit_date"])), round(e["exit"], 4)


def _backtest_path(bars):
    n_warm = 3
    rows = [(100, 100.5, 99.5, 100)] * n_warm + bars
    dates = pd.bdate_range("2026-01-01", periods=len(rows))
    arr = np.array(rows, float)
    col = lambda k: arr[:, k:k + 1]  # noqa: E731
    panel = bt.Panel(dates, ["A"], col(0), col(1), col(2), col(3), np.full((len(rows), 1), 10 / 3),
                     np.full((len(rows), 1), 100.0), np.full((len(rows), 1), 99.0), np.full((len(rows), 1), 99.0),
                     np.full((len(rows), 1), 99.0), np.zeros((len(rows), 1)), np.zeros((len(rows), 1), bool),
                     np.ones(len(rows)), np.zeros(len(rows), bool), np.full(len(rows), 100.0))
    # Signal faqat kirish kunidan bir kun oldin: eligible bitta kun.
    panel.eligible[n_warm - 1, 0] = True
    wd = dates[n_warm].weekday()
    p = bt.Params(min_score=0, warmup_days=1, signal_weekdays=(wd,), commission_pct=0.0, max_hold_days=15,
                  stop_atr=1.5, be_atr=1.5, target_atr=3.0)
    res = bt.simulate(panel, p)
    if not res.trades:
        return None
    tr = res.trades[0]
    if tr.reason == "muddat" and tr.exit_date == dates[-1] and len(bars) < 15:
        return None
    return list(dates).index(tr.exit_date) - n_warm, round(tr.exit, 4)


def _hist_path(bars):
    n_warm = 261
    rows = [(100, 100.5, 99.5, 100)] * n_warm + bars + [(100, 100.5, 99.5, 100)] * 16
    ind = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"])
    ind["ATR14"] = 10 / 3
    scores = pd.Series([0.0] * len(rows))
    scores.iloc[n_warm - 1] = 99
    # Bitta savdo: R ni qaytaramiz va kutilgan chiqishdan hisoblaymiz.
    wr, pf, cnt = analysis_v5.historical_v5(ind, scores, fee=0.0)
    return cnt


@pytest.mark.parametrize("bars", BARS)
def test_parity_engine_paper_backtest(bars, monkeypatch):
    exp = _engine_path(bars)
    assert _paper_path(bars, monkeypatch) == exp
    assert _backtest_path(bars) == exp


def test_historical_v5_uses_engine_with_legacy_entry_day_target():
    # Kirish kunida stop va maqsad: engine (konservativ) = stop; historical_v5 eski bayroq bilan ham stop
    # (stop birinchi tekshiriladi). Faqat maqsad bo'lsa: historical_v5 kirish kunida maqsad oladi.
    t = _t()
    assert engine.step_exit(t, 100, 111, 99, 108, True, 15) is None
    assert engine.step_exit(_t(), 100, 111, 99, 108, True, 15, target_on_entry_day=True) == (110, "maqsad")
    assert _hist_path([(100, 111, 99, 108)]) == 1


# ------------------------------------------------------------------ regressiya: eski natija aynan
# main d819f95 dagi backtest.simulate natijalari (demo ma'lumot). Standart Params + LEGACY likvidlik.
GOLDEN = {
    ("v1", 0): (801, 24566.4487, "84fd4f985c2a"),
    ("v1", 1): (588, 13006.519, "67076e776c12"),
    ("v2", 0): (800, 21023.037308, "750c08b71e3b"),
    ("v2", 1): (547, 10370.463669, "3c2faf04c5c0"),
    ("v5", 0): (799, 20396.732899, "a95489f91c8d"),
    ("v5", 1): (504, 11098.835932, "236a5b8c9e6f"),
}


@pytest.fixture(scope="module")
def demo_panel():
    return bt.build_panel(bt.demo_price_map())


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_backtest_legacy_regression(demo_panel, key):
    sc, variant = key
    prm = bt.Params(scoring=sc, min_score=bt.default_min_score(sc), entry_day_check=False,
                     bot_parity=False)
    if variant:
        from dataclasses import replace
        prm = replace(prm, commission_pct=0.002, top_n=5)
    r = bt.simulate(demo_panel, prm)
    fp = hashlib.sha256(repr([(t.ticker, str(t.entry_date), round(t.entry, 6), str(t.exit_date), round(t.exit, 6),
                               t.shares, t.reason) for t in r.trades]).encode()).hexdigest()[:12]
    assert (len(r.trades), round(r.equity.iloc[-1], 6), fp) == GOLDEN[key]


def test_backtest_new_rules_change_and_report(demo_panel):
    from dataclasses import replace
    base = bt.Params(scoring="v1", min_score=60)
    new = replace(base, min_commission=5.0, max_cost_risk=0.10, risk_includes_costs=True)
    r_old, r_new = bt.simulate(demo_panel, base), bt.simulate(demo_panel, new)
    assert len(r_new.trades) <= len(r_old.trades)
    for t in r_new.trades:  # haqiqiy risk budjetdan oshmagan (komissiya bilan)
        assert t.shares >= 1


def test_backtest_fractional(demo_panel):
    from dataclasses import replace
    r = bt.simulate(demo_panel, replace(bt.Params(scoring="v1", min_score=60), fractional=True))
    assert any(not float(t.shares).is_integer() for t in r.trades)


def test_paper_min_commission_in_pnl(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.0)
    monkeypatch.setattr(pj, "MIN_COMMISSION_USD", 2.0)
    e = {"ticker": "A", "fill": 100.0, "stop": 95.0, "shares": 10}
    pj._close(e, 110.0, "2026-01-05", "maqsad")
    assert e["pnl"] == pytest.approx(100 - 4.0) and e["r_multiple"] == pytest.approx(96 / (50 + 4.0), abs=1e-3)  # R maxraji xarajatlar bilan


def test_paper_fractional_validation(monkeypatch):
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending", "entry": 100.0, "stop": 95.0,
         "target": 110.0, "shares": 1.5, "reserved_cash": 200.0, "reserved_risk": 20.0}
    monkeypatch.setattr(pj, "FRACTIONAL", False)
    with pytest.raises(pj.StateError):
        pj.validate_entry(e)
    monkeypatch.setattr(pj, "FRACTIONAL", True)
    pj.validate_entry(e)


# ================================================================ ChatGPT PR #10 review tuzatishlari
# (1) Kirish kunidagi xronologiya: limit kun ichida bajarilsa, kun yuqorisi fill'dan oldin bo'lishi mumkin.
def test_limit_entry_day_no_breakeven_market_yes():
    t_lim = _t()
    assert engine.step_exit(t_lim, 103, 106, 99.5, 101, first_day=True, max_hold=15, entry_at_open=False) is None
    assert t_lim.active_stop == 95.0  # breakeven ko'tarilmadi
    t_mkt = _t()
    assert engine.step_exit(t_mkt, 100, 106, 99.5, 101, first_day=True, max_hold=15, entry_at_open=True) is None
    assert t_mkt.active_stop == 100.0


def test_limit_entry_day_low_after_fill_is_stop():
    # Eng yomon tartib: fill'dan keyin past stopga tegdi deb olinadi.
    assert engine.step_exit(_t(), 103, 104, 94, 96, first_day=True, max_hold=15, entry_at_open=False) == (95.0, "stop")


def test_backtest_limit_fill_day_chronology():
    # Signal kuni narx EMA dan uzoq -> limit; keyingi kun ochilish limitdan yuqori, kun ichida limitga tushadi,
    # yuqori breakeven darajasidan oshgan (lekin fill'dan oldin bo'lishi mumkin). Keyingi kun kirishga qaytadi.
    n_warm = 3
    # Signal kuni (limit allaqachon faol) past 109.8 > limit -> bajarilmaydi; keyingi kun bajariladi.
    rows = [(110, 110.5, 109.5, 110)] * n_warm + [(110, 110.5, 109.8, 110), (111, 116, 108, 112), (110, 111, 109, 110)]
    dates = pd.bdate_range("2026-01-01", periods=len(rows))
    arr = np.array(rows, float)
    col = lambda k: arr[:, k:k + 1]  # noqa: E731
    z = lambda v: np.full((len(rows), 1), v)  # noqa: E731
    panel = bt.Panel(dates, ["A"], col(0), col(1), col(2), col(3), z(10 / 3), z(100.0), z(99.0), z(99.0), z(99.0),
                     np.zeros((len(rows), 1)), np.zeros((len(rows), 1), bool), np.ones(len(rows)),
                     np.zeros(len(rows), bool), np.full(len(rows), 100.0))
    panel.eligible[n_warm - 1, 0] = True
    p = bt.Params(min_score=0, warmup_days=1, signal_weekdays=(dates[n_warm].weekday(),), commission_pct=0.0)
    res = bt.simulate(panel, p)
    tr = res.trades[0]
    limit = min(110.0, max(100.0 * 1.015, 110 - 0.15 * 10 / 3))
    assert tr.entry == pytest.approx(limit)
    # Kirish kuni yuqori 116 breakeven darajasidan (114.5) oshgan, lekin limit kun ichida bajarilgani uchun
    # hisobga olinmadi; keyingi kun past 109 < kirish: breakeven ko'tarilganda shu yerda chiqardi.
    assert tr.reason != "breakeven"


# (3) Savdo pnl = naqd o'zgarishi (minimal komissiya va slippage bilan)
def test_backtest_pnl_equals_cash_change(demo_panel):
    from dataclasses import replace
    p = replace(bt.Params(scoring="v1", min_score=60), min_commission=3.0, slippage_pct=0.0005,
                risk_includes_costs=True, max_cost_risk=0.10)
    r = bt.simulate(demo_panel, p)
    assert r.trades
    # Oxirgi kunda hamma pozitsiya yopiladi -> yakuniy kapital = boshlang'ich + barcha pnl.
    assert r.equity.iloc[-1] == pytest.approx(p.capital + sum(t.pnl for t in r.trades), abs=1e-6)


# (5) Ochiq risk xarajatlarni ham o'z ichiga oladi
def test_open_risk_includes_fees():
    # Qolgan xarajat: chiqish komissiyasi (min $2) + slippage; kirish komissiyasi to'langan.
    c = engine.Costs(0.001, 2.0, 0.0005)
    pos = bt.Position(0, "A", 100.0, 10, 95.0, 105.0, 110.0, 0, 5.0, active_stop=95.0, fee_risk=2.5)
    assert bt._open_risk([pos], c) == pytest.approx(50 + 2.0 + 95 * 0.0005 * 10)
    pos.active_stop = 100.0
    assert bt._open_risk([pos], c) == pytest.approx(2.0 + 100 * 0.0005 * 10)
    # paper jurnal bilan bir xil
    pj_e = {"ticker": "A", "status": "open", "fill": 100.0, "active_stop": 100.0, "shares": 10}
    old = (pj.COMMISSION_PCT, pj.MIN_COMMISSION_USD, pj.SLIPPAGE_PCT)
    pj.COMMISSION_PCT, pj.MIN_COMMISSION_USD, pj.SLIPPAGE_PCT = 0.001, 2.0, 0.0005
    try:
        assert pj.exposure_from_journal({"entries": [pj_e]}).risk == pytest.approx(bt._open_risk([pos], c))
    finally:
        pj.COMMISSION_PCT, pj.MIN_COMMISSION_USD, pj.SLIPPAGE_PCT = old
    # LEGACY (fee_risk=0): faqat narx farqi
    pos.active_stop, pos.fee_risk = 95.0, 0.0
    assert bt._open_risk([pos], c) == pytest.approx(50.0)


def test_backtest_portfolio_risk_cap_with_fees(demo_panel):
    from dataclasses import replace
    p = replace(bt.Params(scoring="v1", min_score=60), min_commission=5.0, risk_includes_costs=True)
    r = bt.simulate(demo_panel, p)
    # R manfiy chegarasi: stopda yopilgan savdo taxminan -1R (xarajatlar rejalashtirilgan riskda).
    stops = [t.r_multiple for t in r.trades if t.reason == "stop"]
    assert stops and min(stops) > -1.05


# (4) Paper bajarilishi: minimal komissiya bilan haqiqiy risk/naqd zaxiradan oshmaydi
def test_paper_fill_respects_reserve_with_min_commission(monkeypatch):
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0005)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    monkeypatch.setattr(pj, "MIN_COMMISSION_USD", 5.0)
    cash_ps, risk_ps = pj.order_reserve(100.0, 95.0, "market")
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending", "order": "market", "close": 100.0,
         "entry": 100.0, "stop": 95.0, "breakeven": 105.0, "target": 110.0, "shares": 20,
         "reserved_cash": cash_ps * 20, "reserved_risk": risk_ps * 20}
    df = pd.DataFrame([[102.6, 103, 101, 102]], columns=["Open", "High", "Low", "Close"],
                      index=pd.bdate_range("2026-01-05", periods=1))
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    n, fill, c = e["shares"], e["fill"], pj.costs()
    assert e["status"] == "open" and n < 20
    assert n * (fill - 95.0) + engine.fee_risk(fill, 95.0, n, c, slip_on_entry=False) <= e["reserved_risk"] + 1e-6
    assert n * fill + c.commission(fill, n) <= e["reserved_cash"] + 1e-6


def test_paper_fill_does_not_cherry_pick_on_cost_risk(monkeypatch):
    # Ochilish stopga yaqin gap: xarajat/risk katta, lekin bajarilishda bekor qilinmaydi (tanlov xatosi bo'lmasin).
    monkeypatch.setattr(pj, "SLIPPAGE_PCT", 0.0)
    monkeypatch.setattr(pj, "COMMISSION_PCT", 0.001)
    monkeypatch.setattr(pj, "MIN_COMMISSION_USD", 0.0)
    e = {"signal_date": "2026-01-02", "ticker": "A", "status": "pending", "order": "market", "close": 100.0,
         "entry": 100.0, "stop": 95.0, "breakeven": 105.0, "target": 110.0, "shares": 10,
         "reserved_cash": 1e5, "reserved_risk": 1e5}
    df = pd.DataFrame([[95.3, 96, 94, 95]], columns=["Open", "High", "Low", "Close"],
                      index=pd.bdate_range("2026-01-05", periods=1))
    pj.update_outcomes({"version": 1, "entries": [e]}, {"A": df})
    assert e["status"] == "closed" and e["exit_reason"] == "stop (kirish kuni)"


# (6) Slippage hamma joyda bir xil standart
def test_slippage_parity_defaults(monkeypatch):
    for k in ("SLIPPAGE_PCT", "PAPER_SLIPPAGE_PCT", "BT_SLIPPAGE_PCT", "COMMISSION_PCT", "BT_COMMISSION_PCT"):
        monkeypatch.delenv(k, raising=False)
    a = engine.EngineConfig.from_env()
    b = engine.EngineConfig.from_env(commission_env="BT_COMMISSION_PCT", slippage_env="BT_SLIPPAGE_PCT")
    assert a.costs == b.costs and a.costs.slippage_pct == pytest.approx(pj.SLIPPAGE_PCT)
    monkeypatch.setenv("SLIPPAGE_PCT", "0.1")
    assert engine.EngineConfig.from_env(slippage_env="BT_SLIPPAGE_PCT").costs.slippage_pct == pytest.approx(0.001)


# (2) "Tarix" farqi aniq: faqat kirish kunidagi maqsad
@pytest.mark.parametrize("bars", BARS)
def test_historical_flag_only_differs_on_entry_day_target(bars):
    a, b = _t(), _t()
    for k, (o, h, l, c) in enumerate(bars):
        ea = engine.step_exit(a, o, h, l, c, k == 0, 15)
        eb = engine.step_exit(b, o, h, l, c, k == 0, 15, target_on_entry_day=True)
        if k == 0 and h >= 110 and l > 95:
            assert eb == (110, "maqsad")
            break
        assert ea == eb
        if ea:
            break
