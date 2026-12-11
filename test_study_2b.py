"""2B tadqiqot skripti: qayta tiklanuvchanlik, kelajak ma'lumoti yo'qligi, ko'rsatkichlar."""
import numpy as np
import pandas as pd
import pytest

from dataclasses import replace

import backtest as bt
import study_2b as st


def _pm(n_days=700, n_stocks=8):
    return bt.demo_price_map(n_days=n_days, n_stocks=n_stocks, seed=5)


def test_frozen_roundtrip_and_hash_stable(tmp_path):
    pm = _pm(400, 4)
    h1 = st.save_frozen(pm, str(tmp_path / "a.csv.gz"))
    h2 = st.save_frozen(pm, str(tmp_path / "b.csv.gz"))
    assert h1 == h2 and (tmp_path / "a.csv.gz").read_bytes() == (tmp_path / "b.csv.gz").read_bytes()
    back, h3 = st.load_frozen(str(tmp_path / "a.csv.gz"))
    assert h3 == h1 and sorted(back) == sorted(pm)
    for t in pm:
        np.testing.assert_allclose(back[t].to_numpy(), pm[t][st.PRICE_COLS].to_numpy(), rtol=0, atol=5e-7)


def test_panel_has_no_lookahead():
    """Panel T kungacha ma'lumot bilan va to'liq ma'lumot bilan T gacha bir xil (indikator/ball/rejim sababiy)."""
    pm = _pm()
    full = bt.build_panel(pm)
    T = 520
    cut = {t: df.iloc[:T] for t, df in pm.items()}
    part = bt.build_panel(cut)
    for k in ("atr", "ema20", "score", "score_v2", "score_v5", "rs"):
        np.testing.assert_allclose(getattr(part, k), getattr(full, k)[:T], equal_nan=True, err_msg=k)
    for k in ("eligible", "regime_mult", "bear"):
        np.testing.assert_array_equal(getattr(part, k), getattr(full, k)[:T], err_msg=k)


def test_simulation_ignores_future_bars():
    pm = _pm()
    panel = bt.build_panel(pm)
    p = bt.Params(commission_pct=0.001, slippage_pct=0.0005, risk_includes_costs=True)
    T = 560
    a = bt.simulate(st.panel_slice(panel, T), p)
    b = bt.simulate(panel, p)
    # T-1 gacha kapital bir xil (oxirgi kunda majburiy yopish farqi T-1 da).
    np.testing.assert_allclose(a.equity.iloc[:-1].to_numpy(), b.equity.iloc[:len(a.equity) - 1].to_numpy())


def test_exposure_matched_benchmark():
    idx = pd.bdate_range("2024-01-01", periods=5)
    spy = pd.Series([100, 110, 99, 105, 105], index=idx, dtype=float)
    one = st.exposure_matched(spy, pd.Series(1.0, index=idx), 100.0)
    np.testing.assert_allclose(one.to_numpy(), spy.to_numpy())
    zero = st.exposure_matched(spy, pd.Series(0.0, index=idx), 100.0)
    np.testing.assert_allclose(zero.to_numpy(), 100.0)
    half = st.exposure_matched(spy, pd.Series(0.5, index=idx), 100.0)
    assert half.iloc[1] == pytest.approx(105.0)  # oldingi kun exposure 0.5 * 10%


def test_partial_years_flagged():
    idx = pd.bdate_range("2021-03-01", "2026-12-11")
    assert st.partial_years(idx) == [2021, 2026]


def test_study_demo_smoke(tmp_path, monkeypatch):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(k, raising=False)
    sent = []
    monkeypatch.setattr(bt, "send_to_telegram", lambda *a, **k: sent.append(a))
    out = st.main(["--demo", "--no-wf", "--scorings", "v1", "--out", str(tmp_path)])
    assert not sent  # Telegram'ga hech narsa
    for mode in st.MODES:
        assert all(out["runs"]["v1"][mode]["checks"].values()), mode
    assert (tmp_path / "report.md").exists() and (tmp_path / "manifest.json").exists()
    assert "DEMO" in out["manifest"]["source"]


def test_random_baseline_deterministic_and_score_free():
    panel = bt.build_panel(_pm())
    p = bt.Params(commission_pct=0.001, slippage_pct=0.0005, risk_includes_costs=True, random_select_seed=7)
    a, b = bt.simulate(panel, p), bt.simulate(panel, p)
    assert [t.__dict__ for t in a.trades] == [t.__dict__ for t in b.trades]
    # Nomzodlar to'plami strategiya bilan bir xil: ball chegarasidan o'tmaganlar tanlanmaydi,
    # o'tganlar ichida esa ball qiymati tartibga ta'sir qilmaydi.
    blocked = set(panel.tickers[: len(panel.tickers) // 2])
    for j, tk in enumerate(panel.tickers):
        if tk in blocked:
            panel.score[:, j] = 0.0
    c = bt.simulate(panel, p)
    assert c.trades and not {tr.ticker for tr in c.trades} & blocked
    panel2 = bt.build_panel(_pm())
    panel2.score[:] = np.where(np.isnan(panel2.score), np.nan, 99.0)  # hamma o'tadi, ball bir xil
    d = bt.simulate(panel2, p)
    e = bt.simulate(bt.build_panel(_pm()), replace(p, min_score=-1e9))
    assert [x.__dict__ for x in d.trades] == [x.__dict__ for x in e.trades]


def test_pf_and_r_ci():
    assert st.pf([2.0, -1.0, 1.0]) == pytest.approx(3.0)
    lo, hi = st.r_ci95([1.0, -1.0, 1.0, -1.0])
    assert lo < 0 < hi
