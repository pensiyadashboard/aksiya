"""Chiqish narxi bo'yicha kelajakka qarash (look-ahead) xatosi va uning tuzatilishi.

Eski run_horizon nomzodlarni d+h kuni yopilish narxi BOR aksiyalar bilan cheklardi. d kuni buni bilib bo'lmaydi:
h kun ichida savdosi to'xtagan (qo'shib olingan, delist, bankrot) aksiya tanlovdan oldindan chiqarilardi.
"""
import numpy as np
import pandas as pd
import pytest

import forecast as fc
import horizon_study as hs


def _setup(seed=11):
    pm = hs.demo_map(n_days=900, n=25, seed=seed)
    p = hs.Panel(pm)
    sc = pd.DataFrame(0.0, index=p.dates, columns=p.tickers)
    for k, t in enumerate(p.tickers):
        sc[t] = float(len(p.tickers) - k)  # tickers[0] har doim eng yuqori ball
    return pm, p, sc


def _halt(pm, t, from_i):
    pm2 = {k: v.copy() for k, v in pm.items()}
    pm2[t].iloc[from_i:, :] = np.nan  # from_i kunidan boshlab savdo yo'q
    return pm2


def test_selection_does_not_depend_on_future_exit_price():
    pm, p, sc = _setup()
    d = hs.WARMUP
    top = p.tickers[0]
    # top aksiya qaror kunidan 3 kun keyin savdodan chiqadi (h=15 ichida)
    p2 = hs.Panel(_halt(pm, top, d + 3))
    new = hs.run_horizon(p2, sc, 15, None, np.random.default_rng(0))
    old = hs.run_horizon(p2, sc, 15, None, np.random.default_rng(0), exit_policy="legacy")
    assert top in new.iloc[0]["picks"].split(",")      # tuzatilgan: d kunidagi ma'lumot bo'yicha tanlanadi
    assert top not in old.iloc[0]["picks"].split(",")  # eski: kelajakni bilib chiqarib tashlagan
    assert new.iloc[0]["n_missing_exit"] == 1


def test_last_close_exit_value():
    pm, p, sc = _setup()
    d = hs.WARMUP
    top = p.tickers[0]
    p2 = hs.Panel(_halt(pm, top, d + 3))
    r = hs.run_horizon(p2, sc, 15, None, np.random.default_rng(0)).iloc[0]
    picks = r["picks"].split(",")
    exp = []
    for t in picks:
        c = p2.C[t].iloc[d + 15]
        if not c > 0:
            c = p2.C[t].iloc[d + 2]  # oxirgi savdo kuni d+2
        exp.append(c * (1 - hs.COST) / (p2.O[t].iloc[d + 1] * (1 + hs.COST)) - 1)
    assert abs(r["ret"] - np.mean(exp)) < 1e-12


def test_worst_policy_is_minus_100pct_for_missing():
    pm, p, sc = _setup()
    d = hs.WARMUP
    top = p.tickers[0]
    p2 = hs.Panel(_halt(pm, top, d + 3))
    a = hs.run_horizon(p2, sc, 15, None, np.random.default_rng(0)).iloc[0]["ret"]
    b = hs.run_horizon(p2, sc, 15, None, np.random.default_rng(0), exit_policy="worst").iloc[0]["ret"]
    assert b < a
    # farq aynan bitta aksiyaning (oxirgi narx bo'yicha daromad + 100%) / 5 ga teng
    c = p2.C[top].iloc[d + 2] * (1 - hs.COST) / (p2.O[top].iloc[d + 1] * (1 + hs.COST)) - 1
    assert abs((a - b) - (c + 1) / hs.TOP) < 1e-12


def test_no_missing_data_gives_identical_results_to_legacy():
    pm, p, sc = _setup()
    sc2 = hs.scores_long(p)
    a = hs.run_horizon(p, sc2, 15, None, np.random.default_rng(3))
    b = hs.run_horizon(p, sc2, 15, None, np.random.default_rng(3), exit_policy="legacy")
    pd.testing.assert_frame_equal(a.drop(columns="n_missing_exit"), b.drop(columns="n_missing_exit"))


def test_phase_shifts_first_decision():
    pm, p, sc = _setup()
    r = hs.run_horizon(p, sc, 15, None, np.random.default_rng(0), phase=7)
    assert r.iloc[0]["decision"] == p.dates[hs.WARMUP + 7]
    with pytest.raises(ValueError):
        hs.run_horizon(p, sc, 15, None, np.random.default_rng(0), exit_policy="nope")


def test_forecast_evaluate_keeps_halted_pick():
    pm = hs.demo_map(n_days=700, n=30, seed=5)
    p = hs.Panel(pm)
    cut = len(p.dates) - 30
    early = {t: df.iloc[:cut] for t, df in pm.items()}
    j = fc.empty_journal()
    fc.add_forecasts(j, fc.make_forecasts(hs.Panel(early), early))
    f = [x for x in j["forecasts"] if x["method"] == "momentum"][0]
    t = f["picks"][0]["t"]
    i = cut - 1
    pm2 = {k: v.copy() for k, v in pm.items()}
    pm2[t].iloc[i + 5:, :] = np.nan  # prognozdan keyin savdo to'xtadi
    p2 = hs.Panel(pm2)
    fc.evaluate(j, p2)
    assert f["status"] == "done"
    assert t in f["result"]["per_ticker"]           # jimgina tashlab ketilmaydi
    assert f["result"]["exit_last_available"] == [t]
    exp = p2.C[t].iloc[i + 4] * (1 - fc.COST) / (p2.O[t].iloc[i + 1] * (1 + fc.COST)) - 1
    assert abs(f["result"]["per_ticker"][t] - round(exp, 5)) < 1e-9
