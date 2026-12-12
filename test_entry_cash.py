"""Kirish (d+1 ochilish) bo'yicha kelajakka qarash: ChatGPT review (#33, 7634709368).

Eski (entry_policy="skip"): d+1 kuni ochilmagan aksiya ballga qarashdan OLDIN chiqarilardi, o'rniga 6-o'rin kirardi.
d kuni ertaga savdo bo'lishi noma'lum. Tuzatilgan ("cash"): TOP 5 faqat d kunidagi ball bilan, ochilmaganning ulushi
naqd (0%) qoladi; tasodifiy taqqoslash ham xuddi shu qoida bilan.
"""
import numpy as np
import pandas as pd
import pytest

import horizon_study as hs
from test_exit_lookahead import _setup


def _halt_day(pm, t, i):
    pm2 = {k: v.copy() for k, v in pm.items()}
    pm2[t].iloc[i, :] = np.nan  # faqat i-kun savdo yo'q (masalan, to'xtatilgan)
    return pm2


def _run(p, sc, **kw):
    return hs.run_horizon(p, sc, 15, None, np.random.default_rng(0), **kw).iloc[0]


def test_top_pick_kept_and_unfilled_slot_is_cash():
    pm, p, sc = _setup()
    d = hs.WARMUP
    top = p.tickers[0]
    p2 = hs.Panel(_halt_day(pm, top, d + 1))
    r = _run(p2, sc)
    picks = r["picks"].split(",")
    assert picks == list(p.tickers[:hs.TOP])          # qaror vaqtidagi beshlik
    assert r["n_unfilled"] == 1
    exp = [p2.C[t].iloc[d + 15] * (1 - hs.COST) / (p2.O[t].iloc[d + 1] * (1 + hs.COST)) - 1 for t in picks[1:]]
    assert abs(r["ret"] - (sum(exp) + 0.0) / hs.TOP) < 1e-12


def test_skip_policy_reproduces_old_substitution():
    pm, p, sc = _setup()
    d = hs.WARMUP
    top = p.tickers[0]
    p2 = hs.Panel(_halt_day(pm, top, d + 1))
    r = _run(p2, sc, entry_policy="skip")
    assert top not in r["picks"].split(",")
    assert p.tickers[hs.TOP] in r["picks"].split(",")  # 6-o'rin kirib qolgan
    assert r["n_unfilled"] == 0


def test_selection_independent_of_next_day_open():
    pm, p, sc = _setup()
    d = hs.WARMUP
    a = _run(p, sc)
    b = _run(hs.Panel(_halt_day(pm, p.tickers[0], d + 1)), sc)
    assert a["picks"] == b["picks"]


def test_random_baseline_uses_same_cash_rule():
    pm, p, sc = _setup()
    d = hs.WARMUP
    pm2 = pm
    for t in p.tickers:          # hamma ochilmaydi -> har qanday tanlov 0%
        pm2 = _halt_day(pm2, t, d + 1)
    r = _run(hs.Panel(pm2), sc)
    assert r["ret"] == 0.0 and r["rand_med"] == 0.0 and r["n_unfilled"] == hs.TOP


def test_cash_equals_skip_when_data_complete():
    pm, p, sc = _setup(seed=5)
    a = hs.run_horizon(p, sc, 15, None, np.random.default_rng(2))
    b = hs.run_horizon(p, sc, 15, None, np.random.default_rng(2), entry_policy="skip")
    pd.testing.assert_frame_equal(a, b)


def test_bad_entry_policy():
    pm, p, sc = _setup()
    with pytest.raises(ValueError):
        hs.run_horizon(p, sc, 15, None, np.random.default_rng(0), entry_policy="nope")


def test_forecast_journal_counts_unfilled_pick_as_cash():
    import forecast as fc
    pm = hs.demo_map(n_days=700, n=30, seed=5)
    p = hs.Panel(pm)
    cut = len(p.dates) - 30
    early = {t: df.iloc[:cut] for t, df in pm.items()}
    j = fc.empty_journal()
    fc.add_forecasts(j, fc.make_forecasts(hs.Panel(early), early))
    f = [x for x in j["forecasts"] if x["method"] == "momentum"][0]
    t = f["picks"][0]["t"]
    p2 = hs.Panel(_halt_day(pm, t, cut))  # kirish kuni (signal kunidan keyingi) savdo yo'q
    fc.evaluate(j, p2)
    assert f["status"] == "done"
    assert f["result"]["per_ticker"][t] == 0.0
    assert f["result"]["not_filled"] == [t]
    assert len(f["result"]["per_ticker"]) == len(f["picks"])
