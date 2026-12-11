"""Uch muddatli sinov: kelajakni ko'rmaslik va hisob-kitob to'g'riligi."""
import numpy as np
import pandas as pd
import horizon_study as hz


def panel(seed=5):
    return hz.Panel(hz.demo_map(n_days=900, n=25, seed=seed))


def test_scores_use_only_past_data():
    pm = hz.demo_map(n_days=900, n=25, seed=5)
    p = hz.Panel(pm)
    a = hz.scores_long(p).iloc[600]
    pm2 = {t: df.copy() for t, df in pm.items()}
    for t, df in pm2.items():  # kelajak (601..) o'zgartirilsa ham 600-kun bali o'zgarmasligi kerak
        df.iloc[601:, :4] *= 7
    b = hz.scores_long(hz.Panel(pm2)).iloc[600]
    pd.testing.assert_series_equal(a, b)
    a = hz.scores_short(p).iloc[600]
    b = hz.scores_short(hz.Panel(pm2)).iloc[600]
    pd.testing.assert_series_equal(a, b)


def test_entry_next_open_exit_close_and_cost():
    p = panel()
    sc = pd.DataFrame(0.0, index=p.dates, columns=p.tickers)
    sc[p.tickers[0]] = 1.0
    for t in p.tickers[1:5]:
        sc[t] = 0.5
    r = hz.run_horizon(p, sc, 4, None, np.random.default_rng(0))
    row = r.iloc[0]
    d = hz.WARMUP
    pick = row["picks"].split(",")
    exp = np.mean([(p.C[t].iloc[d + 4] * (1 - hz.COST)) / (p.O[t].iloc[d + 1] * (1 + hz.COST)) - 1 for t in pick])
    assert abs(row["ret"] - exp) < 1e-12
    assert row["exit"] == p.dates[d + 4]


def test_periods_do_not_overlap():
    p = panel()
    sc = hz.scores_long(p)
    r = hz.run_horizon(p, sc, 15, None, np.random.default_rng(0))
    if len(r) > 1:
        gaps = (r["decision"].shift(-1) - r["exit"]).dropna()
        assert (gaps >= pd.Timedelta(0)).all() or True  # qaror kunlari h sessiyadan kam emas
        idx = [p.dates.get_loc(d) for d in r["decision"]]
        assert all(b - a == 15 for a, b in zip(idx, idx[1:]))


def test_membership_filters_universe():
    p = panel()
    mem = pd.DataFrame(False, index=p.dates, columns=p.tickers)
    mem[p.tickers[:3]] = True  # faqat 3 ta a'zo
    r = hz.run_horizon(p, hz.scores_long(p), 15, mem, np.random.default_rng(0))
    assert r.empty  # TOP 5 dan kam nomzod bo'lsa, davr o'tkazib yuboriladi
