import retro_h15 as rh
import horizon_study as hs


def test_demo_runs_and_no_lookahead_inputs():
    pm = hs.demo_map(n_days=900, n=40, seed=7)
    p = hs.Panel(pm)
    c = rh.cand_scores(p)
    # ball d kunidagi ma'lumotga bog'liq: kelajak narxini o'zgartirish d dagi ballni o'zgartirmasin
    d = 500
    pm2 = {t: df.copy() for t, df in pm.items()}
    for t in pm2:
        pm2[t].iloc[d + 1:, :4] *= 3
    p2 = hs.Panel(pm2)
    c2 = rh.cand_scores(p2)
    for k in c:
        a, b = c[k].iloc[d].dropna(), c2[k].iloc[d].dropna()
        assert list(a.index) == list(b.index) and ((a - b).abs() < 1e-9).all(), k


def test_regime_cash_zero_and_extra():
    pm = hs.demo_map(n_days=900, n=40, seed=8)
    p = hs.Panel(pm)
    import numpy as np
    r = hs.run_horizon(p, rh.cand_scores(p)["mom6_1"], 15, None, np.random.default_rng(1))
    rr = rh.regime_adjust(r, p)
    assert (rr["ret"] == 0).sum() >= (r["ret"] == 0).sum()
    e = rh.extra(r)
    assert e["worst"] <= r["ret"].mean() * 100 and 0 <= e["loss_share"] <= 100


def test_regime_beat_random_excludes_cash_periods():
    import numpy as np
    pm = hs.demo_map(n_days=900, n=40, seed=9)
    p = hs.Panel(pm)
    sc = rh.cand_scores(p)["mom6_1"]
    rows = rh.run_all(p, pm, {"u": None}, {"m": (sc, 15, True)}, None)
    r = [x for x in rows if x["window"] == "10y"][0]["s"]
    base = hs.run_horizon(p, sc, 15, None, np.random.default_rng(12345))
    reg = rh.regime_adjust(base, p)
    inv = reg[~reg["cash"]]
    assert abs(r["beat_random_median"] - (inv["ret"] > inv["rand_med"]).mean() * 100) < 1e-9


def test_pead_proxy_event_and_no_lookahead():
    import numpy as np
    pm = hs.demo_map(n_days=700, n=10, seed=11)
    # 500-kunda S00 ga sun'iy hodisa: gap+hajm+daromad
    df = pm["S00"].copy()
    d = 500
    df.iloc[d:, :4] *= 1.0
    df.iloc[d, df.columns.get_loc("Open")] = df["Close"].iloc[d - 1] * 1.06
    df.iloc[d, df.columns.get_loc("Close")] = df["Close"].iloc[d - 1] * 1.09
    df.iloc[d, df.columns.get_loc("High")] = df["Close"].iloc[d] * 1.01
    df.iloc[d, df.columns.get_loc("Volume")] = 2e7
    pm["S00"] = df
    p = hs.Panel(pm)
    s = rh.pead_proxy(p, 0.04)
    assert s["S00"].iloc[d] > 0.08
    assert s["S00"].iloc[d + 12:].isna().all() or s["S00"].iloc[d + 11] != s["S00"].iloc[d + 11]
