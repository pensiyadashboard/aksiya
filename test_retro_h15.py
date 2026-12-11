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
