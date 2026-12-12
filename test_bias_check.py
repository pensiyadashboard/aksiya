import math

import bias_check as bc


def test_holm_matches_manual():
    p = [0.01, 0.04, 0.03, 0.20]
    adj = bc.holm(p)
    # tartib: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->max 0.09, 0.20*1=0.20
    assert [round(x, 6) for x in adj] == [0.04, 0.09, 0.09, 0.2]


def test_p_one_sided():
    assert abs(bc.p_one_sided(0.0) - 0.5) < 1e-12
    assert abs(bc.p_one_sided(1.96) - 0.025) < 1e-3
    assert math.isnan(bc.p_one_sided(float("nan")))


def test_small_demo_runs_and_renders(monkeypatch):
    import horizon_study as hs
    monkeypatch.setattr(hs, "RANDOM_DRAWS", 5)
    pm = hs.demo_map(n_days=700, n=20, seed=2)
    p = hs.Panel(pm)
    rows, ph = bc.run(p, pm, {"demo": None}, with_mid=False)
    assert rows and ph
    assert all(r["n_phase"] == 15 for r in ph)
    assert all(r["legacy"]["n"] == r["last_close"]["n"] for r in rows if r["legacy"].get("n"))  # sun'iy ma'lumotda bo'shliq yo'q
    txt = bc.render(rows, ph, "demo", None)
    assert "Holm" in txt and "| demo |" in txt


def test_block_bootstrap_basic_properties():
    import numpy as np
    rng = np.random.default_rng(0)
    lo, hi, p, ac = bc.block_bootstrap(rng.normal(1.0, 1.0, 200))
    assert lo < 1.0 < hi and lo > 0 and p < 0.01
    lo2, hi2, p2, _ = bc.block_bootstrap(rng.normal(0.0, 1.0, 200))
    assert lo2 < 0 < hi2 and p2 > 0.02
    assert all(np.isnan(v) for v in bc.block_bootstrap([1.0, 2.0]))


def test_block_bootstrap_wider_for_autocorrelated_series():
    import numpy as np
    rng = np.random.default_rng(1)
    e = rng.normal(0, 1, 400)
    ar = np.zeros(400)
    for i in range(1, 400):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    lo_b, hi_b, _, ac = bc.block_bootstrap(ar, block=20)
    lo_1, hi_1, _, _ = bc.block_bootstrap(ar, block=1)
    assert ac > 0.6 and (hi_b - lo_b) > 1.5 * (hi_1 - lo_1)
