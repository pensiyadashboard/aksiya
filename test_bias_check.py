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
