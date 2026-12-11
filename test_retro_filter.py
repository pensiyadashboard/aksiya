import retro_filter as rf


def test_stats_and_classify():
    R = [2.0, -1.0, 0.0, -0.05, 2.1, -1.0]
    wr, pf, n = rf.stats(R)
    assert n == 6 and wr == round(100 * 2 / 6, 1)
    assert abs(pf - round(4.1 / 2.05, 2)) < 1e-9
    c = rf.classify(R)
    assert c == {"stop": 2, "breakeven": 2, "target": 2, "other": 0}


def test_demo_parity_with_production_function():
    import horizon_study as hs
    pm = hs.demo_map(n_days=1600, n=6, seed=2)
    df, allR, tr = rf.analyse(pm)  # parity bo'lmasa AssertionError
    assert len(df) > 0


def test_persistence_runs_and_reason_split():
    import horizon_study as hs
    pm = hs.demo_map(n_days=1600, n=12, seed=4)
    df, allR, tr = rf.analyse(pm)
    txt = rf.persistence(tr, n_boot=50)
    assert "OOS barqarorlik" in txt and "baza" in txt
    rs = rf.reason_split(tr)
    assert sum(rs.values()) == len(tr)
