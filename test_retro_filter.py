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
    df, allR = rf.analyse(pm)  # parity bo'lmasa AssertionError
    assert len(df) > 0
