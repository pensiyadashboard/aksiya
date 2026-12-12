import numpy as np
import pandas as pd
import radar


def test_entry_exit_cost():
    c = pd.Series(np.arange(30.)+100)
    o = c+4
    for h in radar.HORIZONS:
        result = radar.outcome(c, o, h)
        assert np.isclose(result[0], c[h]/o[1]-1-.002)
        assert result.tail(h).isna().all()


def test_no_unmatured_labels_or_future_prices():
    rng = np.random.default_rng(130)
    x = rng.normal(size=(220, 60, 5))
    y = rng.normal(size=(220, 60))
    for h in radar.HORIZONS:
        before = radar.estimate(x, y, 180, h)
        a, b = x.copy(), y.copy()
        a[181:] = 999
        b[181-h:] = 999
        after = radar.estimate(a, b, 180, h)
        np.testing.assert_allclose(before, after)


def test_liquidity_and_price():
    c = pd.DataFrame({i: np.repeat(p, 100) for i,p in enumerate([4., 10., 100.])})
    v = c*20000
    x = radar.features(c, v, c[2], 5)
    assert np.isnan(x[-1, :2, 0]).all()
    assert np.isfinite(x[-1, 2]).all()
