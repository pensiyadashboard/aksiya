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


def test_require_confirmation_and_evidence():
    args = [.01, .005, 25, .01, 110, 100, .04, 1.2]
    assert radar.verdict(*args).startswith("KUZATISH")
    for i, value in enumerate([0, .02, 16, -.01, 90, 120, -.01, .9]):
        copy = args.copy()
        copy[i] = value
        assert radar.verdict(*copy).startswith("KUTISH")
        copy[i] = np.nan if i != 2 else 0
        assert radar.verdict(*copy).startswith("KUTISH")


def test_explanations_do_not_change_rank():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(200, 100, 9))
    y = rng.normal(size=(200, 100))
    p, r, factors = radar.estimate(x, y, 199, 15, explain=True)
    np.testing.assert_allclose((p, r), radar.estimate(x, y, 199, 15))
    assert factors.shape == (100, len(radar.FACTORS))


def test_telegram_button(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/"telegram.txt").write_text("ABC  $50.00")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setenv("TARGET_CHAT_ID", "123")
    sent = []
    def fake_send(token, chat, msg, reply_markup):
        sent.append(reply_markup["inline_keyboard"][0][0]["url"])
        return radar.tg_send.Delivery(sent=1)
    monkeypatch.setattr(radar.tg_send, "send_message", fake_send)
    radar.notify()
    assert sent[0].endswith("/radar-latest/RADAR.md")


def test_screen_before_ranking():
    p = np.arange(10.)/10
    r = np.ones(10)
    r[3] = -1
    p[2] = np.nan
    assert radar.select(np.arange(10) < 4, p, r) == [1, 0]


def test_setup_signals_cannot_see_future():
    c = pd.DataFrame({"A": np.arange(100.) + 20})
    v = c*10000
    spy = c.A.copy()
    a = radar.setups(c, c, v, spy)
    c.iloc[80:] *= 4
    b = radar.setups(c, c, v, spy)
    assert len(a) == 6
    for name in a:
        pd.testing.assert_frame_equal(a[name].iloc[:80], b[name].iloc[:80])
