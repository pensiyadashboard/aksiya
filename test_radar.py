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
    (tmp_path/"telegram.txt").write_text('{"date":"11.12.2026","picks":{"3":["ABC"],"5":[],"10":[],"15":[]}}')
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setenv("TARGET_CHAT_ID", "123,123")
    sent = []
    def fake_send(token, chat, msg, reply_markup):
        assert "Mos nomzod yo‘q" in msg and "60 kun" in msg and "https://" not in msg
        sent.append(reply_markup["inline_keyboard"][0][0]["url"])
        return radar.tg_send.Delivery(sent=1)
    monkeypatch.setattr(radar.tg_send, "send_message", fake_send)
    radar.notify()
    assert len(sent) == 1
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


def test_directory_both_formats():
    from us_equities import parse
    assert parse("""Symbol|Security Name|Test Issue|ETF
AAPL|Apple Inc. - Common Stock|N|N
FAKE|Test Common Stock|Y|N
ABCW|Warrants to purchase common stock|N|N
ETF|Test common shares|N|Y
""") == {"AAPL":"Q"}
    assert parse("""ACT Symbol|Security Name|Exchange|ETF|Test Issue
BRK.B|Berkshire Class B Common Stock|N|N|N
XX|Series A Preferred Stock|A|N|N
ZZ|Depositary Shares representing Ordinary Shares|N|N|N
""") == {"BRK-B":"N"}


def test_cutoffs_and_coverage(tmp_path, monkeypatch):
    import us_equities
    monkeypatch.chdir(tmp_path)
    c = pd.DataFrame(np.full((61, 5), 5.), columns=list("ABCDE"))
    v = c * 400000
    c.loc[0,"B"] = np.nan
    c.loc[60,"C"] = 4.99
    v["D"] = 100
    c.loc[60,"E"] = np.nan
    names = list("ABCDEF")
    us_equities.audit(names, dict.fromkeys(names, "Q"), c, v)
    result = pd.read_csv("radar-coverage.csv")
    assert result.reason.nunique() == 6
    assert result.reason[0] == "Yaroqli"
    assert np.isfinite(radar.features(c,v,c.A,3)[-1,:,0]).tolist() == [True,False,False,False,False]


def test_short_digest(monkeypatch):
    monkeypatch.setattr(radar, "halal_status", lambda s: {"BAD":"Mos emas", "OK":"Tasdiqlangan"}.get(s, "Noma’lum"))
    msg = radar.digest("11.12.2026", {str(h): [
        dict(symbol="BAD", research_ready=True),
        dict(symbol="OK", research_ready=True, wait="tarixiy dalil zaif"),
        dict(symbol="CORT", research_ready=True)] for h in radar.HORIZONS})
    assert "BAD" not in msg and "OK" in msg and "CORT" not in msg
    assert len(msg) < 1600
    assert radar.digest("11.12.2026", {}).count("Mos nomzod yo‘q") == 5


def test_quiet_paper_scan():
    from scanner import compact_notice
    assert not compact_notice([], False, False)
    item = dict(ticker="ABC", entry=10., stop=9., target=12.)
    assert "ABC" in compact_notice([item], False, False)
    for failed, degraded in [(True,False),(False,True)]:
        msg = compact_notice([item], failed, degraded)
        assert "⚠" in msg and "ABC" not in msg


def test_digest_real_cards(monkeypatch):
    monkeypatch.setattr(radar, "halal_status", lambda s: "Tasdiqlangan")
    row = dict(symbol="XYZ", name="X & Y", close=21.3, why="5 kunda 3% o‘sdi.",
               research_ready=True, wait="tarixiy dalil zaif", expected_net=.025)
    msg = radar.digest("11.12.2026", {"3": [row], "15": [row]})
    assert "X &amp; Y" in msg and "$21.30" in msg and row["why"] in msg
    assert "+2.50%" in msg
    assert msg.count("Mos nomzod yo‘q") == 3
    assert len(msg) < 1600


def test_company_label():
    import us_equities
    labels = {}
    us_equities.parse("Symbol|Security Name|Test Issue|ETF\nPLAB|Photronics, Inc. - Common Stock|N|N", labels)
    assert labels["PLAB"] == "Photronics, Inc."


def test_virtual_decision_priority(monkeypatch):
    items = [{"symbol":"AAA","wait":"ma’lumot yo‘q"}, {"symbol":"BBB","reject":"xavf"},
             {"symbol":"CCC","plan":"Kirish $12 · Stop $11 · Maqsad $14"}]
    monkeypatch.setattr(radar,"halal_status",lambda s:"Tasdiqlangan")
    assert [radar.decision(i)[0] for i in items] == [1,2,0]
    msg = radar.digest("11.12.2026", {"3": items})
    assert "CCC" in msg and "KIRISH" in msg and "AAA" not in msg
    monkeypatch.setattr(radar,"halal_status",lambda s:"Noma’lum")
    assert "KIRISH" not in radar.digest("11.12.2026", {"3": items})
    assert "BBB" not in radar.digest("11.12.2026", {"3": items[1:2]})


def test_v5_missing_data_blocks_entry(monkeypatch):
    s = radar.scanner
    prices, _ = s.generate_demo_universe()
    frame = max(prices.values(), key=len)
    assert len(frame) >= 260
    market = {"SPY": frame,"QQQ": frame}
    monkeypatch.setattr(s, "SCORING_MODE", "v5")
    monkeypatch.setattr(s, "news_context", lambda t: (50., "", "error"))
    decision = radar.assess_entry("XYZ", frame, market, s.FundamentalMetrics(), 3, frame.index[-1])
    assert "wait" in decision and "plan" not in decision and "stats" in decision


def test_digest_filters_incomplete_unknown_and_rejected_before_display(monkeypatch):
    monkeypatch.setattr(radar, "halal_status", lambda s: "Noma’lum" if s == "UNK" else "Tasdiqlangan")
    items = [
        dict(symbol="PLAB", wait="P/E tasdiqlanmadi", research_ready=False),
        dict(symbol="UNK", plan="virtual", research_ready=True),
        dict(symbol="REJ", reject="xavf", research_ready=True),
        dict(symbol="GOOD", wait="tarixiy dalil zaif", research_ready=True, expected_net=.012),
    ]
    msg = radar.digest("11.12.2026", {"3": items})
    assert "GOOD" in msg and "+1.20%" in msg and "KUTISH" in msg
    assert all(s not in msg for s in ("PLAB","UNK","REJ"))
    msg = radar.digest("11.12.2026", {"3": items[:3]})
    assert "Mos nomzod yo‘q" in msg
    assert all(s not in msg for s in ("PLAB","UNK","REJ"))


def test_long_horizon_never_entry(monkeypatch):
    monkeypatch.setattr(radar, "halal_status", lambda s: "Tasdiqlangan")
    item = dict(symbol="LONG", research_ready=True, plan="Kirish", long_model={
        "estimate": 4., "low": -5., "high": 12., "eval_n": 6, "better_baseline": False})
    msg = radar.digest("11.12.2026", {"60": [item]})
    assert "60 kun · LONG" in msg and "+4.0%" in msg
    assert "ustunlik tasdiqlanmagan" in msg and "KIRISH" not in msg
