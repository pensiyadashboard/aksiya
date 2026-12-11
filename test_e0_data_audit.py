"""E0 audit: a'zolik va qamrov hisobining to'g'riligi (sun'iy ma'lumotda)."""
import pandas as pd
import e0_data_audit as e0

CSV = b'date,tickers\n2020-01-02,"AAA,BBB,C.D"\n2020-01-06,"AAA,C.D,EEE"\n'


def test_membership_asof_and_symbols():
    m = e0.load_membership(CSV)
    days = pd.bdate_range("2020-01-02", "2020-01-08")
    md = e0.membership_days(m, days)
    assert list(md["BBB"]) == list(pd.bdate_range("2020-01-02", "2020-01-03"))  # 01-06 dan chiqdi
    assert md["EEE"][0] == pd.Timestamp("2020-01-06")
    assert e0.yahoo_symbol("C.D") == "C-D"


def test_coverage_counts_missing_and_partial():
    m = e0.load_membership(CSV)
    days = pd.bdate_range("2020-01-02", "2020-01-08")
    md = e0.membership_days(m, days)
    closes = {"AAA": pd.Series(1.0, index=days), "C-D": pd.Series(1.0, index=days[:2])}
    cov = e0.coverage_table(md, closes, current={"AAA", "C.D", "EEE"}).set_index("ticker")
    assert cov.loc["AAA", "class"] == "to'liq"
    assert cov.loc["BBB", "class"] == "yo'q" and not cov.loc["BBB", "still_member"]
    assert cov.loc["C.D", "class"] == "qisman"


def test_pit_returns_use_previous_day_membership():
    m = e0.load_membership(CSV)
    days = pd.bdate_range("2020-01-02", "2020-01-08")
    md = e0.membership_days(m, days)
    up = pd.Series([1, 1, 1, 2, 2], index=days, dtype=float)  # EEE 01-06 da 2x
    closes = {"EEE": up, "AAA": pd.Series(1.0, index=days)}
    r = e0.ew_returns(closes, md, days)
    assert r.loc["2020-01-06"] == 0.0  # EEE 01-06 yopilishida a'zo bo'ldi; o'sha kunning daromadi hisoblanmaydi
