"""Tiker nomi o'zgarishi xaritasi: nomzod qoidasi va a'zolikka qo'llash."""
import io

import numpy as np
import pandas as pd

import horizon_study as hs
import ticker_map as tm

CSV = b"""date,tickers
2020-01-02,"AAA,FB,OLD1,ZZZ"
2021-06-01,"AAA,FB,OLD1,ZZZ"
2022-06-09,"AAA,META,NEW1,ZZZ"
2023-01-03,"AAA,META,NEW1,FB"
"""
WIKI = {"META": ("Meta Platforms", pd.Timestamp("2013-12-23")),   # oldin qo'shilgan -> nomi o'zgargan
        "NEW1": ("New One", pd.Timestamp("2022-06-09")),          # shu kuni qo'shilgan -> almashtirish
        "AAA": ("A", pd.Timestamp("2000-01-01")), "ZZZ": ("Z", pd.Timestamp("2000-01-01"))}
HAVE = {"AAA", "META", "NEW1", "ZZZ"}


def test_rename_vs_replacement():
    dates, sets = tm.membership_sets(CSV)
    c = tm.rename_candidates(tm.swap_events(dates, sets), HAVE, WIKI)
    # o'sha kuni narxsiz chiqqan ikkita (FB, OLD1), qoidaga mos bittasi (META): bittaga-bitta emas -> ambiguous
    assert sorted(c[["old", "new", "status"]].values.tolist()) == [["FB", "META", "ambiguous"], ["OLD1", "META", "ambiguous"]]
    assert "NEW1" not in set(c["new"])  # shu kuni qo'shilgan: almashtirish, nom o'zgarishi emas
    dates2, sets2 = tm.membership_sets(b'date,tickers\n2021-06-01,"AAA,FB"\n2022-06-09,"AAA,META"\n')
    c2 = tm.rename_candidates(tm.swap_events(dates2, sets2), HAVE, WIKI)
    assert c2[["old", "new", "date", "status"]].values.tolist() == [["FB", "META", "2022-06-09", "ok"]]


def test_ambiguous_when_two_fit():
    dates, sets = tm.membership_sets(b'date,tickers\n2020-01-02,"X,OLD"\n2021-01-04,"X,N1,N2"\n')
    wiki = {"N1": ("n1", pd.Timestamp("2010-01-01")), "N2": ("n2", pd.Timestamp("2010-01-01"))}
    c = tm.rename_candidates(tm.swap_events(dates, sets), {"X", "N1", "N2"}, wiki)
    assert c.iloc[0]["status"] == "ambiguous"


def test_apply_only_before_date_and_reused_symbol_untouched():
    dates, sets = tm.membership_sets(CSV)
    rn = pd.DataFrame({"old": ["FB"], "new": ["META"], "date": [pd.Timestamp("2022-06-09")]})
    out = tm.apply_renames(dates, sets, rn)
    assert "META" in out[0] and "FB" not in out[0]
    assert "FB" in out[3]  # sanadan keyin qayta ishlatilgan belgi o'zgarmaydi


def test_chain_renames():
    dates, sets = tm.membership_sets(b'date,tickers\n2018-01-02,"A"\n2019-01-02,"B"\n2020-01-02,"C"\n')
    rn = pd.DataFrame({"old": ["A", "B"], "new": ["B", "C"],
                       "date": [pd.Timestamp("2019-01-02"), pd.Timestamp("2020-01-02")]})
    assert [sorted(s) for s in tm.apply_renames(dates, sets, rn)] == [["C"], ["C"], ["C"]]


def test_load_membership_with_renames(tmp_path):
    f = tmp_path / "m.csv"
    f.write_bytes(CSV)
    dates = pd.DatetimeIndex(pd.bdate_range("2021-01-04", periods=5))
    tick = ["AAA", "META"]
    base, _ = hs.load_membership(str(f), dates, tick)
    rn = pd.DataFrame({"old": ["FB"], "new": ["META"], "date": [pd.Timestamp("2022-06-09")]})
    mapped, _ = hs.load_membership(str(f), dates, tick, rn)
    assert not base["META"].any() and mapped["META"].all()
    assert mapped["AAA"].equals(base["AAA"])


def test_wiki_constituents_parses_table():
    t = pd.DataFrame({"Symbol": ["BRK.B"] + [f"T{i}" for i in range(450)],
                      "Security": ["Berkshire"] + ["x"] * 450, "Date added": ["2010-02-16"] * 451})
    w = tm.wiki_constituents([pd.DataFrame({"a": [1]}), t])
    assert w["BRK-B"] == ("Berkshire", pd.Timestamp("2010-02-16"))


def test_chain_candidate_found_via_known_rename():
    dates, sets = tm.membership_sets(b'date,tickers\n2018-01-02,"X,HCP"\n2019-11-05,"X,PEAK"\n2024-03-04,"X,DOC"\n')
    wiki = {"DOC": ("Healthpeak", pd.Timestamp("2008-03-31")), "X": ("x", pd.Timestamp("2000-01-01"))}
    have = {"X", "DOC"}
    first = tm.rename_candidates(tm.swap_events(dates, sets), have, wiki)
    assert first[["old", "new"]].values.tolist() == [["PEAK", "DOC"]]
    known = pd.DataFrame({"old": ["PEAK"], "new": ["DOC"], "date": [pd.Timestamp("2024-03-04")]})
    second = tm.rename_candidates(tm.swap_events(dates, sets), have, wiki, known=known)
    assert second[["old", "new", "status"]].values.tolist() == [["HCP", "PEAK", "ok"]]
