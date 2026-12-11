"""Aksiyalar ro'yxati (universe): sarlavha o'zgarishlari, bo'sh/qisman/takror manbalar, fail-closed.

2026-12: NASDAQ-100 tarkibi alohida sahifaga ko'chgan, eski kod 0 ta tiker qaytarib "ok (0)" deb jim o'tardi.
"""
import base64

import pandas as pd
import pytest
import requests

import paper_journal as pj
import scanner
import state_store
from test_fail_closed_paths import _setup


def _tbl(n, sym_col="Ticker", sec_col="ICB Industry[2]", start=0, dup=0):
    syms = [f"T{i:03d}"[:5] for i in range(start, start + n)] + [f"T{start:03d}"] * dup
    return pd.DataFrame({"Company": ["x"] * len(syms), sym_col: syms, sec_col: ["Technology"] * len(syms)})


def test_parser_handles_header_variants():
    for sym_col, sec_col in (("Ticker", "ICB Industry[2]"), ("Symbol", "GICS Sector"), ("ticker", "Sector"),
                             ("Ticker[1]", "ICB Industry")):
        got = scanner.parse_wiki_tables([_tbl(101, sym_col, sec_col)], 50)
        assert len(got) == 101 and set(got.values()) == {"Technology"}, (sym_col, sec_col)


def test_parser_multiindex_and_best_table():
    t = _tbl(101)
    t.columns = pd.MultiIndex.from_tuples([("Components", c) for c in t.columns])
    small = _tbl(10)
    changes = _tbl(300, start=500)  # o'zgarishlar tarixi jadvali (kattaroq) tanlanmasin
    got = scanner.parse_wiki_tables([small, t, changes], 50, 110)
    assert len(got) == 101
    got = scanner.parse_wiki_tables([small, changes, t], 50, 110)
    assert len(got) == 101  # tartibdan qat'i nazar oraliqdagisi


def test_parser_dedup_and_invalid_symbols():
    t = _tbl(100, dup=5)
    t.loc[len(t)] = ["x", "nan", "Tech"]
    t.loc[len(t)] = ["x", "BRK.B", "Financials"]
    t.loc[len(t)] = ["x", "Some long name", "Tech"]
    got = scanner.parse_wiki_tables([t], 50)
    assert len(got) == 101 and "BRK-B" in got and "NAN" not in got


def test_parser_no_symbol_column_returns_empty():
    t = pd.DataFrame({"Year": range(100), "Closing level": range(100)})
    assert scanner.parse_wiki_tables([t], 50) == {}


def _fake_sources(monkeypatch, sizes):
    """sizes: {url_substring: n} (0 = bo'sh jadval, None = tarmoq xatosi)."""
    def fake(url, min_rows, max_rows=None):
        for key, n in sizes.items():
            if key in url:
                if n is None:
                    raise requests.ConnectionError("x")
                start = {"S%26P_500": 0, "NASDAQ-100_companies": 1000, "Nasdaq-100": 1000}.get(key, 0)
                return {f"S{start + i:04d}": "Technology" for i in range(n)}
        return {}
    monkeypatch.setattr(scanner, "_extract_wiki_tickers", fake)


def test_complete_sources_not_degraded(monkeypatch):
    _fake_sources(monkeypatch, {"S%26P_500": 503, "NASDAQ-100_companies": 101})
    tickers, _ = scanner.load_universe("all", "all")
    st = scanner.UNIVERSE_STATUS
    assert st["degraded"] == [] and st["sources"]["NASDAQ-100"] == "ok (101)" and len(tickers) == 604
    assert not any("to'liq emas" in x for x in scanner.diagnose_scan(len(tickers), len(tickers), "all"))


@pytest.mark.parametrize("ndx", [0, 40, 130, None])
def test_empty_partial_or_broken_ndx_is_degraded(monkeypatch, ndx):
    _fake_sources(monkeypatch, {"S%26P_500": 503, "NASDAQ-100_companies": ndx, "Nasdaq-100": ndx})
    tickers, _ = scanner.load_universe("all", "all")
    st = scanner.UNIVERSE_STATUS
    assert st["degraded"] == ["NASDAQ-100"]
    lines = scanner.diagnose_scan(len(tickers), len(tickers), "all")
    assert any("yangi signal berilmadi" in x for x in lines)
    assert not st["sources"]["NASDAQ-100"].startswith("ok")


def test_old_page_fallback_used_when_new_page_fails(monkeypatch):
    _fake_sources(monkeypatch, {"S%26P_500": 503, "NASDAQ-100_companies": None, "Nasdaq-100": 101})
    scanner.load_universe("all", "all")
    assert scanner.UNIVERSE_STATUS["degraded"] == [] and scanner.UNIVERSE_STATUS["sources"]["NASDAQ-100"] == "ok (101)"


def test_pipeline_fail_closed_on_degraded_universe(monkeypatch, tmp_path):
    jpath, sent = _setup(monkeypatch, tmp_path)
    price_map, _ = scanner.generate_demo_universe()
    tick = [t for t in price_map if t not in ("SPY", "QQQ")]

    def degraded_universe(u, s):
        scanner.UNIVERSE_STATUS = {"sources": {"S&P 500": "ok (503)", "NASDAQ-100": "to'liq emas (0, kutilgan 95–110)"},
                                   "fallback": False, "sector": "all", "universe": u, "degraded": ["NASDAQ-100"]}
        return tick, "all"

    monkeypatch.setattr(scanner, "load_universe", degraded_universe)
    res = scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False)
    assert res and all(r.shares == 0 for r in res)
    j = state_store.read(str(jpath), base64.b64decode(__import__("os").environ["STATE_KEY"]), "journal")
    assert not [e for e in j.get("entries", []) if e.get("status") == "pending"]  # yangi signal yozilmadi
    text = "\n".join(t for t, _ in sent)
    assert "to'liq emas" in text and "yangi signal berilmadi" in text


def test_pipeline_control_complete_universe_gives_signals(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    assert any(r.shares > 0 for r in scanner.run_pipeline(10_000, 0.015, "all", "all", demo=False))
