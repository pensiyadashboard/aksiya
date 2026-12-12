"""Shariat filtri: fail-closed, kalit normalizatsiyasi, buzilgan sozlama ko'rinadi, filtr o'chiq bo'lsa chiqish o'zgarmaydi."""
import json
from datetime import date, timedelta

import analysis_v5 as a
import watchlist
from test_watchlist import ASOF, stock, ranked, messages

TODAY = date.today()


def _set(monkeypatch, table):
    monkeypatch.setenv("HALAL_VERIFIED_JSON", table if isinstance(table, str) else json.dumps(table))


def row(status="pass", age=10, standard="AAOIFI", source="screener"):
    return {"status": status, "date": (TODAY - timedelta(days=age)).isoformat(),
            "standard": standard, "source": source}


def test_key_normalization_and_case(monkeypatch):
    _set(monkeypatch, {"brk.b": row("PASS"), " msft ": row("Fail")})
    assert a.halal_status("BRK-B") == "Tasdiqlangan"
    assert a.halal_status("BRK.B") == "Tasdiqlangan"
    assert a.halal_status("MSFT") == "Mos emas"


def test_fail_closed_on_bad_rows(monkeypatch):
    _set(monkeypatch, {"OLD": row(age=91), "FUT": row(age=-1), "NOSRC": row(source=""),
                       "WEIRD": row(status="maybe"), "LIST": ["pass"], "NODATE": {"status": "pass"}})
    for t in ("OLD", "FUT", "NOSRC", "WEIRD", "LIST", "NODATE", "MISSING"):
        assert a.halal_status(t) == "Noma’lum", t


def test_broken_json_is_reported_not_silent(monkeypatch):
    _set(monkeypatch, "{not json")
    assert a.halal_status("AAPL") == "Noma’lum"
    st = a.halal_config_status()
    assert st["state"] == "JSON buzilgan"
    assert "buzilgan" in a.halal_config_line()
    _set(monkeypatch, "[1, 2]")
    assert a.halal_config_status()["state"] == "JSON lug'at emas"


def test_config_counts_without_tickers(monkeypatch):
    _set(monkeypatch, {"AAA": row(), "BBB": row("fail"), "CCC": row(age=200)})
    st = a.halal_config_status()
    assert st == {"state": "ok", "valid": 2, "pass": 1, "fail": 1, "invalid": 1}
    line = a.halal_config_line()
    assert "AAA" not in line and "2 yaroqli" in line


def test_empty_secret(monkeypatch):
    monkeypatch.delenv("HALAL_VERIFIED_JSON", raising=False)
    assert a.halal_status("AAPL") == "Noma’lum"
    assert a.halal_config_status()["state"] == "yo'q"


def test_watchlist_excludes_confirmed_noncompliant_only_when_required(monkeypatch):
    items = [stock("BAD", 90, halal="Mos emas"), stock("OK", 80, halal="Tasdiqlangan")]
    monkeypatch.setenv("HALAL_REQUIRED", "true")
    assert [c.ticker for c in ranked(items)] == ["OK"]
    out = "\n".join(messages(items))
    assert "Shariat: Tasdiqlangan" in out and "BAD" not in out
    monkeypatch.setenv("HALAL_REQUIRED", "false")
    assert [c.ticker for c in ranked(items)] == ["BAD", "OK"]


def test_watchlist_output_unchanged_when_filter_off(monkeypatch):
    monkeypatch.delenv("HALAL_REQUIRED", raising=False)
    plain = "\n".join(messages([stock("AAA", 80)]))
    with_field = "\n".join(messages([stock("AAA", 80, halal="Mos emas")]))
    assert plain == with_field
    assert "Shariat" not in plain
