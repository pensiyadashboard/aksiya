import numpy as np
import forecast as fc
import horizon_study as hs


def _panel(n=700):
    pm = hs.demo_map(n_days=n, n=30, seed=5)
    return pm, hs.Panel(pm)


def test_make_and_evaluate_no_lookahead_and_done():
    pm, p = _panel()
    cut = len(p.dates) - 40
    pm_early = {t: df.iloc[:cut] for t, df in pm.items()}
    pe = hs.Panel(pm_early)
    j = fc.empty_journal()
    new = fc.make_forecasts(pe, pm_early)
    assert {f["method"] for f in new} >= {"momentum", "tasodifiy"}
    assert fc.add_forecasts(j, new) == len(new)
    assert fc.add_forecasts(j, new) == 0  # takroriy yozilmaydi
    assert fc.evaluate(j, pe) == 0  # kelajak yo'q: baholanmaydi
    assert all(f["status"] == "open" for f in j["forecasts"])
    assert fc.evaluate(j, p) == len(new)
    for f in j["forecasts"]:
        assert f["status"] == "done"
        r = f["result"]
        assert abs(r["excess"] - (r["ret"] - r["spy"])) < 1e-4


def test_evaluation_math_matches_manual():
    pm, p = _panel()
    cut = len(p.dates) - 30
    pe = hs.Panel({t: df.iloc[:cut] for t, df in pm.items()})
    j = fc.empty_journal()
    fc.add_forecasts(j, fc.make_forecasts(pe, {t: df.iloc[:cut] for t, df in pm.items()}))
    fc.evaluate(j, p)
    f = [x for x in j["forecasts"] if x["method"] == "momentum"][0]
    i = list(p.dates).index(p.dates[cut - 1])
    t = f["picks"][0]["t"]
    exp = p.C[t].iloc[i + 15] * (1 - fc.COST) / (p.O[t].iloc[i + 1] * (1 + fc.COST)) - 1
    assert abs(f["result"]["per_ticker"][t] - exp) < 1e-4


def test_summary_and_render_no_buy_language():
    pm, p = _panel()
    cut = len(p.dates) - 40
    pm_e = {t: df.iloc[:cut] for t, df in pm.items()}
    pe = hs.Panel(pm_e)
    j = fc.empty_journal()
    new = fc.make_forecasts(pe, pm_e)
    fc.add_forecasts(j, new)
    fc.evaluate(j, p)
    s = fc.summarize(j)
    assert s["momentum"]["n"] == 1
    text = "\n".join(fc.render(j, new, "2026-01-01")).lower()
    assert "sotib ol" not in text and "tavsiyasi emas" in text
    assert all(len(m) <= 3600 for m in fc.render(j, new, "x"))


def test_enrich_records_errors_and_flags():
    import types
    pm, p = _panel()
    new = fc.make_forecasts(p, pm)
    ok = types.SimpleNamespace(data_ok=True, days_to_earnings=7, sector="X", extra={"revenueGrowth": 0.1}, debt_to_equity=0.5,
                               raw_sector="Tech")
    calls = {"n": 0}

    def ff(t):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("tarmoq")
        return ok

    fc.enrich(new, ff, lambda t: (50.0, "x", "empty"))
    its = [i for f in new if f["method"] != "tasodifiy" for i in f["picks"]]
    assert any(i["tahlil"].get("fund_status", "").startswith("xato") for i in its)
    assert any("fund" in i["tahlil"] and i["tahlil"]["earn_days"] == 7 for i in its)
    assert all(i["tahlil"]["news_status"] == "empty" for i in its)
    assert all("tahlil" not in i for f in new if f["method"] == "tasodifiy" for i in f["picks"])
    msg = "\n".join(fc.render(fc.empty_journal(), new, "x"))
    assert "hisobot oynada" in msg
