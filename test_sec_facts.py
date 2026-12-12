from datetime import date
import pytest
import sec_facts
import scanner
import radar


def sample():
    facts = {}
    for tag, multiple in [("Revenues",10),("NetIncomeLoss",1),("OperatingIncomeLoss",2),
                          ("NetCashProvidedByUsedInOperatingActivities",3),
                          ("PaymentsToAcquirePropertyPlantAndEquipment",1)]:
        records = []
        for year, amt in [(2024,10),(2025,12),(2026,14)]:
            for end, scale, form in [("06-30",.5,"10-Q"),("12-31",1,"10-K")]:
                records.append(dict(start=f"{year}-01-01",end=f"{year}-{end}",val=amt*multiple*scale,
                                    filed=f"{year}-{end}",form=form))
        facts[tag] = {"units":{"USD":records}}
    facts["StockholdersEquity"] = {"units":{"USD":[dict(end=f"{y}-06-30",filed=f"{y}-07-21",val=50,form="10-Q")
                                                     for y in (2025,2026)]}}
    return facts


def test_ttm_and_no_future_filing():
    facts = sample()
    x,end = sec_facts.metrics(facts,date(2026,8,1),50)
    assert end == date(2026,6,30)
    assert x["totalRevenue"] == 130
    assert x["revenueGrowth"] == pytest.approx(130/110-1)
    assert x["freeCashflow"] == 26
    assert x["returnOnEquity"] == .26
    assert "trailingPE" not in x and "debtToEquity" not in x
    assert sec_facts.metrics(facts,date(2030,1,1),50) == ({},None)


def test_preserve_primary_and_missing_dates(monkeypatch):
    monkeypatch.setattr(sec_facts,"facts_for",lambda symbol: sample())
    f = scanner.FundamentalMetrics(extra={"operatingMargins":.38})
    sec_facts.supplement(f,"TEST",50,date(2026,8,1))
    assert f.extra["operatingMargins"] == .38
    assert f.days_to_earnings is None
    assert f.data_ok and f.roe_pct == 26


def test_calendar_fails_closed(monkeypatch):
    import requests
    class Calendar:
        def is_session(self, day):
            return True
    def fail(*args,**kwargs):
        raise requests.Timeout()
    monkeypatch.setattr(requests,"get",fail)
    assert radar.near_reports(date(2026,8,1),Calendar(),{"TEST"}) == ({},0)


def test_quarters():
    import pandas as pd
    from statements import derive
    dates=pd.to_datetime(["2026-09-30","2026-06-30","2026-03-31","2025-12-31","2025-09-30"])
    t=pd.DataFrame([[120,110,90,80,100],[10]*5,[2]*5,[20]*5,[5]*5,[100]*5,[40]*5],
        columns=dates,index=["Total Revenue","Net Income","Diluted EPS","Operating Income",
                             "Free Cash Flow","Stockholders Equity","Total Debt"])
    x,_=derive(t,t,t,date(2026,12,12),80)
    assert x["trailingPE"]==10 and x["freeCashflow"]==20 and x["debtToEquity"]==40
    assert x["revenueGrowth"]==pytest.approx(.2) and x["operatingMargins"]==.2
    assert derive(t.drop(columns=dates[2]),t,t,date(2026,12,12),80)==({},None)
    t.loc["Free Cash Flow",dates[1]]=float("nan")
    assert "freeCashflow" not in derive(t,t,t,date(2026,12,12),80)[0]


def test_operating_revenue_and_pe_basis():
    from statements import derive
    import pandas as pd
    dates = pd.to_datetime(["2026-09-30","2026-06-30","2026-03-31","2025-12-31","2025-09-30"])
    frame = pd.DataFrame([[100]*5,[10]*5,[20]*5,[8]*5,[50]*5,[10]*5,[10]*5,[8]*5],
        index=["Operating Revenue","Net Income","Operating Income","Free Cash Flow","Stockholders Equity",
               "Total Debt","Ordinary Shares Number","Net Income Common Stockholders"],columns=dates)
    x,_=derive(frame,frame,frame,date(2026,12,12),32)
    assert x["operatingRevenueUsed"] and x["totalRevenue"]==400
    assert x["peDerived"] and x["trailingPE"]==10
