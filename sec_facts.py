"""SEC company facts. Only USD US-GAAP reports available by the scan date."""
from datetime import date, timedelta
from functools import lru_cache
import math
import os
import time
import requests

_last = 0.


def get(url):
    global _last
    time.sleep(max(0, .35 - (time.monotonic()-_last)))
    _last = time.monotonic()
    who = os.getenv("SEC_USER_AGENT") or "AksiyaRadar/1.0 (https://github.com/pensiyadashboard/aksiya)"
    res = requests.get(url, headers={"User-Agent": who}, timeout=15)
    res.raise_for_status()
    return res.json()


@lru_cache(maxsize=1)
def symbols():
    for file in ("company_tickers.json", "company_tickers_exchange.json"):
        try:
            data = get("https://www.sec.gov/files/"+file)
            if "data" in data:
                return {r[2]: int(r[0]) for r in data["data"]}
            return {r["ticker"]: int(r["cik_str"]) for r in data.values()}
        except Exception as exc:
            print("SEC ticker list", type(exc).__name__, str(exc)[:80])
    return {}


def facts_for(symbol):
    cik = symbols().get(symbol)
    if not cik:
        raise LookupError("CIK")
    raw = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010}.json")
    if int(raw["cik"]) != cik:
        raise ValueError("CIK mismatch")
    return raw["facts"]["us-gaap"]


def metrics(facts, asof, price):
    def series(tags, unit="USD"):
        rows = {}
        for tag in reversed(tags.split()):
            for r in facts.get(tag, {}).get("units", {}).get(unit, []):
                if r.get("form","").split("/")[0] not in ("10-Q","10-K"):
                    continue
                if not r.get("filed") or r["filed"] > asof.isoformat():
                    continue
                end = date.fromisoformat(r["end"])
                if not 0 <= (asof-end).days <= 1150:
                    continue
                start = date.fromisoformat(r["start"]) if r.get("start") else None
                key = (start, end)
                if math.isfinite(r["val"]) and (key not in rows or rows[key][0] <= r["filed"]):
                    rows[key] = (r["filed"], float(r["val"]))
        return {k:v for k,(_,v) in rows.items()}

    rev = series("RevenueFromContractWithCustomerExcludingAssessedTax Revenues SalesRevenueNet")
    income = series("NetIncomeLoss ProfitLoss")
    equity = series("StockholdersEquity StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
    common = set(rev) & set(income)
    ends = [e for s,e in common if s and (None,e) in equity and (asof-e).days <= 160]
    if not ends:
        return {}, None
    end = max(ends)
    def annual(e):
        return next((k for k in common if k[1]==e and k[0] and 345 <= (e-k[0]).days <= 380), None)
    def period(e):
        yr = annual(e)
        if yr:
            return [(yr,1)]
        # TTM = latest full year + current YTD - prior comparable YTD.
        for s,b in sorted(common, key=lambda k:k[0] or date.min):
            if not s or b != e or not 75 <= (e-s).days <= 290:
                continue
            prev = annual(s-timedelta(days=1))
            if prev:
                old = next((k for k in common if k[0]==prev[0] and abs((e-k[1]).days-365)<=8),None)
                if old:
                    return [(prev,1), ((s,e),1), (old,-1)]
        return []
    parts = period(end)
    if not parts:
        return {}, None
    prior = next((e for s,e in common if s and abs((end-e).days-365)<=8 and period(e)), None)
    def total(values, pieces=parts):
        if pieces and all(k in values for k,_ in pieces):
            return sum(sign*values[k] for k,sign in pieces)
    revenue, profit = total(rev), total(income)
    if revenue <= 0:
        return {}, None
    x = {"totalRevenue":revenue}
    if prior:
        for label, values, now in [("revenueGrowth",rev,revenue),("earningsGrowth",income,profit)]:
            old = total(values,period(prior))
            if old and old>0:
                x[label] = now/old-1
        old_eq = equity.get((None,prior))
        eq = equity[None,end]
        if old_eq and old_eq>0 and eq>0:
            x["returnOnEquity"] = profit/((eq+old_eq)/2)
    op = total(series("OperatingIncomeLoss"))
    if op is not None:
        x["operatingMargins"] = op/revenue
    cash = total(series("NetCashProvidedByUsedInOperatingActivities"))
    capex = total(series("PaymentsToAcquirePropertyPlantAndEquipment"))
    if cash is not None and capex is not None and capex>=0:
        x["freeCashflow"] = cash-capex
    # Do not add quarterly EPS. Use annual diluted EPS only for an annual period.
    eps = series("EarningsPerShareDiluted","USD/shares").get(annual(end))
    if eps and price>0:
        x.update(trailingEps=eps,trailingPE=price/eps)
    if "trailingPE" not in x:
        common_profit = total(series("NetIncomeLossAvailableToCommonStockholdersBasic"))
        shares = series("CommonStockSharesOutstanding","shares").get((None,end))
        if shares and shares > 0 and common_profit and price > 0:
            x["trailingPE"] = price*shares/common_profit
    debt = series("DebtAndFinanceLeaseObligations DebtCurrentAndNoncurrent").get((None,end))
    if debt is None:
        current = series("DebtCurrent").get((None,end))
        noncurrent = series("LongTermDebtNoncurrent").get((None,end))
        if current is not None and noncurrent is not None:
            debt = current+noncurrent
    if debt is not None and debt>=0 and equity[None,end]>0:
        x["debtToEquity"] = 100*debt/equity[None,end]
    return x, end


def supplement(fund, ticker, price, asof):
    x, end = metrics(facts_for(ticker), asof, price)
    if not x:
        return "SEC: mos davr yo‘q"
    old = dict(fund.extra or {})
    if old.get("totalRevenue") is not None or old.get("freeCashflow") is not None:
        # Keep cash flow and its denominator on the same reporting basis.
        x.pop("totalRevenue", None)
        x.pop("freeCashflow", None)
    for key,value in x.items():
        if old.get(key) is None and math.isfinite(value):
            old[key] = value
    fund.extra = old
    fund.data_ok = fund.data_ok or bool(x)
    if fund.debt_to_equity is None and old.get("debtToEquity") is not None:
        fund.debt_to_equity = old["debtToEquity"]/100
    if fund.pe_ratio is None:
        fund.pe_ratio = old.get("trailingPE")
    if fund.roe_pct is None and old.get("returnOnEquity") is not None:
        fund.roe_pct = 100*old["returnOnEquity"]
    if fund.revenue_growth_pct is None and old.get("revenueGrowth") is not None:
        fund.revenue_growth_pct = 100*old["revenueGrowth"]
    return f"SEC TTM {end}"
