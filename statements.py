"""Use reported statements separately from the summary quote endpoint."""
import math
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd


def derive(inc, cash, bal, today, price):
    dates = sorted((d for d in inc.columns if d.date() <= today), reverse=True)[:5]
    if len(dates)<4 or (today-dates[0].date()).days>160:
        return {}, None
    if any(not 70 <= (a-b).days <= 110 for a,b in zip(dates[:3],dates[1:4])):
        return {}, None
    def read(tab, key, d):
        if key in tab.index and d in tab.columns:
            val = tab.at[key,d]
            if pd.notna(val) and math.isfinite(float(val)):
                return float(val)
    revenue_key = "Total Revenue" if "Total Revenue" in inc.index else "Operating Revenue"
    def total(tab,key):
        vals = [read(tab,key,d) for d in dates[:4]]
        if None not in vals:
            return sum(vals)
    d = dates[0]
    x = {}
    rev = total(inc,revenue_key)
    profit = total(inc,"Net Income")
    op = total(inc,"Operating Income")
    if rev and rev>0:
        x["totalRevenue"] = rev
        if op is not None:
            x["operatingMargins"] = op/rev
        fcf = total(cash,"Free Cash Flow")
        if fcf is not None:
            x["freeCashflow"] = fcf
    eq = read(bal,"Stockholders Equity",d)
    debt = read(bal,"Total Debt",d)
    if eq and eq>0 and debt is not None and debt>=0:
        x["debtToEquity"] = debt/eq*100
    if len(dates)==5 and 350 <= (d-dates[4]).days <= 380:
        last = dates[4]
        old_eq = read(bal,"Stockholders Equity",last)
        if eq and eq>0 and old_eq and old_eq>0 and profit is not None:
            x["returnOnEquity"] = 2*profit/(eq+old_eq)
        for name, key in [("earningsGrowth","Net Income"),("revenueGrowth",revenue_key)]:
            cur, prev = read(inc,key,d), read(inc,key,last)
            if prev and prev>0 and cur is not None:
                x[name] = cur/prev-1
    eps = total(inc,"Diluted EPS")
    if eps and price and price>0:
        x.update(trailingEps=eps,trailingPE=price/eps)
    elif price and price>0:
        shares = read(bal,"Ordinary Shares Number",d)
        common = total(inc,"Net Income Common Stockholders")
        if shares and shares>0 and common:
            x["trailingPE"] = price*shares/common
            x["peDerived"] = True
    if revenue_key == "Operating Revenue" and rev:
        x["operatingRevenueUsed"] = True
    return x,d.date()


def fill(fund,symbol,window,price=None):
    import yfinance as yf
    now = datetime.now(ZoneInfo("America/New_York")).date()
    ticker = yf.Ticker(symbol)
    if fund.days_to_earnings is None:
        try:
            dates = ticker.earnings_dates
            ahead = [(d.date()-now).days for d in dates.index if d.date()>=now]
            if ahead and min(ahead)<=120:
                fund.days_to_earnings = min(ahead)
                fund.earnings_risk_15d = fund.earnings_risk_15d or min(ahead)<=window
        except Exception:
            pass
    x, end = derive(ticker.quarterly_income_stmt,ticker.quarterly_cashflow,
                    ticker.quarterly_balance_sheet,now,price)
    if not x:
        return "Choraklar to‘liq emas"
    if x.get("peDerived"):
        try:
            series = ticker.get_shares_full()
            latest = series.dropna().sort_index()
            latest = latest[[0 <= (now-t.date()).days <= 45 for t in latest.index]]
            current = float(latest.iloc[-1])
            reported = float(ticker.quarterly_balance_sheet.at["Ordinary Shares Number",pd.Timestamp(end)])
            if current>0 and abs(current/reported-1)<=.02:
                x["trailingPE"] *= current/reported
                x["sharesChecked"] = True
        except Exception:
            pass
    old = dict(fund.extra or {})
    if old.get("totalRevenue") is not None or old.get("freeCashflow") is not None:
        x.pop("totalRevenue",None)
        x.pop("freeCashflow",None)
    for k,v in x.items():
        if old.get(k) is None:
            old[k] = v
    fund.extra = old
    fund.data_ok = fund.data_ok or bool(x)
    if fund.pe_ratio is None:
        fund.pe_ratio = old.get("trailingPE")
    if fund.debt_to_equity is None and old.get("debtToEquity") is not None:
        fund.debt_to_equity = old["debtToEquity"]/100
    if fund.roe_pct is None and old.get("returnOnEquity") is not None:
        fund.roe_pct = old["returnOnEquity"]*100
    if fund.revenue_growth_pct is None and old.get("revenueGrowth") is not None:
        fund.revenue_growth_pct = old["revenueGrowth"]*100
    label = f"Yahoo choraklik {end}"
    if x.get("peDerived"):
        label += " · P/E hisoblandi (aksiya soni tekshirildi)" if x.get("sharesChecked") else " · P/E taxminiy"
    if x.get("operatingRevenueUsed"):
        label += " · operatsion tushum"
    return label
