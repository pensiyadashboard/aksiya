"""US-listed common equity directory and explicit coverage diagnostics."""
import csv
import io
import re
import requests
import pandas as pd

ROOT = "https://www.nasdaqtrader.com/dynamic/SymDir/"
NON_STOCK = re.compile(r"\b(warrants?|rights?|preferred|preference|debentures?|notes?|bonds?|etns?|etfs?|units?|depositary shares|closed.end fund)\b", re.I)
EQUITY = re.compile(r"\b(common (?:stock|shares?|units? of beneficial interest)|ordinary shares?|voting shares?|shares of beneficial interest|capital stock|common equity|common shs)\b", re.I)


def parse(text, companies=None):
    result = {}
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff")), delimiter="|"):
        ticker = (row.get("ACT Symbol") or row.get("Symbol") or "").strip()
        name = row.get("Security Name") or ""
        if row.get("Test Issue") != "N" or row.get("ETF") != "N":
            continue
        if not re.fullmatch(r"[A-Z]{1,6}(?:[.-][A-Z])?", ticker):
            continue
        if NON_STOCK.search(name) or not EQUITY.search(name):
            continue
        if companies is not None:
            label = re.split(r" - | (?:Class [A-Z] |Common Stock|Common Shares|Ordinary Shares)", name, maxsplit=1, flags=re.I)[0]
            companies[ticker.replace(".", "-")] = label.strip()[:42]
        result[ticker.replace(".", "-")] = row.get("Listing Exchange") or row.get("Exchange") or "Q"
    return result


def directory(companies=None):
    def get(file):
        resp = requests.get(ROOT+file+".txt", timeout=25)
        resp.raise_for_status()
        if "File Creation Time" not in resp.text:
            raise ValueError("Incomplete symbol list")
        return parse(resp.text, companies)
    for files in [("nasdaqlisted", "otherlisted"), ("nasdaqtraded",)]:
        try:
            symbols = {}
            for file in files:
                symbols.update(get(file))
            if len(symbols) >= 3000 and len(set(symbols.values())) >= 3:
                print("Directory", files, len(symbols), flush=True)
                return symbols
        except (ValueError, requests.RequestException) as exc:
            print("Directory unavailable", type(exc).__name__, flush=True)
    raise RuntimeError("AQSh ro‘yxati yetarli emas. Eski hisobot sanasini tekshiring.")


def reasons(c, v):
    median = (c*v).rolling(20).median().iloc[-1]
    state = pd.Series("Yaroqli", index=c.columns)
    state[median < 10e6] = "Aylanma $10 mln dan past"
    state[c.iloc[-1] < 5] = "Narx $5 dan past"
    state[(v.iloc[-1] <= 0) | median.isna()] = "Hajm yetarli emas"
    state[c.tail(61).count() < 61] = "61 sessiya tarixi to‘liq emas"
    state[c.iloc[-1].isna()] = "Oxirgi narx yo‘q"
    return state


def audit(names, exchanges, c, v):
    status = reasons(c, v).reindex(names, fill_value="Yuklanmadi")
    out = pd.DataFrame({"exchange": pd.Series(exchanges), "reason": status,
                        "close": c.iloc[-1], "median20": (c*v).tail(20).median(),
                        "sessions": c.count()}).reindex(names)
    out.to_csv("radar-coverage.csv", index_label="ticker")
    return " | ".join(f"{key} {num}" for key,num in status.value_counts().items())
