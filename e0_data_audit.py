"""E0: bepul ma'lumot auditi — survivorship qanchalik jiddiy? (faqat tadqiqot, Telegram'siz)

Savol: 2016-12 .. hozirgacha S&P 500 ga KIRGAN BARCHA kompaniyalar (point-in-time a'zolik)
uchun bepul manba (yfinance) narx beradimi? Hozirgi botdagi "bugungi tarkib" universe'i
tarixiy a'zolikdan qanchalik farq qiladi?

Manba: github.com/fja05680/sp500 "S&P 500 Historical Components & Changes (Updated).csv"
(Clenow "Trading Evolved" + Wikipedia o'zgarishlari, qo'lda yangilanadi). Fayl sha256 bilan
qayd etiladi; mos kelmasa natija "pinned emas" deb belgilanadi (yashirilmaydi).

    python e0_data_audit.py --out e0_out              # Actions'da (Yahoo/Wikipedia kerak)
    python e0_data_audit.py --membership hist.csv --prices-demo --out e0d   # offline kod tekshiruvi
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

MEMBERSHIP_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                  "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
# 2026-12-11 da yuklab olingan nusxa (oxirgi qator 2026-08-18). Boshqa bo'lsa, hisobotda aytiladi.
EXPECTED_SHA256 = "36326709d46d6cd25834de5df457b16f5f96fad3a06b9beac28f7b88aa0b0d54"
START = "2016-12-12"  # 2B muzlatilgan ma'lumot boshlanishi bilan bir xil
FULL, PARTIAL = 0.95, 0.05


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_membership(raw: bytes) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    d["set"] = d["tickers"].map(lambda s: frozenset(t.strip() for t in str(s).split(",") if t.strip()))
    return d[["date", "set"]]


def yahoo_symbol(t: str) -> str:
    return t.replace(".", "-")


def membership_days(m: pd.DataFrame, days: pd.DatetimeIndex) -> Dict[str, pd.DatetimeIndex]:
    """Har savdo kuni uchun o'sha kungacha bo'lgan oxirgi snapshot (asof) bo'yicha a'zolar."""
    snap_idx = m["date"].searchsorted(days, side="right") - 1
    out: Dict[str, List[pd.Timestamp]] = {}
    for day, k in zip(days, snap_idx):
        if k < 0:
            continue
        for t in m["set"].iat[k]:
            out.setdefault(t, []).append(day)
    return {t: pd.DatetimeIndex(v) for t, v in out.items()}


def coverage_table(mdays: Dict[str, pd.DatetimeIndex], closes: Dict[str, pd.Series],
                   current: Set[str]) -> pd.DataFrame:
    rows = []
    for t, days in mdays.items():
        s = closes.get(yahoo_symbol(t))
        have = int(s.reindex(days).notna().sum()) if s is not None else 0
        rows.append({"ticker": t, "member_days": len(days), "price_days": have,
                     "coverage": have / len(days) if len(days) else 0.0,
                     "first_member": days.min().date(), "last_member": days.max().date(),
                     "still_member": t in current})
    df = pd.DataFrame(rows).sort_values(["coverage", "member_days"], ascending=[True, False])
    df["class"] = np.where(df["coverage"] >= FULL, "to'liq", np.where(df["coverage"] > PARTIAL, "qisman", "yo'q"))
    return df


def ew_returns(closes: Dict[str, pd.Series], mdays: Dict[str, pd.DatetimeIndex], days: pd.DatetimeIndex,
               only: Optional[Set[str]] = None) -> pd.Series:
    """Kunlik teng vaznli daromad: d kuni a'zo (yoki `only` to'plamidagi) va narxi bor aksiyalar."""
    px = pd.DataFrame({t: closes[yahoo_symbol(t)].reindex(days) for t in mdays if yahoo_symbol(t) in closes})
    r = px.pct_change(fill_method=None)
    mask = pd.DataFrame(False, index=days, columns=px.columns)
    for t in px.columns:
        if only is not None:
            mask[t] = t in only
        else:
            mask.loc[mask.index.isin(mdays[t]), t] = True
    # a'zolik d-1 yopilishida ma'lum bo'lishi kerak: kechagi a'zolik bilan bugungi daromad
    mask = mask.shift(1, fill_value=False)
    return r.where(mask).mean(axis=1, skipna=True).fillna(0.0)


def cagr(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    return (eq.iloc[-1] ** (1 / yrs) - 1) * 100 if yrs > 0 else float("nan")


def render(o: Dict) -> str:
    m, c = o["manifest"], o["coverage"]
    L = ["# E0: bepul ma'lumot auditi (point-in-time S&P 500 va yfinance)", "",
         "> Tadqiqot. Savdo tavsiyasi emas. Telegram'ga yuborilmaydi. LIVE qulflangan.", "",
         f"- Commit `{m['commit']}` · {m['created_utc']} · python {m['python']}",
         f"- A'zolik fayli sha256 `{m['membership_sha256'][:16]}…` — "
         + ("kutilgan nusxa bilan **bir xil** (pinned)" if m["pinned"] else "**kutilgan nusxadan FARQ qiladi** (manba yangilangan)"),
         f"- A'zolik fayli oxirgi sanasi: **{m['membership_last_date']}** (bugungacha bo'lgan o'zgarishlar kiritilmagan bo'lishi mumkin)",
         f"- Davr: {m['start']} — {m['end']} ({m['trading_days']} savdo kuni, SPY taqvimi)", "",
         "## 1. Qamrov: davr ichida S&P 500 a'zosi bo'lgan har bir kompaniya uchun narx bormi?", "",
         f"- Davr ichida a'zo bo'lgan noyob tikerlar: **{c['unique_members']}**; hozir ham a'zo: {c['still_members']}; chiqib ketgan: **{c['departed']}**",
         f"- A'zo-kunlar bo'yicha narx qamrovi: **{c['member_day_coverage']:.1f}%** "
         f"(hozirgi a'zolar: {c['member_day_coverage_current']:.1f}%, chiqib ketganlar: **{c['member_day_coverage_departed']:.1f}%**)",
         f"- Tikerlar: to'liq (≥95%) {c['n_full']}, qisman {c['n_partial']}, umuman yo'q **{c['n_none']}**. "
         f"Chiqib ketganlardan narxi umuman yo'q: **{c['departed_none']} / {c['departed']}**", "",
         "| Yil | O'rtacha a'zolar soni | Narxi bor a'zolar (%) |", "|---|---|---|"]
    for y, v in o["by_year"].items():
        L.append(f"| {y} | {v['members']:.0f} | {v['pct']:.1f}% |")
    L += ["", "## 2. Survivorship ta'sirining bahosi (teng vaznli, kunlik, xarajatsiz)", "",
          "| Universe | CAGR | Izoh |", "|---|---|---|",
          f"| Bugungi tarkib (bot ishlatadigan, survivor) | {o['ew']['survivor']:+.2f}% | o'tmishga bugungi ro'yxat qo'llanadi |",
          f"| Point-in-time a'zolar, faqat narxi borlari | {o['ew']['pit_available']:+.2f}% | yo'qolganlar tashlab ketiladi (hali ham optimistik) |",
          f"| SPY | {o['ew']['spy']:+.2f}% | haqiqiy indeks (kapital vaznli) |", "",
          f"Farq (survivor − PIT-mavjud): **{o['ew']['survivor'] - o['ew']['pit_available']:+.2f} pp/yil**. Bu — bugungi ro'yxatni o'tmishga qo'llash "
          "qancha optimistik ekanining o'lchangan bahosi. Narxi umuman yo'q kompaniyalar bunga kirmagan; ular nom o'zgarishlari (masalan FB→META), "
          "qo'shib olinishlar (ko'pincha mukofot bilan) va bankrotliklar aralashmasi, shuning uchun ularning ta'sir yo'nalishi noma'lum.", "",
          "## 3. A'zolik fayli va bugungi Wikipedia ro'yxati", "",
          f"- Fayl oxirgi snapshot: {c['last_snapshot_n']} ta; bugungi Wikipedia (skaner manbasi): {o['wiki']['n']} ta",
          f"- Faylda bor, Wikipedia'da yo'q: {', '.join(o['wiki']['only_file']) or '—'}",
          f"- Wikipedia'da bor, faylda yo'q: {', '.join(o['wiki']['only_wiki']) or '—'}", "",
          "## 4. Narxi umuman yo'q chiqib ketgan kompaniyalar (eng uzoq a'zo bo'lganlari)", "",
          ", ".join(o["missing_departed_top"]) or "—", "",
          "## Xulosa", ""] + [f"- {x}" for x in o["conclusion"]] + ["", "## Cheklovlar", ""] + [f"- {x}" for x in m["limitations"]]
    return "\n".join(L)


LIMITATIONS = [
    "A'zolik fayli uchinchi tomon tomonidan qo'lda yuritiladi (Wikipedia + Clenow); xatolar bo'lishi mumkin, muallif buni tan oladi.",
    "Tiker nomi o'zgargan kompaniyalar (masalan, FB→META) eski nomda yfinance'da topilmasligi mumkin — bu 'yo'q' sifatida sanaladi, "
    "ya'ni qamrov biroz past baholanishi mumkin; aksincha, eski tiker yangi boshqa kompaniyaga berilgan bo'lsa, noto'g'ri narx olinishi mumkin.",
    "yfinance auto_adjust=True; delisting daromadi yo'q. EW CAGR xarajatsiz, faqat taqqoslash uchun.",
    "Natija narx qamrovini o'lchaydi, strategiya samaradorligini emas.",
    "'Chiqib ketgan' = fayldagi oxirgi snapshotda yo'q tiker: nom o'zgarishi, qo'shib olinish, indeksdan chiqarilish va delisting birga sanaladi.",
]


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--membership", help="lokal CSV (aks holda URL'dan yuklanadi)")
    ap.add_argument("--prices-demo", action="store_true", help="offline: sun'iy narxlar (faqat kod tekshiruvi)")
    ap.add_argument("--out", default="e0_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    raw = open(a.membership, "rb").read() if a.membership else urllib.request.urlopen(MEMBERSHIP_URL, timeout=60).read()
    sha = sha256(raw)
    with open(os.path.join(a.out, "membership.csv"), "wb") as fh:
        fh.write(raw)
    m = load_membership(raw)
    cutoff = m["date"].searchsorted(pd.Timestamp(START), side="right") - 1
    m_win = m.iloc[max(cutoff, 0):].reset_index(drop=True)
    all_members = sorted(set().union(*m_win["set"]))
    current = set(m["set"].iat[-1])

    if a.prices_demo:
        rng = np.random.default_rng(0)
        days = pd.bdate_range(START, "2026-12-10")
        closes = {yahoo_symbol(t): pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, len(days)))), index=days)
                  for t in all_members if rng.random() < .8}
        spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(.0004, .01, len(days)))), index=days)
        wiki: List[str] = sorted(yahoo_symbol(t) for t in current)
    else:
        import yfinance as yf
        import scanner
        syms = sorted({yahoo_symbol(t) for t in all_members} | {"SPY"})
        closes = {}
        for i in range(0, len(syms), 100):
            batch = syms[i:i + 100]
            print(f"yfinance: {i + 1}..{i + len(batch)} / {len(syms)}")
            df = yf.download(batch, start=START, auto_adjust=True, progress=False, threads=True, group_by="ticker")
            for s in batch:
                try:
                    c = df[s]["Close"] if len(batch) > 1 else df["Close"]
                except KeyError:
                    continue
                c = c.dropna()
                if len(c):
                    closes[s] = c
        spy = closes.pop("SPY")
        wl, _ = scanner.load_universe("sp500", "all")
        wiki = sorted(wl)

    days = pd.DatetimeIndex(spy.index)
    mdays = membership_days(m, days)
    mdays = {t: v for t, v in mdays.items() if len(v)}
    cov = coverage_table(mdays, closes, current)
    cov.to_csv(os.path.join(a.out, "coverage_by_ticker.csv"), index=False)
    dep = cov[~cov["still_member"]]
    cur = cov[cov["still_member"]]

    def pct(df):
        return df["price_days"].sum() / max(df["member_days"].sum(), 1) * 100

    by_year = {}
    for y in sorted(set(days.year)):
        yd = days[days.year == y]
        n_mem = np.mean([sum(1 for t, v in mdays.items() if d in v) for d in yd[::21]]) if len(yd) else 0
        tot = sum(int(v[v.year == y].size) for v in mdays.values())
        have = sum(int(closes[yahoo_symbol(t)].reindex(v[v.year == y]).notna().sum())
                   for t, v in mdays.items() if yahoo_symbol(t) in closes)
        by_year[int(y)] = {"members": float(n_mem), "pct": have / max(tot, 1) * 100}

    # Bot amalda shunday qiladi: BUGUNGI Wikipedia ro'yxatini butun tarixga qo'llaydi.
    wiki_px = pd.DataFrame({s: closes[s].reindex(days) for s in (yahoo_symbol(w) for w in wiki) if s in closes})
    surv = wiki_px.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
    pit = ew_returns(closes, mdays, days)
    spy_r = spy.pct_change().fillna(0.0)
    ew = {"survivor": cagr(surv), "pit_available": cagr(pit), "spy": cagr(spy_r)}

    norm = lambda xs: {x.replace("-", ".") for x in xs}  # noqa: E731
    only_file = sorted(norm(current) - norm(wiki))
    only_wiki = sorted(norm(wiki) - norm(current))
    missing_dep = dep[dep["class"] == "yo'q"].sort_values("member_days", ascending=False)["ticker"].head(40).tolist()

    c = {"unique_members": len(mdays), "still_members": int(cov["still_member"].sum()), "departed": len(dep),
         "member_day_coverage": pct(cov), "member_day_coverage_current": pct(cur), "member_day_coverage_departed": pct(dep),
         "n_full": int((cov["class"] == "to'liq").sum()), "n_partial": int((cov["class"] == "qisman").sum()),
         "n_none": int((cov["class"] == "yo'q").sum()), "departed_none": int((dep["class"] == "yo'q").sum()),
         "last_snapshot_n": len(current)}
    gap = ew["survivor"] - ew["pit_available"]
    conclusion = [
        f"Chiqib ketgan {c['departed']} kompaniyaning {c['departed_none']} tasi uchun yfinance umuman narx bermaydi; "
        f"chiqib ketganlar a'zo-kunlari qamrovi {c['member_day_coverage_departed']:.0f}%.",
        f"Bugungi tarkib bilan hisoblangan EW natija PIT (mavjud) dan {gap:+.2f} pp/yil farq qiladi (narxi yo'q kompaniyalarsiz o'lchangan).",
        "Narxi yo'q 'chiqib ketgan' tikerlarning bir qismi nom o'zgarishi (kompaniya yangi tiker ostida davom etadi) — bu tiker xaritasi bilan "
        "bepul tuzatiladi; qo'shib olingan/delisted kompaniyalar tarixi esa yfinance'da umuman yo'q.",
        ("Bepul ma'lumot bilan PIT sinov qisman mumkin, lekin yo'qolgan kompaniyalar (eng muhim salbiy holatlar) baribir tushib qoladi; "
         "universe-darajasidagi ishonchli xulosa uchun delisted narxli manba (Norgate/EODData/Sharadar/CRSP) kerak bo'ladi."
         if c["departed_none"] > 0.1 * max(c["departed"], 1) else
         "Bepul manba chiqib ketgan kompaniyalarning ko'pini qamraydi; PIT sinovni bepul ma'lumot bilan boshlash mumkin (qolgan bo'shliqlar ro'yxatda)."),
        "Bu audit hech qanday strategiyani tasdiqlamaydi yoki rad etmaydi.",
    ]
    manifest = {"commit": os.popen("git rev-parse HEAD 2>/dev/null").read().strip() or "nomaʼlum",
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": sys.version.split()[0],
                "membership_url": MEMBERSHIP_URL, "membership_sha256": sha, "pinned": sha == EXPECTED_SHA256,
                "membership_last_date": str(m["date"].iat[-1].date()), "start": START, "end": str(days[-1].date()),
                "trading_days": len(days), "limitations": LIMITATIONS, "demo": bool(a.prices_demo)}
    out = {"manifest": manifest, "coverage": c, "by_year": by_year, "ew": ew,
           "wiki": {"n": len(wiki), "only_file": only_file, "only_wiki": only_wiki},
           "missing_departed_top": missing_dep, "conclusion": conclusion}
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    rep = render(out)
    if a.prices_demo:
        rep = "> **DEMO (sun'iy narxlar) — xulosa uchun EMAS**\n\n" + rep
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(rep)
    print(rep)
    summ = os.getenv("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as fh:
            fh.write(rep + "\n")
    return out


if __name__ == "__main__":
    main()
