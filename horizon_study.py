"""Uch muddatli oddiy prognoz usullarini 10 yillik ma'lumotda BIR MARTA sinash (qoidalar oldindan belgilangan).

Muddatlar (savdo sessiyalari): QISQA 4 (3–4 kun), O'RTA 15 (10–15 kun), UZOQ 60 (2–3 oy).
Har bir qaror kuni d (yopilishdan keyin) TOP 5 tanlanadi; kirish d+1 ochilishida, chiqish d+h yopilishida.
Xarajat: har tomonga 0.15% (komissiya 0.10% + slippage 0.05%). Benchmark: SPY xuddi shu oynada (xarajatsiz).
Qaror kunlari ustma-ust tushmaydi (har h sessiyada bir marta), shuning uchun davrlar mustaqilroq.

Qoidalar (2026-12-11 da QAT'IY belgilandi, natijaga qarab o'zgartirilmaydi):
  Umumiy likvidlik: narx ≥ $10, 20 kunlik o'rtacha dollar hajm ≥ $20M, ≥ 260 kunlik tarix.
  QISQA (4):  yopilish > SMA200 va 63 kunlik daromad > 0 (o'sish tendensiyasi); ball = −(5 kunlik daromad)
              → tendensiyadagi eng ko'p vaqtincha tushgan aksiyalar (qisqa muddatli qaytish g'oyasi).
  O'RTA (15): botning o'z V5 texnik balli (≥ 65, 52h maksimumdan ≤ 25% past); ball = texnik ball.
  UZOQ (60):  yopilish > SMA200; ball = 12-1 momentum (252 kunlik, oxirgi 21 kunsiz).
Bazalar: SPY; tasodifiy 5 ta (xuddi shu ruxsat etilgan to'plamdan, 200 marta).

Telegram'ga hech narsa yubormaydi. Savdo tavsiyasi emas.
    python horizon_study.py --data prices.csv.gz [--membership sp500_hist.csv] --out hz_out
    python horizon_study.py --demo --out hz_demo
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HORIZONS = {"QISQA (3–4 kun)": 4, "O'RTA (10–15 kun)": 15, "UZOQ (2–3 oy)": 60}
TOP = 5
COST = 0.0015  # bir tomonga
WARMUP = 260
RANDOM_DRAWS = 200
MIN_PRICE, MIN_DOLLAR = 10.0, 20e6


# --------------------------------------------------------------------------- ma'lumot
def load_frozen(path: str) -> Tuple[Dict[str, pd.DataFrame], str]:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"])
    cols = ["Open", "High", "Low", "Close", "Volume"]
    pm = {t: g.set_index("Date")[cols].astype(float) for t, g in df.groupby("Ticker", sort=True)}
    return pm, hashlib.sha256(raw).hexdigest()


def demo_map(n_days=1500, n=40, seed=3) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n_days)
    out = {}
    for k in range(n + 1):
        t = "SPY" if k == n else f"S{k:02d}"
        c = 50 * np.exp(np.cumsum(rng.normal(.0003, .015, n_days)))
        o = c * (1 + rng.normal(0, .003, n_days))
        out[t] = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * .99,
                               "Close": c, "Volume": 1e6}, index=idx)
    return out


class Panel:
    def __init__(self, pm: Dict[str, pd.DataFrame]):
        self.dates = pd.DatetimeIndex(pm["SPY"].index)
        self.tickers = sorted(t for t in pm if t not in ("SPY", "QQQ"))
        f = lambda col: pd.DataFrame({t: pm[t][col].reindex(self.dates) for t in self.tickers})  # noqa: E731
        self.O, self.H, self.L, self.C, self.V = (f(c) for c in ("Open", "High", "Low", "Close", "Volume"))
        self.spy_o = pm["SPY"]["Open"].reindex(self.dates)
        self.spy_c = pm["SPY"]["Close"].reindex(self.dates)
        self.hist = self.C.notna().cumsum()
        self.dollar = (self.C * self.V).rolling(20, min_periods=20).mean()
        self.sma200 = self.C.rolling(200, min_periods=200).mean()
        self.eligible = (self.C >= MIN_PRICE) & (self.dollar >= MIN_DOLLAR) & (self.hist >= WARMUP)


def scores_short(p: Panel) -> pd.DataFrame:
    ok = p.eligible & (p.C > p.sma200) & (p.C / p.C.shift(63) - 1 > 0)
    return (-(p.C / p.C.shift(5) - 1)).where(ok)


def scores_long(p: Panel) -> pd.DataFrame:
    ok = p.eligible & (p.C > p.sma200)
    return (p.C.shift(21) / p.C.shift(252) - 1).where(ok)


def scores_mid(p: Panel, pm: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Botning o'z V5 texnik balli (scanner/analysis_v5 funksiyalari), har tiker uchun butun tarix bo'yicha."""
    import scanner as s
    from analysis_v5 import technical_v5
    spy = pm["SPY"]
    out = {}
    for t in p.tickers:
        df = pm[t].reindex(p.dates).dropna(subset=["Close"])
        if len(df) < WARMUP:
            continue
        ind = s.compute_indicators(df)
        tv = technical_v5(ind, s.rolling_rs_vs_spy(ind, spy), s.dist_52w_series(ind))
        dist = s.dist_52w_series(ind)
        out[t] = tv.where((tv >= 65) & (dist >= -25.0))
    sc = pd.DataFrame(out).reindex(index=p.dates, columns=p.tickers)
    return sc.where(p.eligible)


# --------------------------------------------------------------------------- sinov
EXIT_POLICIES = ("last_close", "worst", "legacy")


def exit_prices(p: Panel, e: int, x: int, tickers, policy: str = "last_close") -> Tuple[pd.Series, pd.Series]:
    """Chiqish narxi KELAJAKNI BILMASDAN tanlangan aksiyalar uchun.

    Qaror kuni d da aksiya x = d+h kuni savdoda bo'lishi-bo'lmasligi noma'lum. Shuning uchun tanlov chiqish narxiga
    bog'liq bo'lmasligi kerak. x kuni yopilish yo'q bo'lsa (savdo to'xtagan, qo'shib olingan, delist):
      last_close : e..x oralig'idagi oxirgi mavjud yopilish (pozitsiya o'sha narxda yopilgan deb olinadi);
      worst      : chiqish narxi 0, ya'ni -100% (eng yomon chegaraviy baho, sezgirlik sinovi uchun).
    Qaytaradi: (chiqish narxlari, chiqish narxi x kuni bo'lmaganlar belgisi).
    """
    cx = p.C.iloc[x].reindex(tickers)
    missing = ~(cx > 0)
    if missing.any():
        if policy == "worst":
            cx = cx.where(~missing, 0.0)
        else:
            win = p.C.iloc[e:x + 1].reindex(columns=tickers)
            last = win.where(win > 0).ffill().iloc[-1]
            cx = cx.where(~missing, last)
    return cx, missing


ENTRY_POLICIES = ("cash", "skip")


def run_horizon(p: Panel, sc: pd.DataFrame, h: int, members: Optional[pd.DataFrame], rng,
                exit_policy: str = "last_close", phase: int = 0, entry_policy: str = "cash") -> pd.DataFrame:
    """TOP 5 ni har h sessiyada tanlaydi.

    exit_policy="legacy" — 2026-12-11 dagi eski xatti-harakat: nomzodlar d+h kuni yopilish narxi BORLAR bilan
    cheklanardi. Bu kelajakka qarash (look-ahead): d kuni aksiya h kundan keyin savdoda bo'lishi noma'lum.
    Faqat eski natijalarni qayta hosil qilish va taqqoslash uchun qoldirildi (kirish ham "skip" kabi).
    entry_policy — d+1 kuni ochilish narxi yo'q (savdo to'xtagan) aksiya bilan nima qilinadi:
      cash : TOP 5 faqat d kunidagi ball bilan tanlanadi; ochilmagan aksiyaning ulushi naqd (0%) qoladi.
             Tasodifiy taqqoslash ham xuddi shu qoida bilan (ochilmagan = 0%). Bu qaror vaqtidagi haqiqiy holat.
      skip : ochilmaganlar ballga qarashdan OLDIN chiqariladi, ya'ni o'rniga 6-, 7-o'rin kiradi. d+1 ochilishi
             d kuni noma'lum, shuning uchun bu ham kichik kelajakka qarash; faqat taqqoslash uchun.
    phase — birinchi qaror kuni WARMUP+phase (natijaning boshlang'ich kunga sezgirligini tekshirish uchun).
    """
    if exit_policy not in EXIT_POLICIES:
        raise ValueError(exit_policy)
    if entry_policy not in ENTRY_POLICIES:
        raise ValueError(entry_policy)
    legacy = exit_policy == "legacy"
    cash = entry_policy == "cash" and not legacy
    n = len(p.dates)
    rows = []
    d = WARMUP + int(phase)
    while d + h < n:
        s = sc.iloc[d]
        if members is not None:
            s = s.where(members.iloc[d])
        s = s.dropna()
        e, x = d + 1, d + h
        o = p.O.iloc[e].reindex(s.index)
        if legacy:
            c = p.C.iloc[x]
            s = s[s.index[(o > 0) & (c[s.index] > 0)]]
        elif not cash:
            s = s[s.index[o > 0]]
        if len(s) >= TOP:
            filled = o[s.index] > 0
            if legacy:
                cx, miss = c[s.index], pd.Series(False, index=s.index)
            else:
                cx, miss = exit_prices(p, e, x, s.index[filled], exit_policy)
                cx, miss = cx.reindex(s.index), miss.reindex(s.index, fill_value=False)
            pool = ((cx * (1 - COST)) / (o[s.index] * (1 + COST)) - 1).where(filled, 0.0)
            pick = s.sort_values(ascending=False, kind="stable").index[:TOP]
            rets = pool[pick]
            rand = np.array([pool.values[rng.choice(len(pool), TOP, replace=False)].mean() for _ in range(RANDOM_DRAWS)])
            spy = p.spy_c.iloc[x] / p.spy_o.iloc[e] - 1
            rows.append({"decision": p.dates[d], "exit": p.dates[x], "ret": float(rets.mean()), "spy": float(spy),
                         "pool_n": int(len(s)), "rand_med": float(np.median(rand)),
                         "rand_pct": float((rand < rets.mean()).mean() * 100),
                         "hit_stock": float((rets > spy).mean()), "picks": ",".join(pick),
                         "n_missing_exit": int(miss[pick].sum()),
                         "n_unfilled": int((~filled[pick]).sum())})
        d += h
    return pd.DataFrame(rows)


def summarize(r: pd.DataFrame, h: int) -> Dict:
    if r.empty:
        return {"n": 0}
    ex = r["ret"] - r["spy"]
    per_year = 252 / h
    eq = (1 + r["ret"]).cumprod()
    spy_eq = (1 + r["spy"]).cumprod()
    yrs = len(r) / per_year
    t = ex.mean() / (ex.std(ddof=1) / math.sqrt(len(ex))) if len(ex) > 2 and ex.std(ddof=1) > 0 else float("nan")
    yearly = r.assign(y=r["exit"].dt.year).groupby("y").apply(
        lambda g: pd.Series({"strat": (1 + g["ret"]).prod() - 1, "spy": (1 + g["spy"]).prod() - 1}), include_groups=False)
    last2 = r[r["exit"] >= r["exit"].max() - pd.Timedelta(days=730)]
    return {
        "n": int(len(r)), "years": round(yrs, 1),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) * 100, "spy_cagr": float(spy_eq.iloc[-1] ** (1 / yrs) - 1) * 100,
        "mean_period_ret": float(r["ret"].mean() * 100), "mean_period_spy": float(r["spy"].mean() * 100),
        "mean_excess": float(ex.mean() * 100), "t_excess": float(t),
        "hit_vs_spy": float((ex > 0).mean() * 100), "hit_stock_vs_spy": float(r["hit_stock"].mean() * 100),
        "beat_random_median": float((r["ret"] > r["rand_med"]).mean() * 100),
        "mean_random_pct": float(r["rand_pct"].mean()),
        "max_dd": float((eq / eq.cummax() - 1).min() * 100),
        "pos_years": int((yearly["strat"] > yearly["spy"]).sum()), "n_years": int(len(yearly)),
        "yearly": {int(y): {"strat": float(v["strat"] * 100), "spy": float(v["spy"] * 100)} for y, v in yearly.iterrows()},
        "last2y_mean_excess": float((last2["ret"] - last2["spy"]).mean() * 100), "last2y_n": int(len(last2)),
        "avg_pool": float(r["pool_n"].mean()),
    }


def verdict(s: Dict) -> str:
    if s.get("n", 0) == 0:
        return "ma'lumot yetarli emas"
    ok = (s["mean_excess"] > 0 and s["t_excess"] >= 2.0 and s["beat_random_median"] > 50
          and s["pos_years"] >= 0.6 * s["n_years"])
    return "✅ mezon bajarildi (faqat prospektiv kuzatuvga)" if ok else "❌ mezon bajarilmadi"


def load_membership(path: str, dates: pd.DatetimeIndex, tickers: List[str],
                    renames: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, str]:
    """renames — ticker_map.load_renames() natijasi: o'zgarish sanasidan oldingi eski tiker yangisi bilan
    almashtiriladi (nomi o'zgargan kompaniya PIT'dan noto'g'ri chiqib ketmasligi uchun)."""
    raw = open(path, "rb").read()
    m = pd.read_csv(io.BytesIO(raw), parse_dates=["date"]).sort_values("date")
    sets = [frozenset(x.replace(".", "-") for x in str(s).split(",")) for s in m["tickers"]]
    if renames is not None:
        import ticker_map
        sets = ticker_map.apply_renames(m["date"].reset_index(drop=True), sets, renames)
    k = m["date"].searchsorted(dates, side="right") - 1
    mat = np.zeros((len(dates), len(tickers)), dtype=bool)
    col = {t: j for j, t in enumerate(tickers)}
    for i, kk in enumerate(k):
        if kk < 0:
            continue
        for t in sets[kk]:
            j = col.get(t)
            if j is not None:
                mat[i, j] = True
    return pd.DataFrame(mat, index=dates, columns=tickers), hashlib.sha256(raw).hexdigest()


def render(o: Dict) -> str:
    L = ["# 3 muddatli oddiy prognoz usullari: 10 yillik bir martalik sinov", "",
         "> Savdo tavsiyasi emas. Qoidalar natijadan OLDIN belgilangan; bu hisobotdan keyin ham o'zgartirilmaydi. "
         "Ma'lumot 2B da ko'rilgan (toza OOS emas); haqiqiy sinov — bundan keyingi sanali prognozlar jurnali.", "",
         f"- Ma'lumot sha256 `{o['data_sha'][:16]}…`, {o['start']} — {o['end']}, {o['n_tickers']} ticker",
         f"- Xarajat: har tomonga {COST*100:.2f}%; TOP {TOP}; tasodifiy baza {RANDOM_DRAWS} ta tanlov/davr", ""]
    for uni, res in o["results"].items():
        L += [f"## Universe: {uni}", "",
              "| Muddat | Davrlar | Strategiya CAGR | SPY CAGR | O'rtacha davr: strat / SPY | O'rtacha ortiqcha | t | SPY dan yaxshi davrlar | Aksiya darajasida | Tasodifiydan yaxshi | Max DD | SPY dan yaxshi yillar | Oxirgi 2 yil ortiqcha | Xulosa |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for hz, s in res.items():
            if s.get("n", 0) == 0:
                L.append(f"| {hz} | 0 | — | — | — | — | — | — | — | — | — | — | — | ma'lumot yetarli emas |")
                continue
            L.append(f"| {hz} | {s['n']} | {s['cagr']:+.1f}% | {s['spy_cagr']:+.1f}% | {s['mean_period_ret']:+.2f}% / {s['mean_period_spy']:+.2f}% | "
                     f"{s['mean_excess']:+.2f}% | {s['t_excess']:.2f} | {s['hit_vs_spy']:.0f}% | {s['hit_stock_vs_spy']:.0f}% | "
                     f"{s['beat_random_median']:.0f}% | {s['max_dd']:.1f}% | {s['pos_years']}/{s['n_years']} | "
                     f"{s['last2y_mean_excess']:+.2f}% ({s['last2y_n']}) | {s['verdict']} |")
        L.append("")
        for hz, s in res.items():
            if s.get("n", 0):
                L.append(f"<details><summary>{hz}: yillar (strategiya / SPY)</summary>\n\n" + ", ".join(
                    f"{y}: {v['strat']:+.1f}% / {v['spy']:+.1f}%" for y, v in s["yearly"].items()) + "\n</details>\n")
    L += ["## Mezon (oldindan)", "", "O'rtacha ortiqcha > 0 VA t ≥ 2 VA tasodifiy medianadan > 50% davrda yaxshi VA ≥ 60% yillarda SPY dan yaxshi. "
          "Bajarilsa ham — faqat prospektiv kuzatuvga, pul bilan savdoga emas.", "",
          "## Cheklovlar", ""] + [f"- {x}" for x in o["limitations"]]
    return "\n".join(L)


LIMITATIONS = [
    "'Bugungi ro'yxat' universe'i survivorship bias'ga ega (E0: teng vaznli ≈ +5 pp/yil optimistik).",
    "'PIT' universe — o'sha kungi S&P 500 a'zolari, lekin faqat narxi bor (yfinance) kompaniyalar: chiqib ketganlarning ko'pi yo'q.",
    "Fundamental va yangilik tarixiy emas — faqat narx asosidagi qoidalar sinaldi. Gemini yangilik bahosi faqat oldinga (jurnal) sinaladi.",
    "Sham ichidagi stop/maqsad yo'q: oddiy 'ochilishda kirish — h kundan keyin yopilishda chiqish'. Bu botning hozirgi stop/maqsad tizimi emas.",
    "t — ustma-ust tushmaydigan davrlar bo'yicha oddiy t (iid taxmin). 3 usul × 2 universe = 6 sinov.",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data")
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--membership")
    ap.add_argument("--out", default="hz_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.demo:
        pm = demo_map()
        sha = "demo"
    else:
        pm, sha = load_frozen(a.data)
    p = Panel(pm)
    print(f"Panel: {len(p.dates)} kun, {len(p.tickers)} ticker")
    sc = {"QISQA (3–4 kun)": scores_short(p), "O'RTA (10–15 kun)": scores_mid(p, pm), "UZOQ (2–3 oy)": scores_long(p)}
    universes = {"bugungi ro'yxat (bot usuli)": None}
    mem_sha = None
    if a.membership:
        mem, mem_sha = load_membership(a.membership, p.dates, p.tickers)
        universes["PIT S&P 500 a'zolari (narxi borlari)"] = mem
    results, trades = {}, {}
    for uname, mem in universes.items():
        results[uname] = {}
        for hz, h in HORIZONS.items():
            rng = np.random.default_rng(12345)
            r = run_horizon(p, sc[hz], h, mem, rng)
            s = summarize(r, h)
            s["verdict"] = verdict(s)
            results[uname][hz] = s
            trades[f"{uname}|{hz}"] = r
            print(f"{uname} | {hz}: n={s.get('n')} ortiqcha={s.get('mean_excess', float('nan')):+.2f}% t={s.get('t_excess', float('nan')):.2f}")
    o = {"data_sha": sha, "membership_sha": mem_sha, "start": str(p.dates[0].date()), "end": str(p.dates[-1].date()),
         "n_tickers": len(p.tickers), "results": results, "limitations": LIMITATIONS,
         "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "python": sys.version.split()[0]}
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(o, fh, ensure_ascii=False, indent=1, default=str)
    for k, r in trades.items():
        r.to_csv(os.path.join(a.out, "periods_" + "".join(ch if ch.isalnum() else "_" for ch in k) + ".csv"), index=False)
    rep = render(o)
    if a.demo:
        rep = "> **DEMO (sun'iy ma'lumot) — xulosa uchun EMAS**\n\n" + rep
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(rep)
    print(rep)
    return o


if __name__ == "__main__":
    main()
