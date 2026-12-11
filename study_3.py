"""3-bosqich: kam aylanmali strategiyalar tadqiqoti (oldindan ro'yxatga olingan protokol bo'yicha).

Protokol: aksiya-audit/bosqich-3/protokol.md (tajribadan OLDIN commit qilingan). Bu skript protokoldagi
5 gipotezani (H1–H5), N ∈ {10, 20} to'rini, benchmarklarni, nested walk-forward (embargo 21 kun),
blok-bootstrap va qabul mezonlarini AYNAN o'sha ko'rinishda bajaradi. Parametr natijaga qarab sozlanmaydi.

Telegram'ga hech narsa yubormaydi, bot holati/paper jurnalga tegmaydi. Savdo tavsiyasi emas.

    python study_3.py --download --years 10 --out s3        # yuklash + muzlatish + tadqiqot
    python study_3.py --data s3/prices.csv.gz --out s3b     # muzlatilgan ma'lumotdan aynan qayta tiklash
    python study_3.py --demo --out s3d                      # sun'iy (faqat kod tekshiruvi)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import backtest as bt
import study_2b as s2

LOOKBACK, SKIP, SMA_N, MIN_HIST = 252, 21, 200, 273
EMBARGO = 21
MIN_TRAIN_YEARS = 3


# --------------------------------------------------------------------------- #
# Ma'lumot paneli
# --------------------------------------------------------------------------- #
@dataclass
class Data:
    dates: pd.DatetimeIndex
    tickers: List[str]
    open: np.ndarray
    high: np.ndarray
    close: np.ndarray
    dollar_ma: np.ndarray
    hist: np.ndarray  # shu kungacha to'liq yopilish qatorlari soni
    spy_open: np.ndarray
    spy_close: np.ndarray


def build_data(pm: Dict[str, pd.DataFrame]) -> Data:
    spy = pm["SPY"]
    dates = pd.DatetimeIndex(spy.index)
    tickers = sorted(t for t in pm if t not in bt.INDEX_TICKERS)
    n, m = len(dates), len(tickers)
    O, H, C, D, Hn = (np.full((n, m), np.nan) for _ in range(5))
    for j, t in enumerate(tickers):
        df = pm[t].reindex(dates)
        O[:, j] = df["Open"].to_numpy(float)
        H[:, j] = df["High"].to_numpy(float)
        C[:, j] = df["Close"].to_numpy(float)
        dv = (df["Close"] * df["Volume"]).astype(float)
        D[:, j] = dv.rolling(20, min_periods=20).mean().to_numpy(float)
        Hn[:, j] = df["Close"].notna().cumsum().to_numpy(float)
    return Data(dates, tickers, O, H, C, D, Hn, spy["Open"].to_numpy(float), spy["Close"].astype(float).to_numpy())


def month_end_idx(dates: pd.DatetimeIndex) -> List[int]:
    """Har oyning oxirgi savdo kuni (signal kuni). Oxirgi oy faqat to'liq tugagan bo'lsa emas — oxirgi kunni ham
    olamiz, lekin bajarilish keyingi kunda bo'lgani uchun ma'lumotning oxirgi kuni signal bo'lmaydi."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    out = [int(g.iloc[-1]) for _, g in s.groupby([dates.year, dates.month])]
    return [i for i in out if i < len(dates) - 1]


# --------------------------------------------------------------------------- #
# Signallar (faqat d kunigacha ma'lumot)
# --------------------------------------------------------------------------- #
def eligible(d: Data, i: int, min_dollar: float = 20e6, min_price: float = 10.0) -> np.ndarray:
    c = d.close[i]
    return (np.nan_to_num(c) >= min_price) & (np.nan_to_num(d.dollar_ma[i]) >= min_dollar) & (d.hist[i] >= MIN_HIST)


def momentum_12_1(d: Data, i: int) -> np.ndarray:
    if i < LOOKBACK:
        return np.full(len(d.tickers), np.nan)
    return d.close[i - SKIP] / d.close[i - LOOKBACK] - 1.0


def near_high(d: Data, i: int) -> np.ndarray:
    if i < LOOKBACK:
        return np.full(len(d.tickers), np.nan)
    hi = np.nanmax(d.high[i - LOOKBACK + 1:i + 1], axis=0)
    return d.close[i] / hi


def spy_trend_on(d: Data, i: int) -> bool:
    if i < SMA_N:
        return False
    return bool(d.spy_close[i] > np.nanmean(d.spy_close[i - SMA_N + 1:i + 1]))


def ranked(score: np.ndarray, ok: np.ndarray) -> List[int]:
    idx = np.flatnonzero(ok & np.isfinite(score))
    return [int(j) for j in idx[np.argsort(-score[idx], kind="stable")]]


@dataclass(frozen=True)
class Config:
    hyp: str  # H1..H5, EW (benchmark)
    n: int = 10
    commission_pct: float = 0.001
    min_commission: float = 0.0
    slippage_pct: float = 0.0005
    capital: float = 10_000.0
    fractional: bool = False

    @property
    def key(self) -> str:
        return f"{self.hyp}/N{self.n}" if self.hyp in ("H1", "H2", "H3", "H4") else self.hyp


def targets(cfg: Config, d: Data, i: int, held: List[int]) -> Optional[List[int]]:
    """Signal kuni i yopilishida maqsad pozitsiyalar (ticker indekslari). None = SPY (H5 trend yoqilgan)."""
    if cfg.hyp == "H5":
        return None if spy_trend_on(d, i) else []
    ok = eligible(d, i)
    if cfg.hyp == "EW":
        return [int(j) for j in np.flatnonzero(ok)]
    if cfg.hyp == "H2" and not spy_trend_on(d, i):
        return []
    score = near_high(d, i) if cfg.hyp == "H4" else momentum_12_1(d, i)
    order = ranked(score, ok)
    if cfg.hyp in ("H3", "H4"):  # band: 2N ichida qolganlar ushlab turiladi
        top2 = set(order[:2 * cfg.n])
        keep = [j for j in held if j in top2]
        new = [j for j in order if j not in keep][: max(cfg.n - len(keep), 0)]
        return keep + new
    return order[: cfg.n]


# --------------------------------------------------------------------------- #
# Portfel simulyatori: oy oxiri signal -> keyingi kun ochilishida bajarilish, teng vazn
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    cfg: Config
    equity: pd.Series
    exposure: pd.Series
    realized: List[Tuple[pd.Timestamp, float]] = field(default_factory=list)  # (sana, $ natija) yopilgan/kamaytirilgan
    buys_notional: float = 0.0
    sells_notional: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0
    trades: int = 0


def simulate(d: Data, cfg: Config, start: int) -> Run:
    n = len(d.dates)
    comm, minc, slip = cfg.commission_pct, cfg.min_commission, cfg.slippage_pct
    SPY_J = -1
    cash = cfg.capital
    sh: Dict[int, float] = {}
    basis: Dict[int, float] = {}  # o'rtacha kirish narxi (komissiya bilan)
    last_px: Dict[int, float] = {}
    run = Run(cfg, pd.Series(dtype=float), pd.Series(dtype=float))
    signals = set(month_end_idx(d.dates))
    pending: Optional[Tuple[Optional[List[int]], float]] = None
    eq_v, ex_v = [], []

    def px_open(j: int, i: int) -> float:
        return d.spy_open[i] if j == SPY_J else d.open[i, j]

    def px_close(j: int, i: int) -> float:
        return d.spy_close[i] if j == SPY_J else d.close[i, j]

    def fee(notional: float) -> float:
        return max(minc, notional * comm) if notional > 0 else 0.0

    def floor_sh(x: float) -> float:
        if not math.isfinite(x) or x <= 0:
            return 0.0
        return math.floor(x * 1e4) / 1e4 if cfg.fractional else float(int(x))

    def sell(j: int, qty: float, i: int) -> None:
        nonlocal cash
        o = px_open(j, i)
        if not math.isfinite(o):
            o = last_px.get(j, float("nan"))  # ma'lumot yo'q: oxirgi ma'lum narx (belgilanadi)
            if not math.isfinite(o):
                return
        p = o * (1 - slip)
        notional = p * qty
        f = fee(notional)
        cash += notional - f
        run.realized.append((d.dates[i], (p - basis[j]) * qty - f))
        run.sells_notional += notional
        run.fees += f
        run.slippage += o * slip * qty
        run.trades += 1
        sh[j] -= qty
        if sh[j] <= 1e-9:
            sh.pop(j)
            basis.pop(j)

    def buy(j: int, qty: float, i: int) -> None:
        nonlocal cash
        o = px_open(j, i)
        p = o * (1 + slip)
        notional = p * qty
        f = fee(notional)
        cash -= notional + f
        old = sh.get(j, 0.0)
        basis[j] = (basis.get(j, 0.0) * old + notional + f) / (old + qty)
        sh[j] = old + qty
        run.buys_notional += notional
        run.fees += f
        run.slippage += o * slip * qty
        run.trades += 1

    for i in range(start, n):
        # 1) Bajarilish (kechagi signal) — ochilishda: avval sotish, keyin sotib olish.
        if pending is not None:
            tgt, eq_sig = pending
            pending = None
            want = [SPY_J] if tgt is None else tgt
            want = [j for j in want if math.isfinite(px_open(j, i))]
            for j in list(sh):
                if j not in want:
                    sell(j, sh[j], i)
            if want:
                tv = eq_sig / len(want)  # teng vazn, signal kunidagi kapital bo'yicha
                # kamaytirish (sotish) avval
                for j in want:
                    o = px_open(j, i)
                    tq = floor_sh(tv / (o * (1 + slip) * (1 + comm)))
                    cur = sh.get(j, 0.0)
                    if cur > tq + 1e-9:
                        sell(j, cur - tq, i)
                for j in want:
                    o = px_open(j, i)
                    tq = floor_sh(tv / (o * (1 + slip) * (1 + comm)))
                    add = tq - sh.get(j, 0.0)
                    if add <= 1e-9:
                        continue
                    afford = floor_sh((cash - minc) / (o * (1 + slip) * (1 + comm)))
                    add = min(add, afford)
                    if add > 0:
                        buy(j, add, i)
        # 2) Kun oxiri baholash
        val = 0.0
        for j, q in sh.items():
            c = px_close(j, i)
            if math.isfinite(c):
                last_px[j] = c
            val += q * last_px.get(j, basis[j])
        eq = cash + val
        eq_v.append(eq)
        ex_v.append(val / eq if eq > 0 else 0.0)
        # 3) Signal (oy oxiri yopilishi)
        if i in signals and i < n - 1:
            held = [j for j in sh if j != SPY_J]
            pending = (targets(cfg, d, i, held), eq)
    idx = d.dates[start:]
    run.equity = pd.Series(eq_v, index=idx)
    run.exposure = pd.Series(ex_v, index=idx)
    return run


# --------------------------------------------------------------------------- #
# Ko'rsatkichlar, walk-forward, mezonlar
# --------------------------------------------------------------------------- #
def stats(eq: pd.Series) -> Dict[str, float]:
    return bt.curve_stats(eq)


def pf_realized(run: Run, lo: Optional[pd.Timestamp] = None, hi: Optional[pd.Timestamp] = None) -> float:
    v = [x for t, x in run.realized if (lo is None or t >= lo) and (hi is None or t <= hi)]
    return s2.pf(v)


def summarize(run: Run, spy_eq: pd.Series, ew_eq: Optional[pd.Series]) -> Dict:
    eq = run.equity
    st = stats(eq)
    yrs = s2._years(eq.index)
    em = s2.exposure_matched(spy_eq, run.exposure, run.cfg.capital)
    out = {
        "cagr": st["cagr"], "total": st["total"], "max_dd": st["max_dd"], "sharpe": st["sharpe"],
        "pf_usd": pf_realized(run), "trades": run.trades,
        "turnover_x_per_year": run.buys_notional / eq.mean() / yrs,
        "costs_usd": run.fees + run.slippage, "costs_pct_cap_per_year": (run.fees + run.slippage) / run.cfg.capital / yrs * 100,
        "exposure_avg": float(run.exposure.mean() * 100),
        "spy": stats(spy_eq), "expo_spy": stats(em),
        "excess_vs_expo_spy": s2.excess_block_ci(eq, em),
        "yearly": {int(y): float(v) for y, v in bt.yearly_returns(eq).items()},
    }
    if ew_eq is not None:
        out["ew"] = stats(ew_eq)
        out["excess_vs_ew"] = s2.excess_block_ci(eq, ew_eq)
    return out


def window(series: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    return series[(series.index >= lo) & (series.index <= hi)]


def walk_forward(runs: Dict[str, Run], hyp: str, years: List[int], dates: pd.DatetimeIndex) -> Dict:
    """Kengayib boruvchi o'qitish (≥3 yil), embargo 21 kun, sinov = keyingi kalendar yil. N ∈ {10, 20}."""
    first = runs[f"{hyp}/N10"].equity.index[0]
    res = {}
    for y in years:
        test_lo = pd.Timestamp(y, 1, 1)
        test_hi = pd.Timestamp(y, 12, 31)
        pos = dates.searchsorted(test_lo)
        if pos - EMBARGO <= 0:
            continue
        train_hi = dates[pos - EMBARGO - 1]
        if (train_hi - first).days < MIN_TRAIN_YEARS * 365:
            continue
        sh = {}
        for n in (10, 20):
            e = window(runs[f"{hyp}/N{n}"].equity, first, train_hi)
            sh[n] = stats(e)["sharpe"]
        pick = 10 if sh[10] >= sh[20] else 20
        r = runs[f"{hyp}/N{pick}"]
        te = window(r.equity, test_lo, test_hi)
        if len(te) < 2:
            continue
        prev = r.equity[r.equity.index < test_lo]
        base = prev.iloc[-1] if len(prev) else te.iloc[0]
        res[y] = {"pick_n": pick, "train_sharpe": sh, "return": float(te.iloc[-1] / base - 1) * 100,
                  "frozen_n10_return": float(window(runs[f"{hyp}/N10"].equity, test_lo, test_hi).iloc[-1]
                                             / (runs[f"{hyp}/N10"].equity[runs[f"{hyp}/N10"].equity.index < test_lo].iloc[-1]
                                                if (runs[f"{hyp}/N10"].equity.index < test_lo).any() else 1) - 1) * 100,
                  "pf": pf_realized(r, test_lo, test_hi)}
    return res


def oos_curve(runs: Dict[str, Run], hyp: str, wf: Dict, key_fn) -> pd.Series:
    """WF tanlovi bo'yicha ulangan OOS kunlik daromadlar -> kapital egri chizig'i."""
    parts = []
    for y, v in wf.items():
        r = runs[key_fn(hyp, v)]
        rets = r.equity.pct_change()
        parts.append(window(rets, pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)))
    if not parts:
        return pd.Series(dtype=float)
    rr = pd.concat(parts).fillna(0.0)
    return 10_000.0 * (1 + rr).cumprod()


def acceptance(oos: pd.Series, oos_2x: pd.Series, wf: Dict, spy: pd.Series, ew: pd.Series, expo: pd.Series,
               partial: List[int]) -> Dict:
    full_years = [y for y in wf if y not in partial]
    good = [y for y in full_years if wf[y]["return"] > 0 or wf[y]["pf"] > 1.1]
    c1 = len(good) > len(full_years) / 2 if full_years else False
    spy_w = window(spy, oos.index[0], oos.index[-1])
    ew_w = window(ew, oos.index[0], oos.index[-1])
    em = s2.exposure_matched(spy_w, window(expo, oos.index[0], oos.index[-1]).reindex(spy_w.index).fillna(0.0), 10_000.0)
    ex_ew = s2.excess_block_ci(oos, ew_w)
    ex_em = s2.excess_block_ci(oos, em)
    c2 = (ex_ew[1] > 0) or (ex_em[1] > 0)
    s2x, sew = stats(oos_2x), stats(ew_w)
    c3 = s2x["cagr"] > 0 and s2x["cagr"] >= sew["cagr"]
    c4 = stats(oos)["max_dd"] >= 1.25 * stats(spy_w)["max_dd"]  # max_dd manfiy son
    return {"c1_majority_years": c1, "good_years": good, "full_years": full_years,
            "c2_excess_lower_bound": c2, "excess_vs_ew": ex_ew, "excess_vs_expo_spy": ex_em,
            "c3_2x_costs": c3, "cagr_2x": s2x["cagr"], "ew_cagr": sew["cagr"],
            "c4_drawdown": c4, "max_dd": stats(oos)["max_dd"], "spy_max_dd": stats(spy_w)["max_dd"],
            "passed": bool(c1 and c2 and c3 and c4)}


# --------------------------------------------------------------------------- #
# Hisobot
# --------------------------------------------------------------------------- #
def render(out: Dict) -> str:
    f = s2._f
    m = out["manifest"]
    L = ["# 3-bosqich: kam aylanmali strategiyalar (oldindan ro'yxatga olingan protokol)", "",
         "> Savdo tavsiyasi emas. LIVE qulflangan. 2016–2026 ma'lumoti 2B da ko'rilgan — toza OOS emas; haqiqiy OOS "
         "— kelajakdagi ≥3 oylik prospektiv paper davr. Universe — bugungi S&P 500 + NASDAQ-100 (survivorship bias). "
         "Broker parametrlari tasdiqlanmagan taxmin.", "",
         f"- Commit `{m['commit']}` · ma'lumot sha256 `{m['data_sha256'][:16]}…` · {m['source']}",
         f"- Qamrov: {m['coverage']['start']} — {m['coverage']['end']}, {m['coverage']['received']}/{m['coverage']['requested']} ticker; "
         f"yo'q: {', '.join(m['coverage']['missing_tickers'][:20]) or '—'}; kech boshlangan: {m['coverage']['late_start_tickers']}",
         f"- Jami sinovlar (konfiguratsiyalar): {len(out['full'])} (+ benchmarklar). Hammasi quyida.", "",
         "## To'liq davr (barcha konfiguratsiyalar, xarajat 0.1% + 0.05% slippage, $10 000, butun aksiya)", "",
         "| Konfiguratsiya | CAGR | Max DD | Sharpe | PF($) | Aylanma/yil | Xarajat/yil | Exposure | Savdo | Exp.-SPY dan ortiq (90%) | EW dan ortiq (90%) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in out["full"].items():
        a, b = r["excess_vs_expo_spy"], r.get("excess_vs_ew", (float("nan"),) * 3)
        L.append(f"| {k} | {f(r['cagr'])} | {f(r['max_dd'], sign=False)} | {f(r['sharpe'], False)} | {f(r['pf_usd'], False)} | "
                 f"{r['turnover_x_per_year']:.2f}x | {r['costs_pct_cap_per_year']:.2f}% | {f(r['exposure_avg'], sign=False)} | {r['trades']} | "
                 f"{f(a[0])} ({f(a[1])}..{f(a[2])}) | {f(b[0])} ({f(b[1])}..{f(b[2])}) |")
    bm = out["benchmarks"]
    L += ["", f"Benchmarklar (shu davr): SPY CAGR {f(bm['spy']['cagr'])}, max DD {f(bm['spy']['max_dd'], sign=False)}; "
              f"EW universe (oylik, kasr, xarajat bilan) CAGR {f(bm['ew']['cagr'])}, max DD {f(bm['ew']['max_dd'], sign=False)}.", ""]
    L += ["## Walk-forward (N ∈ {10, 20}, kengayuvchi o'qitish ≥3 yil, embargo 21 kun, sinov = keyingi yil)", ""]
    for h, w in out["walk_forward"].items():
        L.append(f"### {h}")
        L.append("")
        L.append("| Yil | Tanlangan N | O'qitish Sharpe N10 / N20 | WF natija | Muzlatilgan N10 | PF($) |")
        L.append("|---|---|---|---|---|---|")
        for y, v in w["years"].items():
            tag = " (qisman)" if int(y) in out["partial_years"] else ""
            L.append(f"| {y}{tag} | {v['pick_n']} | {v['train_sharpe']['10']:.2f} / {v['train_sharpe']['20']:.2f} | "
                     f"{f(v['return'])} | {f(v['frozen_n10_return'])} | {f(v['pf'], False)} |"
                     if isinstance(v['train_sharpe'], dict) and '10' in v['train_sharpe'] else
                     f"| {y}{tag} | {v['pick_n']} | {v['train_sharpe'][10]:.2f} / {v['train_sharpe'][20]:.2f} | "
                     f"{f(v['return'])} | {f(v['frozen_n10_return'])} | {f(v['pf'], False)} |")
        a = w["acceptance"]
        L.append("")
        L.append(f"OOS {w['oos_range']}: CAGR {f(w['oos']['cagr'])}, max DD {f(w['oos']['max_dd'], sign=False)}, Sharpe {w['oos']['sharpe']:.2f}; "
                 f"xarajat 2x: CAGR {f(a['cagr_2x'])}.")
        L.append(f"Qabul mezoni: (1) yillarning ko'pchiligi ijobiy: {'✓' if a['c1_majority_years'] else '✗'} "
                 f"({len(a['good_years'])}/{len(a['full_years'])}); (2) ortiqcha daromad pastki chegarasi > 0: "
                 f"{'✓' if a['c2_excess_lower_bound'] else '✗'} (EW: {f(a['excess_vs_ew'][1])}..{f(a['excess_vs_ew'][2])}, "
                 f"Exp.-SPY: {f(a['excess_vs_expo_spy'][1])}..{f(a['excess_vs_expo_spy'][2])}); (3) 2x xarajatda CAGR > 0 va ≥ EW "
                 f"({f(a['ew_cagr'])}): {'✓' if a['c3_2x_costs'] else '✗'}; (4) max DD ≤ 1.25×SPY ({f(a['spy_max_dd'], sign=False)}): "
                 f"{'✓' if a['c4_drawdown'] else '✗'} → **{'O‘TDI (faqat prospektiv paper kuzatuvga)' if a['passed'] else 'O‘TMADI'}**")
        L.append("")
    L += ["## Sezgirlik (N=10, to'liq davr, CAGR / max DD)", "", "| Variant | " + " | ".join(out["sensitivity"]) + " |",
          "|---|" + "---|" * len(out["sensitivity"])]
    variants = list(next(iter(out["sensitivity"].values())).keys())
    for v in variants:
        L.append(f"| {v} | " + " | ".join(f"{f(out['sensitivity'][h][v]['cagr'])} / {f(out['sensitivity'][h][v]['max_dd'], sign=False)}"
                                         for h in out["sensitivity"]) + " |")
    L += ["", "## Yillar (to'liq davr, N=10 va H5; strategiya)", ""]
    ys = sorted({y for r in out["full"].values() for y in r["yearly"]})
    keys = [k for k in out["full"] if k.endswith("N10") or k == "H5"]
    L.append("| Yil | " + " | ".join(keys) + " | SPY | EW |")
    L.append("|---|" + "---|" * (len(keys) + 2))
    for y in ys:
        tag = " (qisman)" if y in out["partial_years"] else ""
        L.append(f"| {y}{tag} | " + " | ".join(f(out["full"][k]["yearly"].get(y, float('nan'))) for k in keys)
                 + f" | {f(out['benchmarks']['spy_yearly'].get(y, float('nan')))} | {f(out['benchmarks']['ew_yearly'].get(y, float('nan')))} |")
    L += ["", "## Cheklovlar", ""] + [f"- {x}" for x in m["limitations"]]
    return "\n".join(L)


LIMITATIONS = [
    "Survivorship bias: universe bugungi tarkib; delisted/indeksdan chiqqanlar yo'q — momentum natijalari optimistik bo'lishi mumkin.",
    "Ma'lumot 2B da ko'rilgan; gipotezalar oddiy va oldindan belgilangan, lekin bu toza OOS emas. Tanlov tarafkashligi: "
    "9 konfiguratsiya sinaldi, eng yaxshisi tasodifan yaxshi ko'rinishi mumkin.",
    "Bajarilish: oy oxirgi kuni yopilishida signal, keyingi kun ochilishida market; slippage 0.05%; butun aksiya; "
    "$10 000 kapitalda N=20 da pozitsiya ~$500 — butun aksiya yaxlitlashi naqd qoldiq qoldiradi.",
    "EW benchmark: kasr aksiya bilan (aks holda $10 000 ni ~500 aksiyaga bo'lib bo'lmaydi), xarajat bir xil foizda.",
    "Naqd daromadi 0%. Dividendlar tuzatilgan narx orqali. Soliq hisobga olinmagan.",
    "Blok-bootstrap: kunlik log ortiqcha daromad, 63 kunlik bloklar, 2000 takror, 90% oraliq.",
]


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true")
    src.add_argument("--data")
    src.add_argument("--demo", action="store_true")
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--universe", default="all")
    ap.add_argument("--out", default="study3_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    requested: List[str] = []
    univ_status = {}
    if a.download:
        import scanner
        tickers, _ = scanner.load_universe(a.universe, "all")
        univ_status = dict(getattr(scanner, "UNIVERSE_STATUS", {}))
        if univ_status.get("degraded"):
            raise SystemExit(f"Universe to'liq emas: {univ_status} — tadqiqot to'xtatildi (fail-closed).")
        requested = sorted(set(tickers) | set(bt.INDEX_TICKERS))
        pm = scanner.download_prices_batched(requested, period=f"{a.years}y", min_rows=300)
        sha = s2.save_frozen(pm, os.path.join(a.out, "prices.csv.gz"))
        pm, sha2 = s2.load_frozen(os.path.join(a.out, "prices.csv.gz"))
        assert sha == sha2
        source = f"yfinance, auto_adjust=True, {a.universe}, {a.years}y; universe: {json.dumps(univ_status.get('sources', {}), ensure_ascii=False)}"
    elif a.data:
        pm, sha = s2.load_frozen(a.data)
        requested = sorted(pm)
        source = f"muzlatilgan fayl {os.path.basename(a.data)}"
    else:
        pm = bt.demo_price_map(n_days=1500, n_stocks=40)
        requested = sorted(pm)
        sha = s2._sha256(s2.frozen_csv_bytes(pm))
        source = "DEMO (sun'iy) — xulosa uchun EMAS"

    d = build_data(pm)
    start = LOOKBACK + 21  # birinchi signal uchun yetarli tarix
    spy_eq = 10_000.0 * pd.Series(d.spy_close[start:] / d.spy_close[start], index=d.dates[start:])
    ew_run = simulate(d, Config("EW", fractional=True), start)
    ew_eq = ew_run.equity
    hyps = ["H1", "H2", "H3", "H4"]
    configs = [Config(h, n) for h in hyps for n in (10, 20)] + [Config("H5")]
    runs = {c.key: simulate(d, c, start) for c in configs}
    runs_2x = {c.key: simulate(d, replace(c, commission_pct=c.commission_pct * 2, min_commission=c.min_commission * 2,
                                          slippage_pct=c.slippage_pct * 2), start) for c in configs}
    full = {k: summarize(r, spy_eq, ew_eq) for k, r in runs.items()}
    partial = s2.partial_years(d.dates[start:])
    years = sorted({int(y) for y in d.dates[start:].year})
    wf_out: Dict[str, Dict] = {}
    for h in hyps + ["H5"]:
        if h == "H5":  # parametrsiz: WF = o'zi, sinov yillari boshqalarnikiga mos
            wf = {}
            for y in years:
                ref = next(iter(walk_forward(runs, "H1", [y], d.dates).values()), None)
                if ref is None:
                    continue
                e = runs["H5"].equity
                te = window(e, pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31))
                prev = e[e.index < pd.Timestamp(y, 1, 1)]
                wf[y] = {"pick_n": 0, "train_sharpe": {10: float("nan"), 20: float("nan")},
                         "return": float(te.iloc[-1] / prev.iloc[-1] - 1) * 100, "frozen_n10_return": float("nan"),
                         "pf": pf_realized(runs["H5"], pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31))}
            keyf = lambda hh, v: "H5"  # noqa: E731
        else:
            wf = walk_forward(runs, h, years, d.dates)
            keyf = lambda hh, v: f"{hh}/N{v['pick_n']}"  # noqa: E731
        if not wf:
            continue
        oos = oos_curve(runs, h, wf, keyf)
        oos2 = oos_curve(runs_2x, h, wf, keyf)
        expo = pd.concat([window(runs[keyf(h, v)].exposure, pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)) for y, v in wf.items()])
        wf_out[h] = {"years": wf, "oos": stats(oos), "oos_range": f"{oos.index[0].date()} — {oos.index[-1].date()}",
                     "acceptance": acceptance(oos, oos2, wf, spy_eq, ew_eq, expo, partial)}
    sens = {}
    for h in hyps + ["H5"]:
        base = Config(h, 10)
        variants = {"standart": base, "xarajat 2x": replace(base, commission_pct=0.002, slippage_pct=0.001),
                    "min komissiya $1": replace(base, min_commission=1.0), "slippage 0.15%": replace(base, slippage_pct=0.0015),
                    "kapital $50 000": replace(base, capital=50_000.0), "kasr aksiya": replace(base, fractional=True)}
        sens[h] = {}
        for k, c in variants.items():
            r = simulate(d, c, start)
            st = stats(r.equity)
            sens[h][k] = {"cagr": st["cagr"], "max_dd": st["max_dd"]}
    manifest = {"commit": s2._git_sha(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "python": sys.version.split()[0], "source": source, "data_sha256": sha,
                "protocol": "aksiya-audit bosqich-3/protokol.md (bc4c541)",
                "coverage": {k: v for k, v in s2.coverage(pm, requested).items() if k != "per_ticker"},
                "limitations": LIMITATIONS, "universe_status": univ_status}
    out = {"manifest": manifest, "full": full, "walk_forward": wf_out, "sensitivity": sens, "partial_years": partial,
           "benchmarks": {"spy": stats(spy_eq), "ew": stats(ew_eq),
                          "spy_yearly": {int(y): float(v) for y, v in bt.yearly_returns(spy_eq).items()},
                          "ew_yearly": {int(y): float(v) for y, v in bt.yearly_returns(ew_eq).items()}}}
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1, default=str)
    rep = render(out)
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
