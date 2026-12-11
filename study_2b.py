"""2B bosqichi: haqiqiy ma'lumotda qayta tiklanadigan backtest tadqiqoti.

Telegram'ga HECH NARSA yubormaydi, bot holati yoki paper jurnalga tegmaydi. Natijalar faqat papkaga
(va GitHub Actions log/summary'ga) yoziladi.

    python study_2b.py --download --years 10 --out study_out      # ma'lumotni yuklab, muzlatib, tadqiqot
    python study_2b.py --data study_out/prices.csv.gz --out o2     # muzlatilgan ma'lumotdan aynan qayta tiklash
    python study_2b.py --demo --out o3                             # internetsiz (sun'iy, xulosa uchun EMAS)

Rejimlar (bir xil ma'lumot, universe va sanalar):
- legacy    — eski simulyatsiya va eski xarajatlar (PR #10 gacha main);
- cost_only — yangi xarajat/likvidlik/hajm, lekin eski bajarilish (darajalar ochilishdan, limit bir kun kech);
- bot       — botning amaldagi bajarilishi (skaner darajalari, zaxira, kunlik xronologiya);
- bot_2x    — bot, komissiya/minimal komissiya/slippage 2 baravar (sezgirlik).
Parametrlar (kapital, risk, xarajat) egasi tomonidan broker bo'yicha hali tasdiqlanmagan TAXMINLAR.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import backtest as bt
import engine

SCORINGS = ("v1", "v2", "v5")
MODES = ("legacy", "cost_only", "bot", "bot_2x")
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------- #
# Ma'lumot: yuklash, muzlatish, xesh
# --------------------------------------------------------------------------- #
def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def frozen_csv_bytes(price_map: Dict[str, pd.DataFrame]) -> bytes:
    """Kanonik (tartiblangan, aniq formatli) CSV — xesh shu baytlardan."""
    frames = []
    for t in sorted(price_map):
        df = price_map[t][PRICE_COLS].copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        df.insert(0, "Ticker", t)
        df.index.name = "Date"
        frames.append(df.reset_index())
    allf = pd.concat(frames, ignore_index=True)
    buf = io.StringIO()
    allf.to_csv(buf, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    return buf.getvalue().encode()


def save_frozen(price_map: Dict[str, pd.DataFrame], path: str) -> str:
    raw = frozen_csv_bytes(price_map)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as f:
        f.write(raw)  # nom va vaqt yozilmaydi: bir xil ma'lumot = bir xil fayl
    return _sha256(raw)


def load_frozen(path: str) -> Tuple[Dict[str, pd.DataFrame], str]:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"])
    pm = {t: g.set_index("Date")[PRICE_COLS].astype(float) for t, g in df.groupby("Ticker", sort=True)}
    return pm, _sha256(raw)


def coverage(price_map: Dict[str, pd.DataFrame], requested: List[str]) -> Dict:
    spy_idx = pd.DatetimeIndex(price_map["SPY"].index)
    per = {}
    for t, df in sorted(price_map.items()):
        idx = pd.DatetimeIndex(df.index)
        inside = spy_idx[(spy_idx >= idx[0]) & (spy_idx <= idx[-1])]
        per[t] = {"first": str(idx[0].date()), "last": str(idx[-1].date()), "rows": int(len(df)),
                  "missing_bars": int(len(inside.difference(idx)))}
    got = set(price_map)
    late = [t for t, v in per.items() if v["first"] > str(spy_idx[0].date())]
    stale = [t for t, v in per.items() if v["last"] < str(spy_idx[-1].date())]
    return {
        "requested": len(requested), "received": len(got),
        "missing_tickers": sorted(set(requested) - got),
        "start": str(spy_idx[0].date()), "end": str(spy_idx[-1].date()), "trading_days": int(len(spy_idx)),
        "late_start_tickers": len(late), "ended_early_tickers": sorted(stale),
        "tickers_with_missing_bars": sum(1 for v in per.values() if v["missing_bars"] > 0),
        "per_ticker": per,
    }


LIMITATIONS = [
    "Universe — BUGUNGI S&P 500 + NASDAQ-100 tarkibi (Wikipedia). O'tmishda indeksdan chiqqan/delisting bo'lgan "
    "kompaniyalar yo'q: survivorship bias, natija optimistik tomonga siljigan.",
    "Narxlar yfinance auto_adjust=True: OHLC dividend va split bo'yicha tuzatilgan; hajm tuzatilmagan. Dollar hajm "
    "(Close*Volume) o'tmishda tuzatilgan narx sababli biroz past baholanadi.",
    "Fundamental, yangiliklar va hisobot sanalari tarixiy emas: faqat texnik ball sinovdan o'tadi (bot esa fundamental/"
    "yangilik ballini ham qo'shadi). v5 'Tarix' ko'rsatkichi (historical_v5) LEGACY: kirish kuni maqsad va eski gap "
    "tartibi, backtest/paper bilan to'liq teng emas.",
    "Yo'q shamlar (NaN) kunlari pozitsiya ushlab turiladi, chiqish tekshirilmaydi; yangi kirish bo'lmaydi.",
    "Sham ichidagi tartib noma'lum: stop va maqsad bir kunda bo'lsa stop olinadi (konservativ).",
    "Kapital $10 000, risk 1.5%, komissiya 0.1%, minimal $0, slippage 0.05%, likvidlik $20M, xarajat/risk 10% — "
    "egasining broker bo'yicha tasdiqlanmagan TAXMINLARI; sezgirlik jadvallari ilova qilingan.",
]


# --------------------------------------------------------------------------- #
# Ko'rsatkichlar
# --------------------------------------------------------------------------- #
def _years(idx: pd.DatetimeIndex) -> float:
    return max((idx[-1] - idx[0]).days / 365.25, 1e-9)


def exposure_matched(spy_eq: pd.Series, expo: pd.Series, capital: float) -> pd.Series:
    """SPY'ga strategiya bilan bir xil ulushda (oldingi kun exposure) investitsiya, qolgani naqd (0%)."""
    r = spy_eq.pct_change().fillna(0.0)
    w = expo.shift(1).fillna(0.0).clip(0.0, 1.0)
    return capital * (1.0 + w * r).cumprod()


def partial_years(idx: pd.DatetimeIndex) -> List[int]:
    out = []
    if idx[0] > pd.Timestamp(idx[0].year, 1, 10):
        out.append(int(idx[0].year))
    if idx[-1] < pd.Timestamp(idx[-1].year, 12, 20):
        out.append(int(idx[-1].year))
    return out


def pf(vals: List[float]) -> float:
    w = sum(v for v in vals if v > 0)
    l_ = -sum(v for v in vals if v < 0)
    return w / l_ if l_ > 0 else (float("inf") if w > 0 else 0.0)


def r_ci95(rs: List[float]) -> Tuple[float, float]:
    """O'rtacha R uchun 95% ishonch oralig'i (normal yaqinlashuv; savdolar mustaqil deb olinadi)."""
    if len(rs) < 2:
        return (float("nan"), float("nan"))
    a = np.asarray(rs, float)
    se = a.std(ddof=1) / math.sqrt(len(a))
    return (float(a.mean() - 1.96 * se), float(a.mean() + 1.96 * se))


def metrics(res: bt.Result) -> Dict:
    eq = res.equity
    s = bt.curve_stats(eq)
    t = bt.trade_stats(res.trades)
    spy = res.spy_equity
    expo = res.exposure if res.exposure is not None else pd.Series(0.0, index=eq.index)
    em = exposure_matched(spy, expo, res.params.capital)
    yrs = _years(eq.index)
    notional = sum(tr.entry * tr.shares for tr in res.trades)
    fees = sum(tr.fees for tr in res.trades)
    slip = sum(tr.slippage for tr in res.trades)
    ys, yb, ye = bt.yearly_returns(eq), bt.yearly_returns(spy), bt.yearly_returns(em)
    reasons = pd.Series([tr.reason for tr in res.trades]).value_counts().to_dict() if res.trades else {}
    gross = sum((tr.exit - tr.entry) * tr.shares for tr in res.trades)
    checks = {
        # Oxirgi kunda hamma pozitsiya yopiladi: kapital = boshlang'ich + Σpnl.
        "cash_identity": res.open_at_end > 0 or abs(eq.iloc[-1] - (res.params.capital + sum(tr.pnl for tr in res.trades))) < 1e-6 * max(1.0, abs(eq.iloc[-1])),
        "pnl_equals_gross_minus_fees": abs(gross - fees - sum(tr.pnl for tr in res.trades)) < 1e-6 * max(1.0, abs(gross)),
        "no_nan": all(math.isfinite(x) for tr in res.trades for x in (tr.entry, tr.exit, tr.pnl, tr.r_multiple)),
        "exposure_in_0_1": bool(((expo >= -1e-9) & (expo <= 1 + 1e-9)).all()),
    }
    return {
        "checks": checks, "open_at_end": res.open_at_end,
        "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "years": round(yrs, 2),
        "cagr": s["cagr"], "total": s["total"], "max_dd": s["max_dd"], "sharpe": s["sharpe"],
        "pf_usd": t["pf"], "win_rate": t["win_rate"], "avg_r": t["avg_r"], "trades": t["count"],
        "avg_r_ci95": r_ci95([tr.r_multiple for tr in res.trades]),
        "pf_before_costs": pf([tr.pnl + tr.fees + tr.slippage for tr in res.trades]),
        "avg_hold_days": t["avg_hold"],
        "exposure_avg": float(expo.mean() * 100), "turnover_x_per_year": float(notional / eq.mean() / yrs),
        "fees_usd": fees, "slippage_usd": slip, "costs_pct_of_capital_per_year": (fees + slip) / res.params.capital / yrs * 100,
        "spy": bt.curve_stats(spy), "exposure_matched": bt.curve_stats(em),
        "yearly": {int(y): {"strategy": float(ys[y]), "spy": float(yb.get(y, np.nan)), "expo_matched": float(ye.get(y, np.nan))}
                   for y in ys.index},
        "partial_years": partial_years(eq.index),
        "exit_reasons": {k: int(v) for k, v in reasons.items()},
        "skipped": dict(res.skipped),
    }


# --------------------------------------------------------------------------- #
# Rejimlar
# --------------------------------------------------------------------------- #
def mode_params(mode: str, scoring: str, cfg: engine.EngineConfig, capital: float, risk_pct: float,
                min_score: Optional[float] = None) -> bt.Params:
    ms = bt.default_min_score(scoring) if min_score is None else min_score
    base = bt.Params(scoring=scoring, min_score=ms, capital=capital, risk_pct=risk_pct)
    if mode == "legacy":
        return replace(base, entry_day_check=False, bot_parity=False)
    c = cfg.costs
    new = replace(base, commission_pct=c.commission_pct, min_commission=c.min_commission, slippage_pct=c.slippage_pct,
                  fractional=cfg.fractional, max_cost_risk=cfg.max_cost_risk, risk_includes_costs=True)
    if mode == "cost_only":
        return replace(new, bot_parity=False)
    if mode == "bot":
        return replace(new, bot_parity=True)
    if mode == "bot_2x":
        # Xarajat/risk chegarasi ham 2x: savdolar tanlovi o'zgarmasin, faqat xarajat og'irlashsin.
        return replace(new, bot_parity=True, commission_pct=c.commission_pct * 2, min_commission=c.min_commission * 2,
                       slippage_pct=c.slippage_pct * 2,
                       max_cost_risk=None if cfg.max_cost_risk is None else cfg.max_cost_risk * 2)
    raise ValueError(mode)


def panel_slice(panel: bt.Panel, end: int) -> bt.Panel:
    """[0, end) oralig'i (indikatorlar sababiy, kelajak ma'lumoti yo'q)."""
    f = {k: (v[:end] if isinstance(v, np.ndarray) else v) for k, v in panel.__dict__.items()}
    f["dates"] = panel.dates[:end]
    return bt.Panel(**f)


def run_window(panel: bt.Panel, p: bt.Params, start: int, end: int) -> bt.Result:
    return bt.simulate(panel_slice(panel, end), replace(p, warmup_days=start))


def year_bounds(panel: bt.Panel, first_ok: int) -> List[Tuple[int, int, int]]:
    yrs = pd.Series(np.arange(len(panel.dates)), index=panel.dates)
    out = []
    for y, g in yrs.groupby(panel.dates.year):
        s, e = int(g.iloc[0]), int(g.iloc[-1]) + 1
        if s < first_ok:
            continue
        out.append((int(y), s, e))
    return out


def walk_forward(panel: bt.Panel, scoring: str, cfg, capital: float, risk_pct: float, warmup: int) -> Dict:
    """(a) muzlatilgan standart parametrlar: har yil alohida (yangi kapital);
    (b) walk-forward: min_score oldingi 2 yil (faqat o'tmish) Sharpe bo'yicha tanlanadi, keyingi yilga qo'llanadi."""
    d = bt.default_min_score(scoring)
    grid = [d - 5, d, d + 5, d + 10]
    years = year_bounds(panel, warmup)
    frozen, wf = {}, {}
    for y, s, e in years:
        r = run_window(panel, mode_params("bot", scoring, cfg, capital, risk_pct), s, e)
        st = bt.curve_stats(r.equity)
        frozen[y] = {"return": st["total"], "max_dd": st["max_dd"], "trades": len(r.trades)}
    for idx in range(2, len(years)):
        y, s, e = years[idx]
        tr_s, tr_e = years[idx - 2][1], years[idx - 1][2]
        best, best_key, train = d, None, {}
        for ms in grid:
            r = run_window(panel, mode_params("bot", scoring, cfg, capital, risk_pct, ms), tr_s, tr_e)
            st = bt.curve_stats(r.equity)
            train[ms] = round(st["sharpe"], 3)
            key = (round(st["sharpe"], 6), -abs(ms - d))  # teng bo'lsa standartga yaqini
            if best_key is None or key > best_key:
                best, best_key = ms, key
        r = run_window(panel, mode_params("bot", scoring, cfg, capital, risk_pct, best), s, e)
        st = bt.curve_stats(r.equity)
        wf[y] = {"chosen_min_score": best, "train_sharpe": train, "return": st["total"], "max_dd": st["max_dd"], "trades": len(r.trades),
                 "frozen_return": frozen[y]["return"]}

    def chain(vals: List[float]) -> float:
        g = 1.0
        for v in vals:
            g *= 1 + v / 100
        return (g - 1) * 100

    common = sorted(wf)
    return {"grid": grid, "frozen_by_year": frozen, "walk_forward": wf,
            "oos_total_wf": chain([wf[y]["return"] for y in common]),
            "oos_total_frozen_same_years": chain([frozen[y]["return"] for y in common]),
            "oos_years": common}


# --------------------------------------------------------------------------- #
# Hisobot
# --------------------------------------------------------------------------- #
def _f(v: float, pct: bool = True, sign: bool = True) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v))):
        return "—"
    if v == float("inf"):
        return "∞"
    return (f"{v:+.1f}%" if sign else f"{v:.1f}%") if pct else f"{v:.2f}"


def render(out: Dict) -> str:
    L: List[str] = []
    m = out["manifest"]
    cov = m["coverage"]
    L.append("# 2B: haqiqiy ma'lumotda backtest (Telegram'siz)")
    L.append("")
    L.append(f"- Commit: `{m['commit']}` · ma'lumot sha256: `{m['data_sha256'][:16]}…` · konfiguratsiya sha256: `{m['config_sha256'][:16]}…`")
    L.append(f"- Ma'lumot: {m['source']}, {cov['start']} — {cov['end']} ({cov['trading_days']} savdo kuni), "
             f"{cov['received']}/{cov['requested']} ticker; yo'q: {len(cov['missing_tickers'])} "
             f"({', '.join(cov['missing_tickers'][:15])}{'…' if len(cov['missing_tickers']) > 15 else ''}); "
             f"kech boshlangan: {cov['late_start_tickers']}; oxirigacha yetmagan: {len(cov['ended_early_tickers'])}; "
             f"yo'q shamli: {cov['tickers_with_missing_bars']}")
    L.append(f"- Dvigatel (taxmin, tasdiqlanmagan): {out['engine']}")
    L.append("")
    L.append("## Asosiy jadval (bir xil ma'lumot va sanalar)")
    L.append("")
    L.append("| Ball | Rejim | CAGR | Jami | PF($) | PF xarajatsiz | O'rtacha R (95% CI) | Sharpe | Max DD | Exposure | Aylanma/yil | Savdo | Xarajat/yil | SPY CAGR | Exp.-SPY CAGR |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sc in out["scorings"]:
        for mode in MODES:
            r = out["runs"][sc][mode]
            ci = r["avg_r_ci95"]
            L.append(f"| {sc} | {mode} | {_f(r['cagr'])} | {_f(r['total'])} | {_f(r['pf_usd'], False)} | {_f(r['pf_before_costs'], False)} | "
                     f"{r['avg_r']:+.3f} ({ci[0]:+.3f}..{ci[1]:+.3f}) | {_f(r['sharpe'], False)} | "
                     f"{_f(r['max_dd'], sign=False)} | {_f(r['exposure_avg'], sign=False)} | {r['turnover_x_per_year']:.1f}x | {r['trades']} | "
                     f"{r['costs_pct_of_capital_per_year']:.2f}% | {_f(r['spy']['cagr'])} | {_f(r['exposure_matched']['cagr'])} |")
    L.append("")
    bad = [f"{sc}/{mode}:{k}" for sc in out["scorings"] for mode in MODES
           for k, v in out["runs"][sc][mode]["checks"].items() if not v]
    L.append(f"Hisob tekshiruvlari (naqd = boshlang'ich + Σpnl, pnl = yalpi − komissiya, NaN yo'q, exposure 0..1): "
             f"{'hammasi o‘tdi' if not bad else 'XATO: ' + ', '.join(bad)}")
    L.append("")
    L.append("PF($) — dollar foyda/zarar nisbati. Exp.-SPY — har kuni strategiya exposure'i ulushida SPY, qolgani naqd (0%). "
             "Xarajat/yil — komissiya + slippage, boshlang'ich kapitalga nisbatan.")
    for sc in out["scorings"]:
        r = out["runs"][sc]["bot"]
        L.append("")
        L.append(f"## {sc}, bot rejimi: yillar (strategiya / SPY / Exp.-SPY)")
        L.append("")
        for y, v in r["yearly"].items():
            tag = " (qisman yil)" if int(y) in r["partial_years"] else ""
            L.append(f"- {y}{tag}: {_f(v['strategy'])} / {_f(v['spy'])} / {_f(v['expo_matched'])}")
        L.append(f"- Chiqish sabablari: {', '.join(f'{k} {v}' for k, v in r['exit_reasons'].items())}")
        L.append(f"- O'tkazib yuborilgan: {', '.join(f'{k} {v}' for k, v in r['skipped'].items()) or '—'}")
        w = out["walk_forward"][sc]
        L.append("")
        L.append(f"Walk-forward (min_score to'ri {w['grid']}, oldingi 2 yil Sharpe bo'yicha tanlanadi; har yil yangi kapital):")
        L.append("")
        L.append("| Yil | Tanlangan ball | O'qitish Sharpe (to'r bo'yicha) | WF natija | Muzlatilgan standart | Savdo |")
        L.append("|---|---|---|---|---|---|")
        for y, v in w["walk_forward"].items():
            tag = " (qisman)" if int(y) in r["partial_years"] else ""
            ts = " / ".join(f"{float(sh):.2f}" for sh in v.get("train_sharpe", {}).values())
            L.append(f"| {y}{tag} | {v['chosen_min_score']:.0f} | {ts} | {_f(v['return'])} | {_f(v['frozen_return'])} | {v['trades']} |")
        L.append(f"| Jami OOS | | | {_f(w['oos_total_wf'])} | {_f(w['oos_total_frozen_same_years'])} | |")
    rb = out.get("random_baseline")
    if rb:
        L.append("")
        L.append(f"## Tasodifiy tanlov bazasi ({len(rb['runs'])} seed; bir xil filtr, bajarilish va xarajat, ball yo'q)")
        L.append("")
        L.append(f"- CAGR: mediana {_f(rb['cagr_median'])}, 5–95% oralig'i {_f(rb['cagr_p5'])} .. {_f(rb['cagr_p95'])}; PF($) mediana {rb['pf_median']:.2f}")
        L.append("- Strategiya (bot) tasodifiy natijalarning necha foizidan yaxshi: "
                 + ", ".join(f"{sc} {v:.0f}%" for sc, v in rb["strategy_percentile"].items()))
    if out.get("sensitivity"):
        L.append("")
        L.append("## Sezgirlik (v1, bot rejimi; tasdiqlanmagan taxminlar)")
        L.append("")
        L.append("| Variant | CAGR | PF($) | Sharpe | Max DD | Savdo |")
        L.append("|---|---|---|---|---|---|")
        for k, r in out["sensitivity"].items():
            L.append(f"| {k} | {_f(r['cagr'])} | {_f(r['pf_usd'], False)} | {_f(r['sharpe'], False)} | {_f(r['max_dd'], sign=False)} | {r['trades']} |")
    L.append("")
    L.append("## Cheklovlar")
    L.append("")
    for x in m["limitations"]:
        L.append(f"- {x}")
    return "\n".join(L)


def _git_sha() -> str:
    sha = os.getenv("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true")
    src.add_argument("--data")
    src.add_argument("--demo", action="store_true")
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--universe", default="all")
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--risk-pct", type=float, default=1.5)
    ap.add_argument("--scorings", default=",".join(SCORINGS))
    ap.add_argument("--no-wf", action="store_true")
    ap.add_argument("--random-seeds", type=int, default=20)
    ap.add_argument("--out", default="study_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    requested: List[str] = []
    if a.download:
        import scanner
        tickers, _ = scanner.load_universe(a.universe, "all")
        requested = sorted(set(tickers) | set(bt.INDEX_TICKERS))
        pm = scanner.download_prices_batched(requested, period=f"{a.years}y", min_rows=300)
        source = f"yfinance {getattr(__import__('yfinance'), '__version__', '?')}, auto_adjust=True, {a.universe}, {a.years}y; " \
                 f"universe manbalari: {json.dumps(getattr(scanner, 'UNIVERSE_STATUS', {}).get('sources', {}), ensure_ascii=False)}"
        data_sha = save_frozen(pm, os.path.join(a.out, "prices.csv.gz"))
        pm, sha2 = load_frozen(os.path.join(a.out, "prices.csv.gz"))  # hisob aynan muzlatilgan fayldan
        assert sha2 == data_sha
    elif a.data:
        pm, data_sha = load_frozen(a.data)
        requested = sorted(pm)
        source = f"muzlatilgan fayl {os.path.basename(a.data)}"
    else:
        pm = bt.demo_price_map()
        requested = sorted(pm)
        data_sha = _sha256(frozen_csv_bytes(pm))
        source = "DEMO (sun'iy) — xulosa uchun EMAS"

    cfg = engine.EngineConfig.from_env(commission_env="BT_COMMISSION_PCT", slippage_env="BT_SLIPPAGE_PCT")
    capital, risk = a.capital, a.risk_pct / 100.0
    scorings = [s for s in a.scorings.split(",") if s]
    config = {"engine": asdict(cfg), "capital": capital, "risk_pct": risk, "scorings": scorings, "modes": MODES,
              "params_example": {m: asdict(mode_params(m, "v1", cfg, capital, risk)) for m in MODES}}
    config_sha = _sha256(json.dumps(config, sort_keys=True, default=str).encode())

    panel_legacy = bt.build_panel(pm, liquidity=engine.LEGACY)
    panel_new = bt.build_panel(pm, liquidity=cfg)
    warmup = bt.Params().warmup_days
    runs: Dict[str, Dict[str, Dict]] = {}
    wf: Dict[str, Dict] = {}
    for sc in scorings:
        runs[sc] = {}
        for mode in MODES:
            p = mode_params(mode, sc, cfg, capital, risk)
            res = bt.simulate(panel_legacy if mode == "legacy" else panel_new, p)
            runs[sc][mode] = metrics(res)
            pd.DataFrame([tr.__dict__ for tr in res.trades]).to_csv(os.path.join(a.out, f"trades_{sc}_{mode}.csv"), index=False)
            print(f"{sc} {mode}: CAGR {runs[sc][mode]['cagr']:+.2f}% PF {runs[sc][mode]['pf_usd']:.2f} savdo {runs[sc][mode]['trades']}", flush=True)
        if not a.no_wf:
            wf[sc] = walk_forward(panel_new, sc, cfg, capital, risk, warmup)
    # Tasodifiy tanlov bazasi: bir xil eligible/likvidlik, bir xil bajarilish va xarajat, ball ishlatilmaydi.
    rnd: Dict = {}
    if a.random_seeds > 0:
        base = mode_params("bot", scorings[0], cfg, capital, risk)
        vals = []
        for seed in range(a.random_seeds):
            m_ = metrics(bt.simulate(panel_new, replace(base, random_select_seed=seed)))
            vals.append({"seed": seed, "cagr": m_["cagr"], "pf_usd": m_["pf_usd"], "sharpe": m_["sharpe"],
                         "max_dd": m_["max_dd"], "trades": m_["trades"]})
        cg = np.array([v["cagr"] for v in vals])
        rnd = {"runs": vals, "cagr_median": float(np.median(cg)), "cagr_p5": float(np.percentile(cg, 5)),
               "cagr_p95": float(np.percentile(cg, 95)),
               "pf_median": float(np.median([v["pf_usd"] for v in vals])),
               "strategy_percentile": {sc: float((cg < runs[sc]["bot"]["cagr"]).mean() * 100) for sc in scorings}}
    sens: Dict[str, Dict] = {}
    if "v1" in scorings:
        base = mode_params("bot", "v1", cfg, capital, risk)
        variants = {
            "standart": (panel_new, base),
            "min komissiya $1": (panel_new, replace(base, min_commission=1.0)),
            "kasr aksiya": (panel_new, replace(base, fractional=True)),
            "xarajat/risk chegarasi o'chiq": (panel_new, replace(base, max_cost_risk=None)),
            "risk 1%": (panel_new, replace(base, risk_pct=0.01)),
            "kapital $50 000": (panel_new, replace(base, capital=50_000.0)),
            "xarajatsiz (0%, chegara o'chiq)": (panel_new, replace(base, commission_pct=0.0, min_commission=0.0,
                                                                      slippage_pct=0.0, max_cost_risk=None)),
            "slippage 0.15% (xarajat/risk chegarasi o'chiq)": (panel_new, replace(base, slippage_pct=0.0015, max_cost_risk=None)),
            "likvidlik $50M": (bt.build_panel(pm, liquidity=replace(cfg, min_dollar_volume=50e6)), base),
        }
        for k, (pan, p) in variants.items():
            sens[k] = metrics(bt.simulate(pan, p))
    manifest = {
        "commit": _git_sha(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "platform": platform.platform(),
        "source": source, "data_sha256": data_sha, "config_sha256": config_sha, "config": config,
        "coverage": coverage(pm, requested), "limitations": LIMITATIONS,
    }
    out = {"manifest": manifest, "engine": cfg.describe(), "scorings": scorings, "runs": runs, "walk_forward": wf,
           "sensitivity": sens, "random_baseline": rnd}
    if a.no_wf:
        out["walk_forward"] = {sc: {"grid": [], "walk_forward": {}, "oos_total_wf": float("nan"),
                                    "oos_total_frozen_same_years": float("nan")} for sc in scorings}
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    report = render(out)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)
    summ = os.getenv("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    return out


if __name__ == "__main__":
    main()
