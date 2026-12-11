"""Tarixiy filtr nomuvofiqligini o'lchash: win_rate >= 40% qoidasi PF >= 1.2 bilan qanchalik to'qnashadi.

Botning o'z funksiyalari (scanner/analysis_v5) bilan, muzlatilgan narxlarda, har ticker oxirgi ~5 yil (botdagi period="5y").
Telegram'siz, savdo tavsiyasi emas. Qoida: win = R > 0 (analysis_v5.historical_v5 bilan bir xil).
Chiqish turlari (R bo'yicha taxminiy): stop (R <= -0.9), breakeven (|R| < 0.15), target (R >= 1.8), boshqa/vaqt.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

import horizon_study as hs

YEARS_BARS = 1300
FEE = 0.001


def trades_R(ind, scores, max_hold=15, fee=FEE):
    """analysis_v5.historical_v5 ning nusxasi, lekin har savdo (kirish indeksi, R, chiqish sababi) ni qaytaradi (parity testi bor)."""
    import engine
    out = []
    i = 260
    while i + max_hold < len(ind):
        if scores.iloc[i] < 65 or not math.isfinite(float(ind.ATR14.iloc[i])) or ind.ATR14.iloc[i] <= 0:
            i += 1
            continue
        atr = float(ind.ATR14.iloc[i])
        entry = float(ind.Open.iloc[i + 1])
        risk = 1.5 * atr
        if entry <= risk:
            i += 1
            continue
        t = engine.OpenTrade(entry=entry, stop=entry - risk, target=entry + 2 * risk, be_trigger=entry + risk)
        exit_p = entry
        for j in range(i + 1, i + max_hold + 1):
            bar = ind.iloc[j]
            o, h, l, c = map(float, (bar.Open, bar.High, bar.Low, bar.Close))
            ex = engine.step_exit(t, o, h, l, c, first_day=(j == i + 1), max_hold=max_hold, target_on_entry_day=True)
            if ex is not None:
                exit_p = ex[0]
                break
        out.append({"i": i, "R": (exit_p - entry - fee * (exit_p + entry)) / risk,
                    "reason": ex[1] if ex is not None else "muddat"})
        i = j + 1
    return out


def stats(R):
    if not R:
        return 0.0, 0.0, 0
    wins = sum(x for x in R if x > 0)
    losses = -sum(x for x in R if x < 0)
    pf = round(min(99, wins / losses), 2) if losses else (99.0 if wins else 0.0)
    return round(100 * sum(x > 0 for x in R) / len(R), 1), pf, len(R)


def reason_split(tr: pd.DataFrame) -> dict:
    """Haqiqiy chiqish sababi (engine.step_exit) bo'yicha ulush: R diapazoni emas."""
    if tr.empty:
        return {}
    r = tr["reason"].astype(str)
    return {"stop": int(r.str.startswith("stop").sum()), "breakeven": int((r == "breakeven").sum()),
            "maqsad": int(r.str.startswith("maqsad").sum()), "muddat": int((r == "muddat").sum())}


def _pool(tr: pd.DataFrame):
    if tr.empty:
        return {"n": 0, "pf": float("nan"), "meanR": float("nan")}
    w = tr.loc[tr["R"] > 0, "R"].sum()
    l = -tr.loc[tr["R"] < 0, "R"].sum()
    return {"n": int(len(tr)), "pf": float(w / l) if l > 0 else float("nan"), "meanR": float(tr["R"].mean())}


def persistence(tr: pd.DataFrame, n_boot: int = 1000, seed: int = 7) -> str:
    """Tarixni ikkiga bo'lib: 1-yarmida tanlangan tikerlar 2-yarmida ham yaxshimi (OOS persistence)."""
    h1, h2 = tr[tr["half"] == 1], tr[tr["half"] == 2]
    g = h1.groupby("t")["R"].agg(["count", lambda x: x[x > 0].sum() / max(1e-9, -x[x < 0].sum()), lambda x: (x > 0).mean() * 100])
    g.columns = ["n", "pf", "wr"]
    sets = {
        "A: 1-yarmida PF≥1.2 (n≥10)": set(g[(g.n >= 10) & (g.pf >= 1.2)].index),
        "B: A va win≥40% (hozirgi qoida)": set(g[(g.n >= 10) & (g.pf >= 1.2) & (g.wr >= 40)].index),
        "D: PF≥1.2 lekin win<40% (qoida rad etadi)": set(g[(g.n >= 10) & (g.pf >= 1.2) & (g.wr < 40)].index),
        "C: barcha tikerlar (baza)": set(g.index),
    }
    rng = np.random.default_rng(seed)
    tick = sorted(set(h2["t"]))
    by = {t: h2[h2["t"] == t]["R"].to_numpy() for t in tick}
    allm = np.concatenate(list(by.values())).mean() if by else float("nan")
    L = ["## OOS barqarorlik: 1-yarmida tanlash, 2-yarmida o'lchash", "",
         "| Guruh | Tikerlar | 2-yarm savdolar | 2-yarm PF | 2-yarm o'rtacha R | farq baza bilan (95% CI, tiker bo'yicha bootstrap) |", "|---|---|---|---|---|---|"]
    for name, ts in sets.items():
        sub = h2[h2["t"].isin(ts)]
        p = _pool(sub)
        tl = [t for t in tick if t in ts]
        diffs = []
        for _ in range(n_boot):
            if not tl:
                break
            pick = rng.choice(tl, len(tl))
            diffs.append(np.concatenate([by[t] for t in pick]).mean() - allm)
        ci = f"{np.percentile(diffs, 2.5):+.3f} … {np.percentile(diffs, 97.5):+.3f}" if diffs else "—"
        L.append(f"| {name} | {len(tl)} | {p['n']} | {p['pf']:.2f} | {p['meanR']:+.3f} | {ci} |")
    L += ["", "Izoh: 2-yarm natijasi 1-yarmidan mustaqil tanlangan guruhlar uchun; farq bazaga nisbatan. CI nol ni o'z ichiga olsa, tanlash 2-yarmda foyda bermagan.",
          "", "Chiqish sababi (engine.step_exit, R diapazoni emas): " + ", ".join(f"{k} {v}" for k, v in reason_split(tr).items())]
    return "\n".join(L)


def classify(R):
    a = np.array(R)
    return {"stop": int((a <= -0.9).sum()), "breakeven": int((np.abs(a) < 0.15).sum()),
            "target": int((a >= 1.8).sum()), "other": int(((a > -0.9) & (a < 1.8) & (np.abs(a) >= 0.15)).sum())}


def analyse(pm):
    import scanner as s
    from analysis_v5 import historical_v5, technical_v5
    spy = pm["SPY"]
    rows, allR, allT = [], [], []
    for t in sorted(k for k in pm if k not in ("SPY", "QQQ")):
        df = pm[t].dropna(subset=["Close"]).tail(YEARS_BARS)
        if len(df) < 400:
            continue
        ind = s.compute_indicators(df)
        tv = technical_v5(ind, s.rolling_rs_vs_spy(ind, spy), s.dist_52w_series(ind))
        tr = trades_R(ind, tv)
        R = [x["R"] for x in tr]
        wr, pf, n = stats(R)
        wr0, pf0, n0 = historical_v5(ind, tv)
        if (wr, pf, n) != (wr0, pf0, n0):
            raise AssertionError(f"parity buzildi: {t} {(wr, pf, n)} != {(wr0, pf0, n0)}")
        rows.append({"t": t, "wr": wr, "pf": pf, "n": n})
        half = len(ind) // 2
        for x in tr:
            allT.append({"t": t, "half": 1 if x["i"] < half else 2, **x})
        allR.extend(R)
    return pd.DataFrame(rows), allR, pd.DataFrame(allT)


def render(df, allR, sha):
    ok_n = df[df["n"] >= 15]
    pf12 = ok_n[ok_n["pf"] >= 1.2]
    gate_now = pf12[pf12["wr"] >= 40]
    only_wr = pf12[pf12["wr"] < 40]
    c = classify(allR) if allR else {}
    tot = max(1, sum(c.values()))
    L = ["# win_rate >= 40% qoidasi va 1:2 chiqish: tarixiy o'lchov", "",
         f"> Savdo tavsiyasi emas. Muzlatilgan narx sha256 `{sha[:16]}…`, har ticker oxirgi ≈{YEARS_BARS} sessiya, bot funksiyalari (parity tekshirildi).", "",
         f"- Tikerlar: {len(df)}; savdolar ≥ 15 bo'lganlar: {len(ok_n)}", f"- PF ≥ 1.2 (va savdolar ≥ 15): {len(pf12)}",
         f"  - shulardan win_rate ≥ 40% (hozirgi qoida o'tkazadi): {len(gate_now)}",
         f"  - shulardan win_rate < 40% (faqat shu qoida rad etadi): {len(only_wr)}",
         f"- Barcha savdolar: {len(allR)}; o'rtacha R {np.mean(allR):+.3f}" if allR else "- savdo yo'q", ""]
    if allR:
        L += ["| Chiqish turi (R bo'yicha) | Ulush |", "|---|---|"] + [f"| {k} | {v / tot * 100:.0f}% |" for k, v in c.items()]
        L += ["", f"- Win (R>0) ulushi: {np.mean(np.array(allR) > 0) * 100:.0f}%; PF (hamma savdo birgalikda): "
              f"{sum(x for x in allR if x > 0) / max(1e-9, -sum(x for x in allR if x < 0)):.2f}", ""]
    if len(only_wr):
        L += ["PF ≥ 1.2 bo'lib faqat win_rate < 40% sababli rad etiladiganlar (win_rate o'rtacha / PF o'rtacha): "
              f"{only_wr['wr'].mean():.1f}% / {only_wr['pf'].mean():.2f}", ""]
    L += ["## Cheklov", "", "- Tarixiy PF ham ballga kiradi (history_score), ya'ni bu qoida bilan ball ikki marta jazolaydi.",
          "- Bu tikerning o'z tarixi bo'yicha; natijaning kelajakdagi foydaga aloqasi isbotlanmagan (retro_h15 da bot balli SPY'dan ustun emas)."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data")
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="filter_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pm, sha = (hs.demo_map(n_days=1600, n=30), "demo") if a.demo else hs.load_frozen(a.data)
    df, allR, tr = analyse(pm)
    text = render(df, allR, sha) + "\n\n" + persistence(tr)
    open(os.path.join(a.out, "filter.md"), "w").write(text)
    df.to_csv(os.path.join(a.out, "per_ticker.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
