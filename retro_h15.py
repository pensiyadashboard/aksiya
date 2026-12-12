"""Retrospektiv sinov (3 muddat alohida, yana 10–15 kunlik nomzod usullar). Savdo tavsiyasi emas, Telegram'siz.

Qoidalar OLDINDAN belgilangan (2026-12-11), natijaga qarab o'zgartirilmaydi:
  Muddatlar: 4 / 15 / 60 sessiya (horizon_study.py usullari o'zgarishsiz).
  15 sessiya uchun YANGI nomzodlar (barchasi ≥ $10, ≥ $20M hajm, ≥ 260 kun tarix, SMA200 ustida):
    mom6_1   : 6-1 oy momentum (C[-21]/C[-147]-1)
    hi52     : 52 haftalik maksimumga yaqinlik (C / max252)
    lowvol   : 126 kunlik daromad > 0 bo'lganlardan eng past 60 kunlik volatillik
    *_rejim  : xuddi shu, lekin SPY < SMA200 bo'lsa naqdda (daromad 0, SPY bilan solishtiriladi)
  Oynalar: to'liq (≈10 yil) va oxirgi 5 yil (qaror sanasi bo'yicha). Universe: bugungi ro'yxat va PIT a'zolari.
  Look-ahead yo'q: qaror kuni d yopilishida ma'lum ma'lumot; kirish d+1 ochilishi; chiqish d+h yopilishi; xarajat 0.15%/tomon.
  Ko'p sinov: 10 usul × 2 universe × 2 oyna, shuning uchun mezon qattiqroq: t ≥ 2.5 (Bonferroni'siz taxminiy).
Qo'shimcha: eng yomon davr, zararli davrlar ulushi (yolg'on signal ko'rsatkichi), max DD.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

import horizon_study as hs

T_MIN = 2.5


def pead_proxy(p: "hs.Panel", min_ret: float, window: int = 10, vol_mult: float = 3.0, min_gap: float = 0.03) -> pd.DataFrame:
    """Hisobotdan keyingi drift (PEAD) NARX-HAJM PROKSISI (haqiqiy earnings sanasi/surprise bepul PIT ma'lumotda yo'q).

    Hodisa kuni k: hajm >= vol_mult * (oldingi 20 kun o'rtacha hajmi), ochilish gapi >= min_gap, kun daromadi >= min_ret.
    Signal: oxirgi `window` sessiya ichidagi eng so'nggi hodisa bo'lib, hozirgi yopilish hodisa kuni yopilishidan past
    bo'lmasa (xabar so'nmagan). Ball = hodisadan oldingi yopilishdan beri daromad. Faqat d kunigacha ma'lumot.
    """
    C, O, V = p.C, p.O, p.V
    prev = C.shift(1)
    ret = C / prev - 1
    gap = O / prev - 1
    vr = V / V.rolling(20, min_periods=20).mean().shift(1)
    ev = (vr >= vol_mult) & (gap >= min_gap) & (ret >= min_ret)
    ev_close = C.where(ev).ffill(limit=window)
    base = prev.where(ev).ffill(limit=window)
    score = (C / base - 1).where(C >= ev_close)
    return score.where(p.eligible)


def cand_scores(p: "hs.Panel") -> dict:
    ok = p.eligible & (p.C > p.sma200)
    ret1d = p.C.pct_change(fill_method=None)
    return {
        "pead": pead_proxy(p, 0.04),
        "pead_kuchli": pead_proxy(p, 0.08),
        "mom6_1": (p.C.shift(21) / p.C.shift(147) - 1).where(ok),
        "hi52": (p.C / p.C.rolling(252, min_periods=252).max()).where(ok),
        "lowvol": (-ret1d.rolling(60, min_periods=60).std()).where(ok & (p.C / p.C.shift(126) - 1 > 0)),
    }


def regime_adjust(r: pd.DataFrame, p: "hs.Panel") -> pd.DataFrame:
    reg = (p.spy_c > p.spy_c.rolling(200, min_periods=200).mean())
    on = reg.reindex(r["decision"]).fillna(False).to_numpy()
    out = r.copy()
    out["cash"] = ~on
    out.loc[~on, ["ret", "rand_med"]] = 0.0
    out.loc[~on, "hit_stock"] = 0.0
    return out


def extra(r: pd.DataFrame) -> dict:
    return {"worst": float(r["ret"].min() * 100), "loss_share": float((r["ret"] < 0).mean() * 100),
            "big_loss_share": float((r["ret"] < -0.05).mean() * 100)}


def window(r: pd.DataFrame, years: int | None) -> pd.DataFrame:
    if years is None or r.empty:
        return r
    return r[r["decision"] >= r["decision"].max() - pd.DateOffset(years=years)]


def run_all(p, pm, mem_map, h_map, cand):
    rows = []
    for uname, mem in mem_map.items():
        for name, (sc, h, regime) in h_map.items():
            rng = np.random.default_rng(12345)
            r = hs.run_horizon(p, sc, h, mem, rng)
            if regime:
                r = regime_adjust(r, p)
            for wname, yrs in (("10y", None), ("5y", 5)):
                w = window(r, yrs)
                s = hs.summarize(w, h)
                if "cash" in w.columns and (~w["cash"]).any():
                    # naqd davrlarda tasodifiy baza yo'q (0 = 0 teng): "tasodifiydan yaxshi" faqat investitsiyadagi davrlar bo'yicha
                    inv = w[~w["cash"]]
                    s["beat_random_median"] = float((inv["ret"] > inv["rand_med"]).mean() * 100)
                    s["cash_share"] = float(w["cash"].mean() * 100)
                if s.get("n", 0) == 0:
                    continue
                s.update(extra(w))
                ok = s["mean_excess"] > 0 and s["t_excess"] >= T_MIN and s["beat_random_median"] > 50
                rows.append({"universe": uname, "method": name, "h": h, "window": wname, "s": s, "ok": bool(ok)})
    return rows


def render(rows, sha, msha):
    L = ["# Retrospektiv sinov: 3 muddat va 10–15 kunlik nomzodlar", "",
         "> Savdo tavsiyasi emas. Qoidalar oldindan belgilangan; natijaga qarab o'zgartirilmaydi. Ma'lumot oldin ko'rilgan (toza OOS emas).", "",
         f"- Ma'lumot sha256 `{sha[:16]}…`; a'zolik fayli sha256 `{(msha or '-')[:16]}…`; xarajat 0.15%/tomon; TOP 5; mezon: ortiqcha > 0 va t ≥ {T_MIN} va tasodifiy medianadan > 50%", ""]
    for uni in dict.fromkeys(r["universe"] for r in rows):
        for win in ("10y", "5y"):
            L += [f"## {uni} — oyna {win}", "",
                  "| Usul | Muddat | Davrlar | CAGR | SPY CAGR | O'rtacha ortiqcha | t | Zararli davrlar | Eng yomon davr | Max DD | Tasodifiydan yaxshi | Mezon |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                if r["universe"] != uni or r["window"] != win:
                    continue
                s = r["s"]
                L.append(f"| {r['method']} | {r['h']} | {s['n']} | {s['cagr']:+.1f}% | {s['spy_cagr']:+.1f}% | {s['mean_excess']:+.2f}% | "
                         f"{s['t_excess']:.2f} | {s['loss_share']:.0f}% | {s['worst']:.1f}% | {s['max_dd']:.1f}% | "
                         f"{s['beat_random_median']:.0f}% | {'✅' if r['ok'] else '❌'} |")
            L.append("")
    L += ["## Cheklovlar", "",
          "- 'Bugungi ro'yxat' survivorship bias'ga ega (E0: ≈ +5 pp/yil optimistik); PIT ham delist qilinganlarning ko'pini o'z ichiga olmaydi (narx yo'q).",
          "- Faqat narx asosidagi qoidalar; fundamental/yangilik tarixiy emas.",
          "- Davrlar h sessiyada bir marta (ustma-ust tushmaydi); 5 yillik oynada davrlar soni kam (≈ 80 ta 15 kunlik).",
          "- Ko'p sinov: tasodifan 'o'tgan' usul bo'lishi mumkin; o'tganlari faqat prospektiv jurnalga."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data")
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--membership")
    ap.add_argument("--out", default="retro_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pm, sha = (hs.demo_map(), "demo") if a.demo else hs.load_frozen(a.data)
    p = hs.Panel(pm)
    base = {"qisqa4": (hs.scores_short(p), 4, False), "texnik15": (hs.scores_mid(p, pm), 15, False),
            "momentum60": (hs.scores_long(p), 60, False)}
    c = cand_scores(p)
    for k, sc in c.items():
        base[k + "15"] = (sc, 15, False)
        base[k + "15_rejim"] = (sc, 15, True)
    base["momentum15"] = (hs.scores_long(p), 15, False)
    mem_map = {"bugungi ro'yxat": None}
    msha = None
    if a.membership:
        mem, msha = hs.load_membership(a.membership, p.dates, p.tickers)
        mem_map["PIT a'zolar (narxi borlari)"] = mem
    rows = run_all(p, pm, mem_map, base, c)
    text = render(rows, sha, msha)
    open(os.path.join(a.out, "retro_h15.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
