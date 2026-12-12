"""10–15 kunlik PROGNOZ JURNALI (faqat PAPER, savdo tavsiyasi emas).

Har ishga tushishda:
  1) har bir usul uchun TOP 5 aksiya sana bilan jurnalga yoziladi (oldindan belgilangan qoidalar, o'zgarmaydi);
  2) 15 sessiya o'tgan eski prognozlar haqiqiy narxlarda baholanadi: kirish = signal kunidan keyingi sessiya ochilishi,
     chiqish = 15-sessiya yopilishi, xarajat 0.15%/tomon, SPY bilan solishtiriladi;
  3) Telegram'ga (faqat chiqish yo'nalishi) joriy ro'yxat va natijalar jadvali yuboriladi.

Usullar (qoidalar horizon_study.py bilan bir xil, natijaga qarab o'zgartirilmaydi):
  texnik    — botning V5 texnik balli (≥65, 52h maksimumdan ≤25% past)
  momentum  — SMA200 ustida, 12-1 oy momentum
  mom6_1    — SMA200 ustida, 6-1 oy momentum (retro_h15.py, 2026-12-11 dan qo'shildi)
  qaytish   — o'sish tendensiyasida, oxirgi 5 kunda eng ko'p tushgan
  tasodifiy — o'sha ruxsat etilgan to'plamdan tasodifiy 5 ta (baza)
Jurnal AES-GCM bilan shifrlanadi (STATE_KEY), ochiq repoga tushmaydi.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import horizon_study as hs

H = 15
TOP = 5
COST = hs.COST
METHODS = ["mom6_1", "pead", "momentum", "texnik", "qaytish", "tasodifiy"]
PRIMARY = "mom6_1"  # asosiy tizim: retro natijada PIT'da ortiqcha daromadi musbat (+0.6%, t 1.0, ahamiyatsiz) yagona usul; qolganlari kuzatuv
STOP_ATR, TARGET_ATR = 2.0, 4.0
JOURNAL_PATH = os.getenv("FORECAST_JOURNAL_PATH", "forecast_state/journal.enc")


def atr14(h: pd.Series, l: pd.Series, c: pd.Series) -> float:
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    v = tr.rolling(14, min_periods=14).mean().iloc[-1]
    return float(v) if v == v else float("nan")


def method_scores(p: "hs.Panel", pm: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
    """Oxirgi sessiya uchun har bir usulning ball qatori (NaN = mos emas)."""
    last = len(p.dates) - 1
    out = {
        "texnik": hs.scores_mid(p, pm).iloc[last],
        "momentum": hs.scores_long(p).iloc[last],
        "qaytish": hs.scores_short(p).iloc[last],
    }
    import retro_h15
    out["mom6_1"] = retro_h15.cand_scores(p)["mom6_1"].iloc[last]
    out["pead"] = retro_h15.pead_proxy(p, 0.04).iloc[last]
    out["tasodifiy"] = p.eligible.iloc[last].astype(float).where(p.eligible.iloc[last])
    return {k: v.dropna() for k, v in out.items()}


def make_forecasts(p: "hs.Panel", pm: Dict[str, pd.DataFrame], seed: Optional[int] = None) -> List[Dict]:
    last = len(p.dates) - 1
    date = p.dates[last].strftime("%Y-%m-%d")
    rng = np.random.default_rng(seed if seed is not None else int(p.dates[last].strftime("%Y%m%d")))
    res = []
    for m, s in method_scores(p, pm).items():
        if len(s) < TOP:
            continue
        if m == "tasodifiy":
            pick = list(rng.choice(sorted(s.index), TOP, replace=False))
        else:
            pick = list(s.sort_values(ascending=False, kind="stable").index[:TOP])
        items = []
        for t in pick:
            df = pm[t].reindex(p.dates)
            c = float(df["Close"].iloc[last])
            a = atr14(df["High"], df["Low"], df["Close"])
            items.append({
                "t": t, "close": round(c, 4), "atr": None if a != a else round(a, 4),
                "stop": None if a != a else round(c - STOP_ATR * a, 4),
                "target": None if a != a else round(c + TARGET_ATR * a, 4),
                "score": round(float(s[t]), 4),
                "dist_52w": round(float(c / df["Close"].tail(252).max() * 100 - 100), 1),
            })
        res.append({"id": f"{date}|{m}", "signal_date": date, "method": m, "h": H, "picks": items,
                    "spy_close": round(float(p.spy_c.iloc[last]), 4), "status": "open", "pool_n": int(len(s))})
    return res


def enrich(forecasts: List[Dict], fetch_fund=None, fetch_news=None) -> None:
    """Prognoz kartasi uchun fundamental va yangilik ma'lumoti (har tiker bir marta). Xato jim yutilmaydi: holat yoziladi.

    fund: V5 fundamental ball (0-100) va qamrov (maks. 100); earn_days: hisobotgacha kunlar (15 sessiyalik oyna
    ichida bo'lsa xavf belgisi); news: ok | empty | error va 7 kunlik kalit-so'z bahosi (mustaqil tasdiq emas).
    """
    import analysis_v5
    if fetch_fund is None or fetch_news is None:
        import scanner as sc
        fetch_fund = fetch_fund or sc.fetch_fundamental
        fetch_news = fetch_news or analysis_v5.news_context
    cache: Dict[str, Dict] = {}
    for f in forecasts:
        if f["method"] == "tasodifiy":
            continue
        for it in f["picks"]:
            t = it["t"]
            if t not in cache:
                info: Dict = {}
                try:
                    fm = fetch_fund(t)
                    if getattr(fm, "data_ok", False):
                        sc_, cov = analysis_v5.fundamental_v5(fm)
                        info.update(fund=int(sc_), fund_cov=int(cov), earn_days=fm.days_to_earnings,
                                    sector=getattr(fm, "sector", ""))
                    else:
                        info["fund_status"] = "ma'lumot yo'q"
                except Exception as e:  # noqa: BLE001
                    info["fund_status"] = f"xato: {type(e).__name__}"
                try:
                    ns, _note, st = fetch_news(t)
                    info.update(news_score=float(ns), news_status=st)
                except Exception as e:  # noqa: BLE001
                    info["news_status"] = f"xato: {type(e).__name__}"
                cache[t] = info
            it["tahlil"] = cache[t]


def evaluate(journal: Dict, p: "hs.Panel") -> int:
    """Pishgan prognozlarni baholaydi; yangi baholanganlar sonini qaytaradi."""
    n_done = 0
    pos = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(p.dates)}
    for f in journal["forecasts"]:
        if f["status"] != "open":
            continue
        i = pos.get(f["signal_date"])
        if i is None or i + f["h"] >= len(p.dates):
            continue
        e, x = i + 1, i + f["h"]
        rets = {}
        late_exit = []
        unfilled = []
        for it in f["picks"]:
            t = it["t"]
            if t not in p.O.columns:
                continue  # ma'lumot umuman yo'q: ma'lumot muammosi (quyidagi 'invalid' qoidasi)
            o, c = p.O[t].iloc[e], p.C[t].iloc[x]
            if not (o > 0):
                # kirish kuni savdo bo'lmagan: order bajarilmagan, ulush naqd (0%). Tashlab yuborish o'rtachani
                # qolgan aksiyalar bilan almashtirib yuboradi; backtest (horizon_study, entry_policy="cash") bilan bir xil.
                rets[t] = 0.0
                unfilled.append(t)
                continue
            if not (c > 0):
                # x kuni yopilish yo'q (savdo to'xtagan/qo'shib olingan): aksiyani jimgina tashlab ketish
                # natijani yaxshilab ko'rsatadi (survivorship). Oxirgi mavjud yopilish ishlatiladi va belgilanadi.
                cx, _ = hs.exit_prices(p, e, x, [t])
                c = cx.iloc[0]
                if not (c > 0):
                    continue
                late_exit.append(t)
            rets[t] = float((c * (1 - COST)) / (o * (1 + COST)) - 1)
        spy = float(p.spy_c.iloc[x] / p.spy_o.iloc[e] - 1)
        if len(rets) < len(f["picks"]) - 1:  # 2 va undan ko'p tiker uchun narx yo'q: baholanmaydi (jim o'tkazilmaydi)
            f["status"] = "invalid"
            f["result"] = {"reason": "narx yetarli emas", "n": len(rets)}
        else:
            r = float(np.mean(list(rets.values())))
            f["status"] = "done"
            f["result"] = {"exit_date": p.dates[x].strftime("%Y-%m-%d"), "ret": round(r, 5), "spy": round(spy, 5),
                           "excess": round(r - spy, 5), "per_ticker": {k: round(v, 5) for k, v in rets.items()},
                           "exit_last_available": late_exit, "not_filled": unfilled}
        n_done += 1
    return n_done


def add_forecasts(journal: Dict, new: List[Dict]) -> int:
    have = {f["id"] for f in journal["forecasts"]}
    added = 0
    for f in new:
        if f["id"] not in have:
            journal["forecasts"].append(f)
            added += 1
    return added


def summarize(journal: Dict) -> Dict[str, Dict]:
    out = {}
    done = [f for f in journal["forecasts"] if f["status"] == "done"]
    rnd = {f["signal_date"]: f["result"]["ret"] for f in done if f["method"] == "tasodifiy"}
    for m in METHODS:
        fs = [f for f in done if f["method"] == m]
        ex = [f["result"]["excess"] for f in fs]
        out[m] = {
            "n": len(fs),
            "mean_excess": float(np.mean(ex)) if ex else None,
            "mean_ret": float(np.mean([f["result"]["ret"] for f in fs])) if fs else None,
            "beat_spy": float(np.mean([e > 0 for e in ex])) if ex else None,
            "beat_random": (float(np.mean([f["result"]["ret"] > rnd[f["signal_date"]] for f in fs if f["signal_date"] in rnd]))
                            if m != "tasodifiy" and any(f["signal_date"] in rnd for f in fs) else None),
        }
    return out


def _pct(x: Optional[float], d: int = 1) -> str:
    return "—" if x is None or x != x else f"{x * 100:+.{d}f}%"


def render(journal: Dict, new: List[Dict], asof: str) -> List[str]:
    """Telegram uchun HTML xabarlar (har biri ≤ 3500 belgi). Savdo tavsiyasi emas."""
    head = (f"🧪 <b>10–15 kunlik prognoz jurnali</b> — {asof}\n"
            "PAPER, savdo tavsiyasi emas. Usullar sinov uchun: har biri 15 sessiyadan keyin SPY bilan o'lchanadi.\n")
    msgs = [head]
    for f in sorted(new, key=lambda x: x["method"] != PRIMARY):
        if f["method"] == "tasodifiy":
            continue
        tag = " ⭐ ASOSIY TIZIM" if f["method"] == PRIMARY else " (kuzatuv, sinov)"
        lines = [f"\n<b>{f['method'].upper()}</b>{tag} (TOP {TOP}, nomzodlar: {f['pool_n']})"]
        for it in f["picks"]:
            lv = "" if it["stop"] is None else f" | stop {it['stop']:.2f} / maqsad {it['target']:.2f}"
            a = it.get("tahlil") or {}
            fd = f" | fund {a['fund']}/100" if "fund" in a else ""
            er = a.get("earn_days")
            fl = " ⚠️hisobot oynada" if isinstance(er, (int, float)) and 0 <= er <= 21 else ""
            ns = a.get("news_status")
            nw = "" if ns is None else f" | yangilik {ns}" + (f" {a['news_score']:.0f}" if ns == "ok" else "")
            lines.append(f"• {it['t']} ${it['close']:.2f}, 52h {it['dist_52w']:+.0f}%{lv}{fd}{nw}{fl}")
        msgs.append("\n".join(lines))
    s = summarize(journal)
    tab = ["\n<b>Natijalar (baholangan prognozlar, SPY'ga nisbatan, xarajat bilan)</b>"]
    for m in METHODS:
        r = s[m]
        if r["n"] == 0:
            tab.append(f"{m}: hali baholanmagan")
        else:
            br = "" if r["beat_random"] is None else f", tasodifiydan yaxshi {r['beat_random'] * 100:.0f}%"
            tab.append(f"{m}: n={r['n']}, o'rtacha {_pct(r['mean_ret'])}, SPY'dan farq {_pct(r['mean_excess'])}, "
                       f"SPY'ni {r['beat_spy'] * 100:.0f}% yengdi{br}")
    tab.append("Eslatma: n kichik; prognozlar ustma-ust tushadi. 30+ baholangan prognozgacha xulosa yo'q.")
    msgs.append("\n".join(tab))
    out, cur = [], ""
    for m in msgs:
        if len(cur) + len(m) > 3500:
            out.append(cur)
            cur = ""
        cur += m
    out.append(cur)
    return out


def empty_journal() -> Dict:
    return {"version": 1, "forecasts": []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="tarmoqsiz sinov (Telegram yo'q, jurnal yozilmaydi)")
    ap.add_argument("--init", action="store_true", help="jurnalni birinchi marta yaratish")
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args(argv)

    import state_store
    if a.demo:
        pm = hs.demo_map(n_days=600, n=40)
        journal = empty_journal()
    else:
        key = state_store.load_key()
        journal = state_store.load_or_init(JOURNAL_PATH, key, "forecast", a.init, 0, empty_journal())
        import scanner as s
        tickers, _ = s.load_universe("all")
        pm = s.download_prices_batched(sorted(set(tickers) | {"SPY"}), period="3y", min_rows=260)
        if "SPY" not in pm or len(pm) < 300:
            print(f"XATO: narxlar yetarli emas ({len(pm)} tiker); jurnal o'zgartirilmadi.")
            return 2
    p = hs.Panel(pm)
    asof = p.dates[-1].strftime("%Y-%m-%d")
    done = evaluate(journal, p)
    new = make_forecasts(p, pm)
    if not a.demo:
        enrich(new)
    added = add_forecasts(journal, new)
    print(f"Sana {asof}: {done} ta prognoz baholandi, {added} ta yangisi yozildi, jami {len(journal['forecasts'])}.")
    msgs = render(journal, new, asof)
    if a.demo:
        print("\n\n".join(msgs))
        return 0
    res = state_store.write(JOURNAL_PATH, journal, key, "forecast")
    with open(JOURNAL_PATH + ".seq", "w") as f:
        f.write(str(res["seq"]))
    print(f"Jurnal saqlandi (seq {res['seq']}).")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if token and chat and not a.no_telegram:
        import tg_send
        d = tg_send.broadcast(token, [chat], msgs)
        print(f"Telegram: yuborildi {d.sent}, xato {d.failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
