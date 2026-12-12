"""Metodologik tekshiruv: chiqish narxi look-ahead xatosi, boshlang'ich kunga sezgirlik va ko'p sinov tuzatmasi.

Savdo tavsiyasi emas, Telegram'siz, tiker nomlari chop etilmaydi (faqat jamlangan raqamlar).
Usullar va qoidalar retro_h15.py / horizon_study.py dagidek, o'zgartirilmagan. Faqat baholash qoidasi tekshiriladi:
  legacy     : eski — nomzodlar d+h kuni yopilish narxi borlar bilan cheklangan (kelajakka qarash).
  last_close : tuzatilgan — tanlov faqat d kunidagi ma'lumot bilan; chiqish narxi yo'q bo'lsa oxirgi mavjud yopilish.
  worst      : tuzatilgan tanlov, chiqish narxi yo'q bo'lsa -100% (pastki chegara, sezgirlik).
  skip/cash  : d+1 ochilmagan aksiya o'rniga keyingisi kiradimi (skip, eski) yoki ulushi naqd qoladimi (cash, tuzatilgan).
  last_close haqiqiy sotuv narxi emas, faqat sezgirlik ssenariysi.
Boshlang'ich kun (phase): 15 sessiyalik usullar 15 xil boshlang'ich kun bilan; bitta boshlanish tasodifiy omad bo'lishi mumkin.
Ko'p sinov: barcha (usul × universe) bo'yicha bir tomonlama p (normal yaqinlashuv) va Holm tuzatmasi.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

import horizon_study as hs
import retro_h15 as rh


def p_one_sided(t: float) -> float:
    if not np.isfinite(t):
        return float("nan")
    return 0.5 * math.erfc(t / math.sqrt(2))


def block_bootstrap(x, reps: int = 2000, block: int = 0, seed: int = 7):
    """Harakatlanuvchi blokli bootstrap (moving block): ketma-ket davrlar bog'liq bo'lishi mumkin (bozor rejimi),
    oddiy t esa davrlarni mustaqil deb oladi. Blok uzunligi standart: ceil(n^(1/3)).
    Qaytaradi: (o'rtacha uchun 95% oraliq past, yuqori, bir tomonlama p = P(o'rtacha <= 0) nol gipoteza ostida,
    lag-1 avtokorrelyatsiya). p markazlashtirilgan taqsimotdan: o'rtacha nolga surilib, kuzatilgan qiymat bilan solishtiriladi."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8:
        return float("nan"), float("nan"), float("nan"), float("nan")
    b = block or max(2, int(math.ceil(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    k = int(math.ceil(n / b))
    starts = rng.integers(0, n - b + 1, size=(reps, k))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(reps, -1)[:, :n]
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    m = x.mean()
    p = float(((means - m) >= m).mean())  # nol atrofida markazlashtirilgan taqsimotda kuzatilgandan katta ulush
    ac = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if x[:-1].std() > 0 and x[1:].std() > 0 else float("nan")
    return float(lo), float(hi), p, ac


def holm(pvals: list) -> list:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [float("nan")] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def methods(p, pm, with_mid=True):
    base = {"qisqa4": (hs.scores_short(p), 4, False), "momentum60": (hs.scores_long(p), 60, False),
            "momentum15": (hs.scores_long(p), 15, False)}
    if with_mid:
        base["texnik15"] = (hs.scores_mid(p, pm), 15, False)
    for k, sc in rh.cand_scores(p).items():
        base[k + "15"] = (sc, 15, False)
        base[k + "15_rejim"] = (sc, 15, True)
    return base


def one(p, sc, h, regime, mem, policy, phase=0, entry="cash"):
    r = hs.run_horizon(p, sc, h, mem, np.random.default_rng(12345), exit_policy=policy, phase=phase, entry_policy=entry)
    if regime and not r.empty:
        r = rh.regime_adjust(r, p)
    s = hs.summarize(r, h)
    if s.get("n", 0):
        lo, hi, pb, ac = block_bootstrap((r["ret"] - r["spy"]).values * 100)
        s.update({"bb_lo": lo, "bb_hi": hi, "p_boot": pb, "ac1": ac})
        s["missing_periods"] = int((r["n_missing_exit"] > 0).sum())
        s["missing_picks"] = int(r["n_missing_exit"].sum())
        s["unfilled_periods"] = int((r["n_unfilled"] > 0).sum())
        s["unfilled_picks"] = int(r["n_unfilled"].sum())
    return s


def run(p, pm, mem_map, with_mid=True):
    ms = methods(p, pm, with_mid)
    main_rows, phase_rows = [], []
    for uname, mem in mem_map.items():
        for name, (sc, h, regime) in ms.items():
            res = {pol: one(p, sc, h, regime, mem, pol) for pol in ("legacy", "last_close", "worst")}
            res["skip"] = one(p, sc, h, regime, mem, "last_close", entry="skip")
            main_rows.append({"universe": uname, "method": name, "h": h, **res})
            if h == 15:
                ts, ex = [], []
                for ph in range(h):
                    s = one(p, sc, h, regime, mem, "last_close", ph)
                    if s.get("n", 0):
                        ts.append(s["t_excess"]); ex.append(s["mean_excess"])
                if ts:
                    phase_rows.append({"universe": uname, "method": name, "t_min": min(ts), "t_med": float(np.median(ts)),
                                       "t_max": max(ts), "ex_min": min(ex), "ex_med": float(np.median(ex)), "ex_max": max(ex),
                                       "n_pass_t2": sum(t >= 2 for t in ts), "n_phase": len(ts)})
    pv = [p_one_sided(r["last_close"].get("t_excess", float("nan"))) for r in main_rows]
    finite = [i for i, v in enumerate(pv) if np.isfinite(v)]
    adj = holm([pv[i] for i in finite])
    for r in main_rows:
        r["p"] = float("nan"); r["p_holm"] = float("nan")
    for k, i in enumerate(finite):
        main_rows[i]["p"] = pv[i]; main_rows[i]["p_holm"] = adj[k]
    pb = [r["last_close"].get("p_boot", float("nan")) for r in main_rows]
    fin_b = [i for i, v in enumerate(pb) if np.isfinite(v)]
    adj_b = holm([pb[i] for i in fin_b])
    for r in main_rows:
        r["p_boot_holm"] = float("nan")
    for k, i in enumerate(fin_b):
        main_rows[i]["p_boot_holm"] = adj_b[k]
    return main_rows, phase_rows


def render(main_rows, phase_rows, sha, msha) -> str:
    f = lambda s, k, fmt: (format(s[k], fmt) if s.get("n", 0) and k in s else "—")  # noqa: E731
    L = ["# Metodologik tekshiruv: chiqish look-ahead, boshlang'ich kun, ko'p sinov", "",
         "> Savdo tavsiyasi emas. Usullar o'zgartirilmagan; faqat baholash qoidasi tekshirildi.", "",
         f"- Ma'lumot sha256 `{sha[:16]}…`; a'zolik sha256 `{(msha or '-')[:16]}…`; xarajat {hs.COST*100:.2f}%/tomon; TOP {hs.TOP}", "",
         "## 1. Eski va tuzatilgan baholash (to'liq oyna)", "",
         "| Universe | Usul | h | Davrlar eski/yangi | Ortiqcha eski | Ortiqcha yangi | Ortiqcha worst | t eski | t yangi | t worst | Chiqishsiz davrlar | Chiqishsiz aksiyalar | p | p (Holm) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in main_rows:
        a, b, w = r["legacy"], r["last_close"], r["worst"]
        L.append(f"| {r['universe']} | {r['method']} | {r['h']} | {a.get('n', 0)}/{b.get('n', 0)} | {f(a, 'mean_excess', '+.2f')}% | "
                 f"{f(b, 'mean_excess', '+.2f')}% | {f(w, 'mean_excess', '+.2f')}% | {f(a, 't_excess', '.2f')} | {f(b, 't_excess', '.2f')} | "
                 f"{f(w, 't_excess', '.2f')} | {b.get('missing_periods', '—')} | {b.get('missing_picks', '—')} | "
                 f"{r['p']:.4f} | {r['p_holm']:.4f} |")
    L += ["", "## 1c. Blokli bootstrap (davrlar bog'liq bo'lishi mumkin; tuzatilgan baholash)", "",
          "| Universe | Usul | Davrlar | Ortiqcha (davr) | 95% oraliq | Lag-1 avtokorr. | p (t, iid) | p (bootstrap) | p bootstrap (Holm) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in main_rows:
        b = r["last_close"]
        L.append(f"| {r['universe']} | {r['method']} | {b.get('n', 0)} | {f(b, 'mean_excess', '+.2f')}% | "
                 f"{f(b, 'bb_lo', '+.2f')}% … {f(b, 'bb_hi', '+.2f')}% | {f(b, 'ac1', '+.2f')} | {r['p']:.4f} | "
                 f"{f(b, 'p_boot', '.4f')} | {r['p_boot_holm']:.4f} |")
    L += ["", "## 1b. Kirish qoidasi: ochilmagan aksiya o'rniga keyingisi (skip) va naqd (cash, tuzatilgan)", "",
          "| Universe | Usul | Ortiqcha skip | Ortiqcha cash | t skip | t cash | Ochilmagan davrlar | Ochilmagan aksiyalar |",
          "|---|---|---|---|---|---|---|---|"]
    for r in main_rows:
        k, b = r["skip"], r["last_close"]
        L.append(f"| {r['universe']} | {r['method']} | {f(k, 'mean_excess', '+.2f')}% | {f(b, 'mean_excess', '+.2f')}% | "
                 f"{f(k, 't_excess', '.2f')} | {f(b, 't_excess', '.2f')} | {b.get('unfilled_periods', '—')} | {b.get('unfilled_picks', '—')} |")
    L += ["", "## 2. Boshlang'ich kunga sezgirlik (15 sessiya, 15 xil boshlanish, tuzatilgan baholash)", "",
          "| Universe | Usul | t min / median / max | Ortiqcha min / median / max | t ≥ 2 bo'lgan boshlanishlar |",
          "|---|---|---|---|---|"]
    for r in phase_rows:
        L.append(f"| {r['universe']} | {r['method']} | {r['t_min']:.2f} / {r['t_med']:.2f} / {r['t_max']:.2f} | "
                 f"{r['ex_min']:+.2f}% / {r['ex_med']:+.2f}% / {r['ex_max']:+.2f}% | {r['n_pass_t2']}/{r['n_phase']} |")
    L += ["", "## Izoh", "",
          "- p — o'rtacha ortiqcha daromad > 0 uchun bir tomonlama p (normal yaqinlashuv, davrlar mustaqil deb olingan).",
          "- Holm — barcha qatorlar bitta oila sifatida; p (Holm) < 0.05 bo'lmasa, natijani 'tasodif emas' deb bo'lmaydi.",
          "- Blokli bootstrap — ketma-ket davrlar bloklari bilan qayta tanlash (blok = ceil(n^(1/3)), 2000 marta, seed 7); oraliq 0 ni o'z ichiga olsa, ustunlik isbotlanmagan.",
          "- 'worst' — chiqish narxi yo'q aksiya −100% deb olingan pastki chegara; haqiqiy natija 'yangi' va 'worst' orasida bo'lishi mumkin.",
          "- Delist bo'lganlarning narxi bepul ma'lumotda umuman yo'q (E0), shuning uchun ular tanlovga ham kirmaydi: bu tuzatma faqat ma'lumotda BOR aksiyalar uchun.",
          "- auto_adjust narxlari: eski narxlar keyingi dividendlar bilan pasaytirilgan; $10 narx va $20M hajm filtri o'tmishda biroz boshqa aksiyalarni tanlashi mumkin (kichik look-ahead, tuzatilmagan)."]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data")
    g.add_argument("--demo", action="store_true")
    ap.add_argument("--membership")
    ap.add_argument("--renames", help="research/ticker_renames.csv: PIT a'zolikni tiker nomi o'zgarishi bilan moslash")
    ap.add_argument("--no-mid", action="store_true", help="texnik15 (sekin) ni o'tkazib yuborish")
    ap.add_argument("--out", default="bias_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pm, sha = (hs.demo_map(), "demo") if a.demo else hs.load_frozen(a.data)
    p = hs.Panel(pm)
    mem_map = {"bugungi ro'yxat": None}
    msha = None
    if a.membership:
        mem, msha = hs.load_membership(a.membership, p.dates, p.tickers)
        mem_map["PIT a'zolar"] = mem
        if a.renames:
            import ticker_map
            rn = ticker_map.load_renames(a.renames)
            mem_map[f"PIT + nom xaritasi ({len(rn)})"] = hs.load_membership(a.membership, p.dates, p.tickers, rn)[0]
    main_rows, phase_rows = run(p, pm, mem_map, with_mid=not a.no_mid)
    text = render(main_rows, phase_rows, sha, msha)
    if a.demo:
        text = "> **DEMO (sun'iy ma'lumot) — xulosa uchun EMAS**\n\n" + text
    open(os.path.join(a.out, "bias_check.md"), "w", encoding="utf-8").write(text)
    print(text)
    return main_rows, phase_rows


if __name__ == "__main__":
    main()
