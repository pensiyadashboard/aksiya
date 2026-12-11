"""Skaner diagnostikasi: oxirgi skan qaysi bosqichda nechta aksiyani tashladi va nima uchun.

Faqat o'qiydi: Telegram'ga yubormaydi (token berilmaydi), paper jurnal/holatga tegmaydi, order yaratmaydi.
Mantiq scanner.run_pipeline (v5) bilan aynan bir xil funksiyalarni chaqiradi; PAPER qoidalari o'zgartirilmaydi.
Natija (tiker tafsilotlari) ommaviy logga yozilmaydi: JSON fayl sifatida chiqariladi, workflow uni shifrlaydi.

    python diag_funnel.py --out diag_out
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

import engine
import scanner as s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="diag_out")
    ap.add_argument("--universe", default="all")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    assert s.SCORING_MODE == "v5", "diagnostika v5 uchun"
    capital, risk_pct, top_n = 10_000.0, 0.015, 10

    tickers, sec_key = s.load_universe(a.universe, "all")
    status = dict(s.UNIVERSE_STATUS)
    expected = len(tickers)
    pm = s.download_prices_batched(sorted(set(tickers) | {"SPY", "QQQ"}), period="5y")
    downloaded = sum(1 for t in pm if t not in ("SPY", "QQQ"))
    from zoneinfo import ZoneInfo
    ny = datetime.now(ZoneInfo("America/New_York"))
    pm = {t: d[d.index.date < ny.date()] if ny.hour < 17 else d for t, d in pm.items()}
    short_hist = [t for t, d in pm.items() if len(d) < 260]
    stale = [t for t, d in pm.items() if len(d) >= 260 and not s.data_fresh(d.index[-1])]
    pm = {t: d for t, d in pm.items() if len(d) >= 260 and s.data_fresh(d.index[-1])}
    market_code, size_mult, market_line = s.assess_market_regime(pm)
    if not {"SPY", "QQQ"}.issubset(pm):
        size_mult = 0.0
    spy20, spy60 = s.compute_spy_returns(pm)
    stock_count = sum(1 for t in pm if t not in ("SPY", "QQQ"))

    funnel = Counter()
    tech_scores = []
    tech = []
    for t, df in pm.items():
        if t in ("SPY", "QQQ"):
            continue
        ind = s.compute_indicators(df)
        last = ind.iloc[-1]
        close = float(last["Close"])
        vol_ma = float(last["VolMA20"]) if pd.notna(last["VolMA20"]) else 0.0
        atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
        dollar_ma = float((ind["Close"].astype(float) * ind["Volume"].astype(float)).rolling(20, min_periods=20).mean().iloc[-1])
        if not engine.is_liquid(close, vol_ma, dollar_ma, s.engine_cfg()) or atr <= 0:
            funnel["1_likvidlik_yoki_ATR"] += 1
            continue
        rs, dist = s.compute_relative_strength(df, spy20, spy60)
        if dist < -25.0:
            funnel["2_52h_maksimumdan_25pct_past"] += 1
            continue
        ts = int(round(float(s.technical_v5(ind, s.rolling_rs_vs_spy(ind, pm.get("SPY")), s.dist_52w_series(ind)).iloc[-1])))
        tech_scores.append(ts)
        if ts < 65:
            funnel["3_texnik_ball_65_dan_past"] += 1
            continue
        tech.append((t, df, ts, rs, dist, last))
    tech.sort(key=lambda x: (x[2], x[3], float(x[5]["RelVol"]) if pd.notna(x[5]["RelVol"]) else 0.0), reverse=True)
    shortlist = tech[:50]
    funnel["4_texnik_otdi_lekin_top50_dan_tashqari"] = max(0, len(tech) - 50)

    evaluated = []
    for t, df, ts, rs, dist, last in shortlist:
        wr, pf, cnt = s.quick_backtest(df, pm.get("SPY"))
        fund = s.fetch_fundamental(t)
        evaluated.append(s.build_candidate(t, df, ts, rs, dist, last, fund, capital, risk_pct, size_mult, wr, pf, cnt))
    top = s.select_diversified_top(evaluated, top_n=top_n, max_per_sector=2, sector_filter="all",
                                   bear_market=market_code == "PASAYISHDA")
    reasons = Counter(r for c in evaluated for r in (c.decision_reason or "").split("; ") if c.signal != "KUCHLI KIRISH" and r)
    n_reasons = Counter(len([r for r in (c.decision_reason or "").split("; ") if r]) for c in evaluated if c.signal != "KUCHLI KIRISH")
    strong = [c for c in evaluated if c.signal == "KUCHLI KIRISH"]

    import watchlist
    ok_univ = watchlist.verified_source_coverage(status, expected, stock_count)
    ranked = watchlist.rank_watchlist(evaluated, top_n=10, market_data_ok={"SPY", "QQQ"}.issubset(pm) and size_mult > 0,
                                      universe_complete=ok_univ)
    from evidence_quality import assess_evidence
    tiers = Counter(assess_evidence(c, scoring_mode="v5").tier for c in evaluated)

    def row(c):
        q = assess_evidence(c, scoring_mode="v5")
        return {k: getattr(c, k, None) for k in (
            "ticker", "sector", "close", "price_date", "total_score", "tech_score", "fund_score", "history_score",
            "news_score", "market_score", "rs_vs_spy_pct", "dist_52w_high_pct", "rsi14", "rel_volume", "pe_ratio",
            "rev_growth_pct", "debt_to_equity", "roe_pct", "coverage", "fund_ok", "earnings_15d", "earnings_known",
            "news_status", "catalyst_note", "bt_win_rate", "bt_profit_factor", "bt_trades", "entry_price", "stop_loss",
            "take_profit", "rr_ratio", "signal", "decision_reason")} | {"quality_tier": q.tier, "quality_reasons": list(q.reasons)}

    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.popen("git rev-parse HEAD").read().strip(),
        "universe_status": status, "expected": expected, "downloaded": downloaded,
        "short_history_lt260": len(short_hist), "stale": len(stale), "short_history_list": short_hist, "stale_list": stale,
        "priced_fresh": stock_count, "market": {"code": market_code, "size_mult": size_mult, "spy20": spy20, "spy60": spy60,
                                                "line": scanner_plain(market_line)},
        "funnel": dict(sorted(funnel.items())), "tech_pass": len(tech), "shortlist": len(shortlist), "evaluated": len(evaluated),
        "tech_score_quantiles": pd.Series(tech_scores).describe().round(1).to_dict() if tech_scores else {},
        "strong_signals": [c.ticker for c in strong], "selected_top": [c.ticker for c in top],
        "bear_max_picks": s.BEAR_MARKET_MAX_PICKS, "rejection_reasons": dict(reasons.most_common()),
        "n_reasons_per_rejected": dict(sorted(n_reasons.items())), "quality_tiers": dict(tiers),
        "watchlist_universe_ok": ok_univ, "watchlist": [row(c) for c in ranked],
        "evaluated_all": [row(c) for c in sorted(evaluated, key=lambda c: c.total_score, reverse=True)],
    }
    with open(os.path.join(a.out, "diag.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print(f"diagnostika tayyor: kutilgan {expected}, narxli {stock_count}, texnik {len(tech)}, baholandi {len(evaluated)}, "
          f"kuchli {len(strong)}, kuzatuv {len(ranked)} (tafsilotlar shifrlangan faylda)")


def scanner_plain(x):
    return s.html_to_plain(x) if hasattr(s, "html_to_plain") else str(x)


if __name__ == "__main__":
    main()
