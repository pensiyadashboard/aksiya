"""Daily research only. No V5 order or journal permissions."""
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import scanner
import horizon_rules as hr
import sec_facts
import statements
import us_equities
import tg_send
from analysis_v5 import halal_status

HORIZONS = (3, 5, 10, 15)
COST = .002
K = 5


def outcome(c, o, h):
    return c.shift(-h) / o.shift(-1) - 1 - COST


def estimate(x, y, t, h, explain=False):
    # Fit to matured labels only, sampling disjoint holding intervals.
    idx = np.arange(t-h, max(0, t-756), -h)
    a, b = x[idx].reshape(-1, x.shape[-1]), y[idx].ravel()
    valid = np.isfinite(b) & np.isfinite(a).all(axis=1)
    a, b = a[valid], b[valid]
    if len(b) < 500:
        raise ValueError("Tarix yetishmaydi")
    # Regularized linear probability and net return models.
    design = np.column_stack((np.ones(len(a)), a))
    targets = np.column_stack((b > 0, b.clip(-.25, .25)))
    reg = np.eye(design.shape[1]) * (.025 * len(b))
    reg[0, 0] = 0
    coef = np.linalg.solve(design.T @ design + reg, design.T @ targets)
    pred = np.column_stack((np.ones(len(x[t])), x[t])) @ coef
    if explain:
        return pred[:, 0].clip(0, 1), pred[:, 1], x[t]*coef[1:, 0]
    return pred[:, 0].clip(0, 1), pred[:, 1]


FACTORS = ["muddatdagi narx harakati", "60 kunlik trend", "20 kunlik tebranish",
           "nisbiy hajm", "2 kunlik harakat", "SPY yo‘nalishi",
           "trend va SPY", "narx va hajm", "narx harakatining keskinligi"]


def verdict(avg, base, periods, expected, price, ma, relative, volume):
    if not np.isfinite([avg, base, expected, price, ma, relative, volume]).all():
        return "KUTISH • ma’lumot kam"
    if expected <= 0 or avg <= max(0, base):
        return "KUTISH • sof ustunlik yo‘q"
    if periods < 20:
        return "KUTISH • sinov davri kam"
    if price <= ma or relative <= 0:
        return "KUTISH • trend yoki SPYga nisbatan kuch sust"
    if volume < 1:
        return "KUTISH • hajm past"
    return "KUZATISH • trend, nisbiy kuch va hajm mos"


def features(c, v, spy, h):
    def rank(df):
        return df.rank(axis=1, pct=True) * 2 - 1
    vol = c.pct_change(fill_method=None).rolling(20).std()
    mom = rank(c / c.shift(h))
    trend = rank(c / c.shift(60))
    regime = np.broadcast_to(np.clip((spy / spy.shift(20) - 1).to_numpy()[:, None] * 15,
                                      -1, 1), c.shape)
    flow = rank(v / v.rolling(20).mean())
    liquid = ((c.rolling(61).count() == 61) & (c >= 5) & ((c*v).rolling(20).median() >= 10e6) & (v > 0))
    return np.stack([mom.where(liquid), trend, rank(vol), flow, rank(c/c.shift(2)),
                     regime, trend*regime, mom*flow, mom*mom], axis=-1)


def setups(c, o, v, spy):
    ma = c.rolling(20).mean()
    trend = ma > c.rolling(50).mean()
    flow = v / v.shift().rolling(20).mean()
    rel = (c/c.shift(20)).sub(spy/spy.shift(20), axis=0)
    strong = (rel > 0) & (c > ma)
    up = c > c.shift()
    return {
        "Momentum": strong & trend & (c > c.shift(5)) & (flow >= 1),
        "Yorib chiqish": (c > c.shift().rolling(20).max()) & (flow >= 1.3),
        "Chekinish": trend & strong & up & (c <= 1.03*ma) & (c < c.shift(5)),
        "Burilish": (c.shift() < .95*c.shift(6)) & (c > c.shift().rolling(2).max()) & (flow >= 1.1),
        "Narx sakrashi": (o > 1.02*c.shift()) & (c > o) & (flow >= 1.5),
        "Nisbiy kuch": strong & (rel >= .05) & up & (flow >= 1),
    }


def select(mask, p, r):
    pool = np.flatnonzero(mask & np.isfinite(p) & np.isfinite(r) & (r > 0))
    return sorted(pool, key=lambda i: (p[i], r[i]), reverse=True)[:K]


def near_reports(day, calendar, names):
    """Secondary risk check only. Absence from the calendar never clears a ticker."""
    import requests
    import time
    from datetime import timedelta
    result = {}
    checked = 0
    for days in range(scanner.EARNINGS_WINDOW_DAYS+1):
        d = day+timedelta(days=days)
        if not calendar.is_session(str(d)):
            continue
        try:
            response = requests.get("https://api.nasdaq.com/api/calendar/earnings",
                                    params={"date": str(d)}, timeout=8,
                                    headers={"User-Agent":"AksiyaRadar/1.0 (+https://github.com/pensiyadashboard/aksiya)"})
            response.raise_for_status()
            rows = response.json()["data"]["rows"]
            if isinstance(rows,list):
                for row in rows:
                    symbol = (row.get("symbol") or "").replace(".","-")
                    if symbol in names:
                        result.setdefault(symbol,days)
                checked += 1
            time.sleep(.5)
        except Exception as exc:
            print("Nasdaq calendar unavailable", type(exc).__name__)
            break
    return result, checked


def assess_entry(ticker, df, market, fund, h, day):
    if scanner.SCORING_MODE != "v5" or any(
            t not in market or len(market[t]) < 260 or market[t].index[-1] != day
            for t in ("SPY","QQQ")):
        return {"wait": "Bozor ma’lumoti to‘liq emas"}
    if len(df) < 260 or df.index[-1] != day:
        return {"wait": "V5 uchun narx tarixi yetarli emas"}
    _, size, _ = scanner.assess_market_regime(market)
    ind = scanner.compute_indicators(df)
    spy = market["SPY"]
    tech = scanner.technical_v5(ind, scanner.rolling_rs_vs_spy(ind, spy), scanner.dist_52w_series(ind))
    rs, dist = scanner.compute_relative_strength(df, *scanner.compute_spy_returns(market))
    wr, pf, trades = scanner.quick_backtest(df, spy, max_hold_days=h, commission_pct=COST/2)
    if not all(np.isfinite(z) for z in (tech.iloc[-1], rs, dist, wr, pf, size)):
        return {"wait": "Ko‘rsatkichlar to‘liq emas"}
    row = scanner.build_candidate(ticker, df, round(float(tech.iloc[-1])), rs, dist, ind.iloc[-1],
                                  fund, 10000, .01, size, wr, pf, trades)
    result = {"stats": f"{trades} tarixiy savdo, {wr:.0f}% foydali",
              "fund_coverage": float(row.coverage), "fund_score": float(row.fund_score),
              "research_ready": bool(fund.data_ok and row.coverage >= 75
                    and row.fund_score >= 50 and not scanner.fundamental_filter_v2(fund)
                    and row.news_status == "ok" and row.news_score >= 40
                    and fund.days_to_earnings is not None and not fund.earnings_risk_15d
                    and not ((fund.extra or {}).get("peDerived")
                             and not fund.extra.get("sharesChecked") and row.coverage - 10 < 75)),
              "risk_note": f"20 kunlik EMA ${row.ema20_support:.2f}; RSI {row.rsi14:.1f}",
              "news_note": str(row.catalyst_note or "")[:160]}
    if row.news_status == "ok" and row.news_score < 40:
        return dict(result, reject="Salbiy yangilik belgisi")
    if fund.earnings_risk_15d:
        return dict(result, reject="Kompaniya hisoboti yaqin")
    if not fund.data_ok or row.coverage < 75:
        return dict(result, wait=f"Moliyaviy ma’lumot {row.coverage:.0f}% (kamida 75% kerak)")
    if (fund.extra or {}).get("peDerived") and not fund.extra.get("sharesChecked") and row.coverage - 10 < 75:
        return dict(result, wait="P/E uchun so‘nggi aksiya soni tasdiqlanmadi")
    if fund.days_to_earnings is None:
        return dict(result, wait="Keyingi hisobot sanasi noma’lum")
    if row.signal != "KUCHLI KIRISH":
        return dict(result, wait=row.decision_reason or "V5 tasdiqlamadi")
    if row.news_status != "ok" or not fund.data_ok or fund.days_to_earnings is None:
        return dict(result, wait="Yangilik yoki hisobot sanasi tasdiqlanmadi")
    if not (row.shares > 0 and 0 < row.stop_loss < row.entry_price < row.take_profit
            and np.isfinite(row.take_profit)):
        return dict(result, reject="Risk chegarasi mos emas")
    return dict(result, plan=f"Kirish ${row.entry_price:.2f} · Stop ${row.stop_loss:.2f} · Maqsad ${row.take_profit:.2f}")


def decision(item):
    if item.get("reject"):
        return 2, "🔴 KIRMASLIK", item["reject"]
    if item.get("wait") or not item.get("plan"):
        return 1, "🟡 KUTISH", item.get("wait", "Tasdiq yetishmaydi").split(";")[0]
    if halal_status(item["symbol"]) != "Tasdiqlangan":
        return 1, "🟡 KUTISH", "Halollik tasdiqlanmagan"
    return 0, "🟢 KIRISH · virtual", item["plan"]


def run():
    import exchange_calendars as xc
    now = datetime.now(ZoneInfo("America/New_York"))
    cal = xc.get_calendar("XNYS")
    day = pd.Timestamp(now.date()) - pd.Timedelta(days=int(now.hour < 17))
    last = cal.date_to_session(day, direction="previous")
    dates = cal.sessions[cal.sessions <= last][-1200:].tz_localize(None)
    companies = {}
    exchanges = us_equities.directory(companies)
    names = sorted(exchanges)
    data = scanner.download_prices_batched(["SPY", "QQQ"] + names, period="5y", min_rows=1)
    missed = sorted(set(names) - data.keys())
    if 0 < len(missed) <= len(names)*.25:
        data.update(scanner.download_prices_batched(missed, period="5y", min_rows=1, attempts=1))
    for df in data.values():
        df.index = df.index.tz_localize(None).normalize()
    if "SPY" not in data or dates[-1] not in data["SPY"].index:
        raise ValueError("SPY yopilish narxi eskirgan")
    spy = data["SPY"].Close.reindex(dates)
    def panel(col):
        return pd.DataFrame({s: data[s][col] for s in names if s in data}, index=dates)
    c, o, v = map(panel, ("Close", "Open", "Volume"))
    c, o = c.where(c > 0), o.where(o > 0)
    coverage = us_equities.audit(names, exchanges, c, v)
    print(coverage, flush=True)
    n = c.iloc[-1].count()
    if n < max(300, len(names)*.75):
        raise ValueError(f"Qamrov past {n}/{len(names)}")
    title = f"AQSh • {dates[-1]:%Y-%m-%d} • {n}/{len(names)} • SPY 20 kun {spy.iloc[-1]/spy.iloc[-21]-1:+.1%}"
    lines = [title, "Kuzatuv • V5 savdo signali emas. Yangiliklar, hisobot sanasi va halollik tekshirilsin."]
    rows, checks, details = [], [], []
    ma = c.tail(20).mean()
    relative = c.iloc[-1]/c.iloc[-21] - spy.iloc[-1]/spy.iloc[-21]
    flow = v.iloc[-1]/v.iloc[-21:-1].mean()
    floor = panel("Low").tail(5).min()
    lines.append("Har qatorda yopilish narxi va modelning taxminiy sof natijasi.")
    lines.append("Sinov TOP 5 uchun. KUTISH/KUZATISH qo‘shimcha filtr, alohida sinalmagan.")
    brief = {}
    finalists = set()
    end = len(c)-1
    masks = {k: a.to_numpy() for k,a in setups(c,o,v,spy).items()}
    audit, summary, extra = [], [], []
    paired = []
    comparison = ["", "MUDDAT SINOVI • avvalgi → yangi",
                  "V5 dan oldingi birinchi nomzod. Ikkala usul uchun bir xil sanalar, keyingi ochilishdan muddat oxirigacha, xarajat 0.20%.",
                  "Faqat o‘sha kuni mavjud narx va hajm. Joriy birja ro‘yxati ishlatilgan. Fundamental filtrlar va stoplar bu sinovga kirmaydi."]
    for h in HORIZONS:
        history = {k: [] for k in masks}
        x = features(c, v, spy, h)
        y = outcome(c, o, h).to_numpy()
        past = []
        span = 504//h
        warm = {k: [] for k in masks}
        pairs = []
        for t in range(end-2*span*h, end+1, h):
            p, r = estimate(x, y, t, h)
            eligible = np.flatnonzero(np.isfinite(p))
            benchmark = np.nan_to_num(y[t, eligible], nan=-1.).mean() if t < end else None
            choices = {}
            pool = {}
            first = end-span*h
            for key, mask in masks.items():
                picks = select(mask[t], p, r)
                if t == end:
                    choices[key] = picks
                elif picks:
                    if t>=first and hr.valid([row for when,row in warm[key] if t-span*h<=when<t]):
                        for i in picks:
                            pool.setdefault(i, None)
                    net = np.nan_to_num(y[t, picks], nan=-1.)
                    warm[key].append((t,(net.mean(),benchmark,(net>0).mean())))
                    if t < first:
                        continue
                    history[key].append((net.mean(), benchmark, (net > 0).mean()))
                    audit.append([dates[t], h, key, ",".join(c.columns[picks]), *history[key][-1]])
            if t < first:
                continue
            if pool and t < end:
                a, b = [hr.rank(pool,p,r,x[t],h,trial)[0] for trial in (False,True)]
                values = np.nan_to_num(y[t,[a,b]],nan=-1.)
                pairs.append(values)
                paired.append([dates[t],h,c.columns[a],c.columns[b],*values])
            ids = sorted(eligible, key=lambda i: (p[i], r[i]), reverse=True)[:K]
            if len(ids) < K:
                raise ValueError("Yetarli nomzod yo‘q")
            if t < end:
                # Penalize unavailable exits among selected positions.
                vals = np.nan_to_num(y[t, ids], nan=-1.)
                base = benchmark
                past.append([np.mean(vals > 0), vals.mean(), base])
                checks.append([h, dates[t], *past[-1], ",".join(c.columns[ids])])
        use_trial, verdict_text = hr.compare(pairs)
        comparison.append(f"{h} kun • {hr.RULES[h]} • {verdict_text}")
        qualified = {}
        extra.append(f"\n{h} kun • strategiyalar bo‘yicha tarixiy sinov")
        for key, picks in choices.items():
            sample = history[key]
            if not sample:
                extra.append(key+" • tarix yetarli emas")
                continue
            ret, ref, hit = np.mean(sample, axis=0)
            worst_set = min(a[0] for a in sample)
            enough = len(sample) >= 20 and ret > max(0, ref)
            extra.append(f"{key} • {len(sample)} davr • sof {ret:+.2%} • tanlama {ref:+.2%} • foydali {hit:.0%} • eng yomon {worst_set:+.2%}")
            extra.append("  "+(", ".join(c.columns[picks]) or "Bugun mos kelmadi")+
                         (" • kuzatuv mezonidan o‘tdi" if enough and picks else " • kutish"))
            if enough:
                for i in picks:
                    qualified.setdefault(i, []).append(key)
        summary.append(f"\n{h} kun • {len(eligible)} ta baholandi • {len(qualified)} ta kuzatuvda")
        if not qualified:
            summary.append("KUTISH")
        brief[h] = []
        for pos, i in enumerate(hr.rank(qualified,p,r,x[end],h,use_trial)):
            finalists.add(c.columns[i])
            symbol = c.columns[i]
            close = c.iloc[-1,i]
            reason = {
                "Burilish": f"5 kunda {1-c.iloc[-2,i]/c.iloc[-7,i]:.1%} tushgach, oxirgi sessiyada {close/c.iloc[-2,i]-1:.1%} ko‘tarildi.",
                "Nisbiy kuch": f"20 kunda aksiyaning o‘zgarishi {close/c.iloc[-21,i]-1:+.1%}, bozor (SPY) {spy.iloc[-1]/spy.iloc[-21]-1:+.1%}.",
                "Chekinish": f"Narx 5 kunda {1-close/c.iloc[-6,i]:.1%} pasaydi, ammo 20 kunlik o‘rtachadan yuqori.",
                "Momentum": f"5 kunda {close/c.iloc[-6,i]-1:.1%} o‘sdi. Savdo hajmi o‘rtachadan kam emas.",
                "Yorib chiqish": f"20 kunlik eng yuqori yopilish narxidan oshdi. Hajm odatdagining {flow[symbol]:.1f} baravari.",
                "Narx sakrashi": f"Savdo {o.iloc[-1,i]/c.iloc[-2,i]-1:.1%} yuqori narxda boshlandi va o‘sish davom etdi.",
            }[qualified[i][0]]
            brief[h].append(dict(symbol=symbol, name=companies.get(symbol, ""),
                                 close=float(close), why=reason,
                                 expected_net=float(r[i]),
                                 setup_names=list(qualified[i])))
            if pos < 3:
                summary.append(f"{c.columns[i]}  ${c.iloc[-1,i]:.2f}  "+", ".join(qualified[i]))
        win, avg, base = np.mean(past, axis=0)
        _, _, contributions = estimate(x, y, end, h, explain=True)
        worst = min(a[1] for a in past)
        lines.append(f"\n{h} kun • {len(past)} davr • TOP 5 yutuq {win:.0%} • o‘rtacha {avg:+.2%} • bozor tanlamasi {base:+.2%}")
        lines.append(f"Eng yomon TOP 5 davri {worst:+.2%}")
        if avg <= max(0, base):
            lines.append("⚠ Tarixiy ustunlik ko‘rinmadi")
        for i in sorted(eligible, key=lambda i: (p[i], r[i]), reverse=True):
            s = c.columns[i]
            rows.append([h, s, c.iloc[-1,i], p[i], r[i]])
            if i in ids:
                price = c.iloc[-1,i]
                status = verdict(avg, base, len(past), r[i], price, ma[s], relative[s], flow[s])
                lines.append(f"{s}  ${price:.2f}  {r[i]:+.2%}  {status.split(' •')[0]}")
                parts = contributions[i]
                drivers = [FACTORS[j] for j in np.argsort(-parts) if parts[j] > 0 and j != 5][:2]
                details.extend([f"\n{s} • {h} kun • {status}",
                    "Modelga ijobiy ta’sir: " + (", ".join(drivers) or "aniqlanmadi"),
                    f"20 kun: {price/c[s].iloc[-21]-1:+.1%} | SPYdan farqi {100*relative[s]:+.1f} foiz bandi",
                    f"20 kunlik o‘rtacha narx ${ma[s]:.2f} | hajm odatdagidan {flow[s]:.2f}x",
                    f"5 kunlik minimum ${floor[s]:.2f} ostida yopilsa, qayta baholash kerak."])
    lines.append("\nKeyingi ochilish → muddat oxiridagi yopilish. Xarajat 0.20%. Hozirgi listing tarkibi, taxminan 2 yil sinov. Tanlovda omon qolgan kompaniyalar ta’siri bor.")
    pd.DataFrame(rows, columns=["days","ticker","close","estimate","net"]).to_csv("radar.csv", index=False)
    pd.DataFrame(checks, columns=["days","date","win","net","baseline","tickers"]).to_csv("radar-check.csv", index=False)
    pd.DataFrame(paired, columns=["date","days","old","new","old_net","new_net"]).to_csv("radar-paired.csv", index=False)
    pd.DataFrame(audit, columns=["date","days","strategy","tickers","net","baseline","win"]).to_csv("radar-strategy.csv", index=False)
    report = "\n".join([title, "STRATEGIYALAR • KUZATUV • xarid signali emas",
        "Kamida 20 faol davr, o‘rtacha sof natija musbat va tanlamadan yuqori. Har muddatda 3 tagacha nom.",
        *summary, "\nNarx sakrashi yangilik tasdig‘i emas. Hisobot sanasi, yangiliklar va halollikni tekshiring.",
        "Sinov: 2 yil, xarajat 0.20%, joriy listing tarkibi."])
    near, checked = near_reports(now.date(), cal, finalists)
    context = [f"Nasdaq • hisobot taqvimi tekshirilgan sessiyalar: {checked}"]
    funds = {}
    market = {t: data[t].loc[:dates[-1]] for t in ("SPY", "QQQ") if t in data}
    for ticker in sorted(finalists):
        try:
            fund = scanner.fetch_fundamental(ticker)
            _, before = scanner.fundamental_v5(fund)
            source = "Yahoo"
            if before < 75:
                try:
                    source = sec_facts.supplement(fund, ticker, float(c[ticker].iloc[-1]), dates[-1].date())
                except Exception as exc:
                    source = "SEC olinmadi ("+type(exc).__name__+")"
                    print(ticker, source, str(exc)[:90])
            if scanner.fundamental_v5(fund)[1] < 75 or fund.days_to_earnings is None:
                try:
                    note = statements.fill(fund, ticker, scanner.EARNINGS_WINDOW_DAYS, float(c[ticker].iloc[-1]))
                    source += " · " + note
                except Exception as exc:
                    source += " · choraklar olinmadi"
                    print("Statement check", ticker, type(exc).__name__)
            if ticker in near:
                fund.earnings_risk_15d = True
                fund.days_to_earnings = min(near[ticker], fund.days_to_earnings if fund.days_to_earnings is not None else 999)
                source += " · Nasdaq sanasi taxminiy"
            funds[ticker] = fund
            score, cover = scanner.fundamental_v5(fund)
            _, note, status = scanner.news_context(ticker)
            earnings = fund.days_to_earnings
            label = f"{score:.0f}/100 (qamrov {cover:.0f}%)" if cover > 0 else "ma’lumot olinmadi"
            context.append(f"{ticker} • {source} • {before}% → fundamental {label} • hisobotgacha (taxmin) {str(earnings)+' kun' if earnings is not None else 'noma’lum'} • {note if status != 'error' else 'yangilik noma’lum'}")
        except Exception as exc:
            context.append(f"{ticker} • qo‘shimcha tekshiruv bajarilmadi ({type(exc).__name__})")
    checks_v5 = ["", "V5 • virtual savdo tekshiruvi, shariat holati Telegramda alohida tekshiriladi"]
    for h, items in brief.items():
        for item in items:
            ticker = item["symbol"]
            try:
                item.update(assess_entry(ticker, data[ticker].loc[:dates[-1]], market, funds[ticker], h, dates[-1]))
            except Exception as exc:
                print("V5 check", ticker, type(exc).__name__, str(exc)[:100])
                item["wait"] = "V5 tekshiruvi tugamadi"
            why = item.get("reject") or item.get("wait") or item.get("plan")
            state = "KIRMASLIK" if item.get("reject") else ("KUTISH" if item.get("wait") else "V5 sharti o‘tdi")
            checks_v5.append(f"{h} kun · {ticker} · {state} · {why} · {item.get('stats', '')}")
    # 60-session model is separate research, never a V5 entry plan.
    # A 21-day earnings check is not a 60-session risk clearance.
    from conditional_forecast import forecasts
    long_items = []
    if "SPY" in market:
        seen = set()
        for items in brief.values():
            for item in items:
                ticker = item["symbol"]
                if ticker in seen or not item.get("research_ready") or item.get("reject"):
                    continue
                seen.add(ticker)
                estimate60 = forecasts(data[ticker], market["SPY"], str(dates[-1].date())).get(60)
                if estimate60 and np.isfinite(estimate60["estimate"]):
                    long_items.append({k: item[k] for k in ("symbol", "name", "close", "fund_coverage", "fund_score", "research_ready")}
                                      | {"long_model": estimate60, "wait": "60 sessiya uchun alohida savdo tasdig‘i yo‘q"})
    long_items.sort(key=lambda item: (item["long_model"]["better_baseline"], item["long_model"]["estimate"]), reverse=True)
    brief[60] = long_items
    checks_v5.append("60 sessiya: faqat moliyaviy tekshiruvdan o‘tgan qisqa/o‘rta muddatli nomzodlarda analog model; butun bozor bo‘yicha alohida reyting emas.")
    report += "\n" + "\n".join(comparison + checks_v5)
    full = "\n".join(["\nQAMROV • birinchi mos sabab", coverage,
                       "Nasdaq Trader • oddiy aksiyalar nomi bo‘yicha saralandi. OTC, ETF va imtiyozli aksiyalar kiritilmagan.",
                       "\nV5 tekshiruvi • tushum turi va P/E hisoblash usuli ko‘rsatilgan", *context, *extra, "\nHar strategiya bo‘yicha 5 tagacha nom. Faqat faol davrlar. Strategiyalar natijasi yakuniy uchlikka tegishli emas.",
                       "\nAVVALGI MODEL • alohida taqqoslash", *lines])
    with open("telegram.txt", "w") as f:
        import json
        json.dump({"date": dates[-1].strftime("%d.%m.%Y"), "picks": brief}, f)
    report += "\n"+full+"\n\nNIMA UCHUN TANLANDI?\n" + "\n".join(details)
    print(report)
    with open("radar.txt", "w") as f:
        f.write(report)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("~~~\n"+report+"\n~~~\n")


def digest(date, picks):
    from html import escape
    lines = [f"🇺🇸 <b>AQSh aksiyalari · {escape(date)}</b>",
             "Virtual savdo va tadqiqot · savdo sessiyalari"]
    for h in (*HORIZONS, 60):
        lines.append("")
        raw_items = picks.get(str(h), picks.get(h, []))
        items = [x for x in raw_items if isinstance(x, dict) and x.get("symbol")]
        # At notify time the verified external halal data is available.
        statuses = {x["symbol"]: halal_status(x["symbol"]) for x in items}
        verified = [x for x in items if statuses[x["symbol"]] == "Tasdiqlangan"]
        eligible = [x for x in verified if not x.get("reject") and
                    (x.get("research_ready") or (h != 60 and decision(x)[0] == 0))]
        entries = [x for x in eligible if h != 60 and decision(x)[0] == 0]
        # Never fill a quota with an incomplete or unverified candidate.
        # Preserve pre-existing model order within the passing tier.
        chosen = (entries or eligible)
        if not chosen:
            incomplete = sum(not x.get("research_ready") for x in items)
            unknown = sum(statuses[x["symbol"]] not in ("Tasdiqlangan", "Mos emas") for x in items)
            lines.append(f"<b>{h} kun</b> · Mos nomzod yo‘q")
            lines.append(f"Tekshirildi {len(items)} · moliyaviy/risk dalili yetarli emas {incomplete} · halolligi noma’lum {unknown}")
            continue
        item = chosen[0]
        symbol = item["symbol"]
        price = f" · ${item['close']:.2f}" if "close" in item else ""
        lines.append(f"<b>{h} kun · {escape(symbol)}{price}</b>")
        name = item.get("name", "")
        if name:
            lines.append(escape(name))
        if h == 60:
            model = item.get("long_model") or {}
            if model:
                lines.append(f"Tajriba bahosi {model['estimate']:+.1f}% · analoglar {model['low']:+.1f}%…{model['high']:+.1f}%")
                lines.append(f"Sinov {model['eval_n']} davr · " + ("ichki xato bazadan kichik" if model["better_baseline"] else "ustunlik tasdiqlanmagan"))
            lines.append("Faqat tadqiqot · 60 kunlik savdo rejasi tasdiqlanmagan")
        else:
            _, label, cause = decision(item)
            lines.append(f"<b>{label}</b> · {escape(cause)}")
            if "expected_net" in item and np.isfinite(item["expected_net"]):
                lines.append(f"Model sof bahosi {item['expected_net']:+.2%} · tajribaviy, kafolat emas")
            if item.get("why"):
                lines.append(escape(item["why"]))
            if item.get("risk_note"):
                lines.append(escape(item["risk_note"]))
        if "fund_coverage" in item:
            lines.append(f"Fundamental {item['fund_score']:.0f}/100 · qamrov {item['fund_coverage']:.0f}%")
        lines.append("Shariat: tashqi tekshiruv tasdiqlangan")
    return "\n".join(lines)


def notify():
    import json
    with open("telegram.txt") as f:
        raw = f.read()
    if raw.lstrip().startswith("{"):
        msg = digest(**json.loads(raw))
    else:
        msg = "📊 <b>AQSh aksiyalari</b>\nHisobotni quyidagi tugma orqali oching."
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chats = scanner.resolve_target_chat_ids()
    if not token or not chats:
        raise ValueError("Telegram sozlanmagan")
    deliveries = [tg_send.send_message(token, chat, msg, reply_markup={"inline_keyboard": [[{
        "text": "📊 To‘liq tahlil", "url": "https://github.com/pensiyadashboard/aksiya/blob/radar-latest/RADAR.md"}]]}) for chat in dict.fromkeys(chats)]
    if not all(d.ok and d.sent for d in deliveries):
        raise RuntimeError("Telegram yetkazilmadi")


if __name__ == "__main__":
    notify() if "--notify" in sys.argv else run()
