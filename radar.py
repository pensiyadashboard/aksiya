"""Daily research only. No V5 order or journal permissions."""
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import scanner
import tg_send
from analysis_v5 import halal_status

HORIZONS = (3, 5, 10, 15)
COST = .002
K = 5


def outcome(c, o, h):
    return c.shift(-h) / o.shift(-1) - 1 - COST


def estimate(x, y, t, h):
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
    return pred[:, 0].clip(0, 1), pred[:, 1]


def features(c, v, spy, h):
    def rank(df):
        return df.rank(axis=1, pct=True) * 2 - 1
    vol = c.pct_change(fill_method=None).rolling(20).std()
    mom = rank(c / c.shift(h))
    trend = rank(c / c.shift(60))
    regime = np.broadcast_to(np.clip((spy / spy.shift(20) - 1).to_numpy()[:, None] * 15,
                                      -1, 1), c.shape)
    flow = rank(v / v.rolling(20).mean())
    liquid = ((c >= 5) & ((c*v).rolling(20).median() >= 10e6) & (v > 0))
    return np.stack([mom.where(liquid), trend, rank(vol), flow, rank(c/c.shift(2)),
                     regime, trend*regime, mom*flow, mom*mom], axis=-1)


def run():
    import exchange_calendars as xc
    now = datetime.now(ZoneInfo("America/New_York"))
    cal = xc.get_calendar("XNYS")
    day = pd.Timestamp(now.date()) - pd.Timedelta(days=int(now.hour < 17))
    last = cal.date_to_session(day, direction="previous")
    dates = cal.sessions[cal.sessions <= last][-1200:].tz_localize(None)
    symbols, _ = scanner.load_universe("all900", "all")
    names = sorted(set(symbols) - {"SPY", "QQQ"})
    data = scanner.download_prices_batched(["SPY"] + names, period="5y")
    for df in data.values():
        df.index = df.index.tz_localize(None).normalize()
    if "SPY" not in data or dates[-1] not in data["SPY"].index:
        raise ValueError("SPY yopilish narxi eskirgan")
    spy = data["SPY"].Close.reindex(dates)
    def panel(col):
        return pd.DataFrame({s: data[s][col] for s in names if s in data}, index=dates)
    c, o, v = map(panel, ("Close", "Open", "Volume"))
    c, o = c.where(c > 0), o.where(o > 0)
    n = c.iloc[-1].count()
    if n < max(300, len(names)*.75):
        raise ValueError(f"Qamrov past {n}/{len(names)}")
    title = f"AQSh • {dates[-1]:%Y-%m-%d} • {n}/{len(names)} • SPY 20 kun {spy.iloc[-1]/spy.iloc[-21]-1:+.1%}"
    lines = [title, "Kuzatuv • V5 savdo signali emas. Model bahosi va taxminiy sof o‘zgarish."]
    rows, checks = [], []
    end = len(c)-1
    for h in HORIZONS:
        x = features(c, v, spy, h)
        y = outcome(c, o, h).to_numpy()
        past = []
        for t in range(end-(252//h)*h, end+1, h):
            p, r = estimate(x, y, t, h)
            eligible = np.flatnonzero(np.isfinite(p))
            ids = sorted(eligible, key=lambda i: (p[i], r[i]), reverse=True)[:K]
            if len(ids) < K:
                raise ValueError("Yetarli nomzod yo‘q")
            if t < end:
                # Penalize unavailable exits among selected positions.
                vals = np.nan_to_num(y[t, ids], nan=-1.)
                base = np.nanmean(y[t, eligible])
                past.append([np.mean(vals > 0), vals.mean(), base])
                checks.append([h, dates[t], *past[-1], ",".join(c.columns[ids])])
        win, avg, base = np.mean(past, axis=0)
        lines.append(f"\n{h} kun • {len(past)} davr • TOP 5 yutuq {win:.0%} • o‘rtacha {avg:+.2%} • bozor tanlamasi {base:+.2%}")
        if avg <= max(0, base):
            lines.append("⚠ Tarixiy ustunlik ko‘rinmadi")
        for i in sorted(eligible, key=lambda i: (p[i], r[i]), reverse=True):
            s = c.columns[i]
            rows.append([h, s, c.iloc[-1,i], p[i], r[i]])
            if i in ids:
                lines.append(f"{s}  ${c.iloc[-1,i]:.2f}  {p[i]:.1%}  {r[i]:+.2%}")
    lines.append("\nKeyingi ochilish → muddat oxiridagi yopilish. Xarajat 0.20%. Hozirgi indeks tarkibi, taxminan 1 yil sinov. Ehtimollar kalibrlanmagan. Hisobot sanalari va halollikni alohida tekshiring.")
    pd.DataFrame(rows, columns=["days","ticker","close","estimate","net"]).to_csv("radar.csv", index=False)
    pd.DataFrame(checks, columns=["days","date","win","net","baseline","tickers"]).to_csv("radar-check.csv", index=False)
    report = "\n".join(lines)
    print(report)
    with open("radar.txt", "w") as f:
        f.write(report)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("~~~\n"+report+"\n~~~\n")


def notify():
    import re
    with open("radar.txt") as f:
        msg = f.read()
    msg = re.sub(r"^([A-Z.-]+)  \$", lambda m: m[1]+" ("+halal_status(m[1])+") $", msg, flags=re.M)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chats = scanner.resolve_target_chat_ids()
    if not token or not chats:
        raise ValueError("Telegram sozlanmagan")
    deliveries = [tg_send.send_message(token, chat, msg) for chat in chats]
    if not all(d.ok and d.sent for d in deliveries):
        raise RuntimeError("Telegram yetkazilmadi")


if __name__ == "__main__":
    notify() if "--notify" in sys.argv else run()
