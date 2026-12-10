#!/usr/bin/env python3
"""
S&P 500 + NASDAQ-100 10-15 Kunlik Swing-Treyding Skrineri (GitHub Actions -> Telegram)
======================================================================================
1. S&P 500 va NASDAQ-100 aksiyalari ro'yxatini yuklaydi (500+ likvid aksiya).
2. 1-bosqich (Tezkor texnik skrinning): EMA(20), EMA(50), SMA(200), RSI(14), ATR(14),
   likvidlik (>= 1M dona/kun, narx >= $10) bo'yicha barcha aksiyalarni baholaydi.
3. 2-bosqich (Chuqur fundamental + 15 kunlik Earnings filtri): Eng yaxshi 25 ta texnik
   nomzod uchun P/E, daromad o'sishi, Qarz/Kapital, ROE va yaqin 15 kunlik earnings
   sanasini tekshiradi.
4. 3-bosqich (Backtesting): Yakuniy TOP 10 nomzod uchun 10-15 kunlik tarixiy Win-Rate
   va Profit Factor ni hisoblaydi.
5. Natijani chiroyli o'zbekcha hisobot + CSV fayl sifatida Telegram ga yuboradi.
"""

from __future__ import annotations

import argparse
import html
import io
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# Wikipedia ishlamay qolsa zaxira sifatida eng likvid 80 ta S&P 500 / NASDAQ-100 aksiyasi
FALLBACK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "LLY", "JPM",
    "V", "MA", "UNH", "XOM", "COST", "HD", "PG", "JNJ", "ABBV", "NFLX",
    "CRM", "AMD", "ORCL", "ADBE", "PEP", "KO", "TMO", "MRK", "WMT", "BAC",
    "ACN", "CSCO", "LIN", "MCD", "ABT", "DIS", "QCOM", "INTU", "TXN", "AMGN",
    "CAT", "GE", "ISRG", "NOW", "IBM", "UBER", "GS", "SPGI", "BKNG", "BLK",
    "RTX", "LOW", "AXP", "SYK", "PGR", "HON", "TJX", "AMAT", "LRCX", "KLAC",
    "PANW", "SNPS", "CDNS", "CRWD", "MU", "ADI", "REGN", "VRTX", "GILD", "MDLZ",
    "ADP", "SBUX", "DE", "PLD", "CB", "MMC", "CI", "SO", "DUK", "NEE",
]

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
}


@dataclass
class FundamentalMetrics:
    pe_ratio: Optional[float] = None
    revenue_growth_pct: Optional[float] = None
    debt_to_equity: Optional[float] = None
    roe_pct: Optional[float] = None
    days_to_earnings: Optional[int] = None
    earnings_risk_15d: bool = False


@dataclass
class CandidateResult:
    ticker: str
    close: float
    tech_score: int
    fund_score: int
    total_score: int
    signal: str
    pe_ratio: Optional[float]
    rev_growth_pct: Optional[float]
    debt_to_equity: Optional[float]
    roe_pct: Optional[float]
    earnings_15d: str
    rsi14: float
    rel_volume: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    shares: int
    position_value: float
    bt_win_rate: float = 0.0
    bt_profit_factor: float = 0.0
    bt_trades: int = 0


def load_universe(universe: str = "all") -> List[str]:
    """Wikipedia'dan S&P 500 va/yoki NASDAQ-100 tikerlarini yuklaydi (pandas 3.x mos)."""
    tickers: set[str] = set()
    try:
        if universe in ("all", "sp500"):
            resp = requests.get(
                "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                headers=HTTP_HEADERS,
                timeout=15,
            )
            resp.raise_for_status()
            tables = pd.read_html(io.StringIO(resp.text))
            for tbl in tables:
                if "Symbol" in tbl.columns and len(tbl) >= 400:
                    for sym in tbl["Symbol"].dropna().astype(str):
                        tickers.add(sym.strip().replace(".", "-"))
                    break
    except Exception as e:
        print(f"S&P 500 ro'yxatini yuklashda ogohlantirish: {type(e).__name__}: {str(e)[:200]}")

    try:
        if universe in ("all", "nasdaq100"):
            resp = requests.get(
                "https://en.wikipedia.org/wiki/Nasdaq-100",
                headers=HTTP_HEADERS,
                timeout=15,
            )
            resp.raise_for_status()
            tables = pd.read_html(io.StringIO(resp.text))
            for tbl in tables:
                for col in ("Ticker", "Symbol"):
                    if col in tbl.columns and len(tbl) >= 90:
                        for sym in tbl[col].dropna().astype(str):
                            tickers.add(sym.strip().replace(".", "-"))
                        break
    except Exception as e:
        print(f"NASDAQ-100 ro'yxatini yuklashda ogohlantirish: {type(e).__name__}: {str(e)[:200]}")

    if not tickers:
        print("Zaxira ro'yxatdan foydalanilmoqda (80 ta yirik aksiya).")
        return list(FALLBACK_TICKERS)

    return sorted(tickers)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    close = data["Close"].astype(float)
    high = data["High"].astype(float)
    low = data["Low"].astype(float)
    vol = data["Volume"].astype(float)

    data["EMA20"] = close.ewm(span=20, adjust=False).mean()
    data["EMA50"] = close.ewm(span=50, adjust=False).mean()
    data["SMA200"] = close.rolling(window=200, min_periods=200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["RSI14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    data["VolMA20"] = vol.rolling(window=20, min_periods=20).mean()
    data["RelVol"] = vol / data["VolMA20"].replace(0, np.nan)
    return data


def score_technical(row: pd.Series) -> int:
    score = 0
    close = float(row["Close"])
    open_p = float(row["Open"])
    ema20 = float(row["EMA20"])
    ema50 = float(row["EMA50"])
    sma200 = float(row["SMA200"]) if pd.notna(row["SMA200"]) else np.nan
    rsi = float(row["RSI14"])
    rel_vol = float(row["RelVol"]) if pd.notna(row["RelVol"]) else 1.0

    if pd.notna(sma200) and close > sma200 and ema20 > ema50:
        score += 35
    elif ema20 > ema50:
        score += 15

    dist_ema20 = (close - ema20) / ema20 if ema20 > 0 else 1.0
    if -0.02 <= dist_ema20 <= 0.04:
        score += 25
    elif 0.04 < dist_ema20 <= 0.07:
        score += 10

    if 40.0 <= rsi <= 58.0:
        score += 20
    elif 58.0 < rsi <= 65.0:
        score += 10

    if close > open_p and rel_vol >= 1.1:
        score += 20
    elif close > open_p:
        score += 10
    return score


def score_fundamentals(fund: FundamentalMetrics) -> Tuple[int, bool]:
    has_any = any(
        x is not None
        for x in (fund.pe_ratio, fund.revenue_growth_pct, fund.debt_to_equity, fund.roe_pct)
    )
    if not has_any:
        return 0, False

    score = 0
    if fund.pe_ratio is not None and fund.pe_ratio > 0:
        if fund.pe_ratio <= 25:
            score += 25
        elif fund.pe_ratio <= 40:
            score += 15
        elif fund.pe_ratio <= 60:
            score += 5

    if fund.revenue_growth_pct is not None:
        if fund.revenue_growth_pct >= 15.0:
            score += 25
        elif fund.revenue_growth_pct >= 5.0:
            score += 15
        elif fund.revenue_growth_pct > 0.0:
            score += 5

    if fund.debt_to_equity is not None and fund.debt_to_equity >= 0:
        if fund.debt_to_equity <= 0.8:
            score += 25
        elif fund.debt_to_equity <= 1.5:
            score += 15
        elif fund.debt_to_equity <= 2.5:
            score += 5

    if fund.roe_pct is not None:
        if fund.roe_pct >= 15.0:
            score += 25
        elif fund.roe_pct >= 8.0:
            score += 15
        elif fund.roe_pct > 0.0:
            score += 5
    return score, True


def quick_backtest(df: pd.DataFrame, max_hold_days: int = 15) -> Tuple[float, float, int]:
    """10-15 kunlik strategiya bo'yicha (Win-Rate %, Profit Factor, savdolar soni) qaytaradi."""
    ind = compute_indicators(df)
    r_results: List[float] = []
    i = 200
    n = len(ind)
    while i < n - 1:
        row = ind.iloc[i]
        atr = float(row["ATR14"])
        if score_technical(row) >= 80 and atr > 0:
            entry = float(row["Close"])
            sl = entry - 1.5 * atr
            tp = entry + 3.0 * atr
            risk = max(entry - sl, 0.01)
            exit_p = entry
            for j in range(i + 1, min(i + 1 + max_hold_days, n)):
                bar = ind.iloc[j]
                if float(bar["Low"]) <= sl:
                    exit_p = sl
                    i = j
                    break
                if float(bar["High"]) >= tp:
                    exit_p = tp
                    i = j
                    break
                if (j - i) == max_hold_days or j == n - 1:
                    exit_p = float(bar["Close"])
                    i = j
                    break
            r_results.append((exit_p - entry) / risk)
        i += 1

    if not r_results:
        return 0.0, 0.0, 0
    wins = [r for r in r_results if r > 0]
    losses = [r for r in r_results if r < 0]
    wr = round((len(wins) / len(r_results)) * 100.0, 1)
    gross_p = sum(wins)
    gross_l = abs(sum(losses))
    pf = round(gross_p / gross_l, 2) if gross_l > 0 else 9.99
    return wr, pf, len(r_results)


def download_prices_batched(tickers: List[str], chunk_size: int = 80) -> Dict[str, pd.DataFrame]:
    """yfinance orqali 500+ aksiyani paketlab tez yuklaydi."""
    import yfinance as yf

    price_map: Dict[str, pd.DataFrame] = {}
    for start in range(0, len(tickers), chunk_size):
        batch = tickers[start : start + chunk_size]
        print(f"Yuklanmoqda: {start + 1}..{min(start + chunk_size, len(tickers))} / {len(tickers)}")
        try:
            raw = yf.download(
                batch,
                period="18mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue

            if len(batch) == 1:
                t = batch[0]
                df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) >= 205:
                    price_map[t] = df
            else:
                avail = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t not in avail:
                        continue
                    sub = raw[t]
                    if {"Open", "High", "Low", "Close", "Volume"}.issubset(set(sub.columns)):
                        df = sub[["Open", "High", "Low", "Close", "Volume"]].dropna()
                        if len(df) >= 205:
                            price_map[t] = df
        except Exception as e:
            print(f"Paket xatosi ({start}): {e}")
    return price_map


def fetch_fundamental(ticker: str) -> FundamentalMetrics:
    import yfinance as yf

    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
        pe = info.get("forwardPE") or info.get("trailingPE")
        rev_g = info.get("revenueGrowth")
        dte = info.get("debtToEquity")
        roe = info.get("returnOnEquity")

        days_earn = None
        now = datetime.now(timezone.utc)
        ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
        if ts:
            dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
            d = (dt - now).days
            if d >= 0:
                days_earn = d

        return FundamentalMetrics(
            pe_ratio=float(pe) if pe is not None else None,
            revenue_growth_pct=float(rev_g) * 100.0 if rev_g is not None else None,
            debt_to_equity=(float(dte) / 100.0) if dte is not None else None,
            roe_pct=float(roe) * 100.0 if roe is not None else None,
            days_to_earnings=days_earn,
            earnings_risk_15d=(days_earn is not None and 0 <= days_earn <= 15),
        )
    except Exception:
        return FundamentalMetrics()


def generate_demo_universe() -> Tuple[Dict[str, pd.DataFrame], Dict[str, FundamentalMetrics]]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(end="2026-12-10", periods=320)
    demo_tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "LLY", "JPM", "COST", "UNH", "XOM"]
    prices: Dict[str, pd.DataFrame] = {}
    funds: Dict[str, FundamentalMetrics] = {}

    for idx, t in enumerate(demo_tickers):
        drift = 0.0008 + (idx % 3) * 0.0003
        returns = rng.normal(drift, 0.015, size=len(dates))
        close = 120.0 * np.exp(np.cumsum(returns))
        open_p = close * (1.0 - np.abs(rng.normal(0.003, 0.003, size=len(dates))))
        high = np.maximum(open_p, close) * 1.008
        low = np.minimum(open_p, close) * 0.992
        vol = rng.integers(1_500_000, 6_000_000, size=len(dates))
        prices[t] = pd.DataFrame(
            {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
            index=dates,
        )
        funds[t] = FundamentalMetrics(
            pe_ratio=20.0 + (idx % 5) * 4.5,
            revenue_growth_pct=10.0 + (idx % 4) * 5.0,
            debt_to_equity=0.35 + (idx % 4) * 0.25,
            roe_pct=18.0 + (idx % 4) * 6.0,
            days_to_earnings=9 if idx == 2 else 35 + idx * 3,
            earnings_risk_15d=(idx == 2),
        )
    return prices, funds


def send_telegram_report(
    token: str,
    chat_id: str,
    top_results: List[CandidateResult],
    total_scanned: int,
    capital: float,
    risk_pct: float,
    csv_path: str,
) -> None:
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = [
        f"<b>📊 10–15 KUNLIK SWING SKRINNING (TOP {len(top_results)})</b>",
        f"<i>Sana: {date_str} | Tekshirildi: {total_scanned} ta aksiya</i>",
        f"<i>Kapital: ${capital:,.0f} | Risk: {risk_pct * 100:.1f}% (1:2 R:R)</i>",
        "",
    ]

    for idx, r in enumerate(top_results, start=1):
        badge = "🟢" if r.signal == "KUCHLI KIRISH" else ("🔴" if r.signal == "EARNINGS XATARI" else "🔵")
        pe_s = f"{r.pe_ratio:.1f}" if r.pe_ratio is not None else "—"
        rev_s = f"{r.rev_growth_pct:.0f}%" if r.rev_growth_pct is not None else "—"
        safe_ticker = html.escape(r.ticker)
        safe_earn = html.escape(r.earnings_15d)
        lines.append(
            f"{idx}. {badge} <b>{safe_ticker}</b> — ${r.close:.2f} | Ball: <b>{r.total_score}</b> (T:{r.tech_score}/F:{r.fund_score})\n"
            f"   SL: ${r.stop_loss:.2f} | TP: ${r.take_profit:.2f} | Hajm: <b>{r.shares} dona</b>\n"
            f"   P/E: {pe_s} | Daromad: {rev_s} | Earnings: {safe_earn}\n"
            f"   Backtest: WR {r.bt_win_rate:.0f}% | PF {r.bt_profit_factor:.2f} ({r.bt_trades} savdo)"
        )

    lines.append("\n<i>⚠️ Avtomatik tahlil. Kirishdan oldin TradingView grafigi va yangiliklarni tekshiring.</i>")
    message = "\n".join(lines)

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
        timeout=20,
    )
    if not resp.ok:
        print(f"Telegram sendMessage xatosi ({resp.status_code}): {resp.text}")
    resp.raise_for_status()

    if os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            doc_resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendDocument",
                data={"chat_id": chat_id, "caption": f"To'liq jadval (Excel/CSV) — {date_str}"},
                files={"document": (os.path.basename(csv_path), f)},
                timeout=30,
            )
            if not doc_resp.ok:
                print(f"Telegram sendDocument xatosi ({doc_resp.status_code}): {doc_resp.text}")


def run_pipeline(
    capital: float,
    risk_pct: float,
    universe: str,
    demo: bool,
    top_n: int = 10,
) -> List[CandidateResult]:
    if demo:
        price_map, demo_funds = generate_demo_universe()
    else:
        tickers = load_universe(universe)
        print(f"Jami {len(tickers)} ta aksiya yuklanmoqda ({universe})...")
        price_map = download_prices_batched(tickers)
        demo_funds = {}

    # 1-bosqich: Tezkor texnik + likvidlik filtri
    tech_candidates: List[Tuple[str, pd.DataFrame, int, pd.Series]] = []
    for t, df in price_map.items():
        ind = compute_indicators(df)
        last = ind.iloc[-1]
        close = float(last["Close"])
        vol_ma = float(last["VolMA20"]) if pd.notna(last["VolMA20"]) else 0.0
        atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
        if close < 10.0 or vol_ma < 1_000_000 or atr <= 0:
            continue
        t_score = score_technical(last)
        tech_candidates.append((t, df, t_score, last))

    tech_candidates.sort(key=lambda x: (x[2], float(x[3]["RelVol"]) if pd.notna(x[3]["RelVol"]) else 0.0), reverse=True)
    shortlist = tech_candidates[:25]

    # 2-bosqich: Top 25 uchun fundamental + earnings tahlili
    evaluated: List[CandidateResult] = []
    for t, df, t_score, last in shortlist:
        fund = demo_funds[t] if demo else fetch_fundamental(t)
        f_score, has_fund = score_fundamentals(fund)
        total_score = int(round(0.60 * t_score + 0.40 * f_score)) if has_fund else t_score

        if fund.earnings_risk_15d:
            signal = "EARNINGS XATARI"
        elif total_score >= 78 and t_score >= 70:
            signal = "KUCHLI KIRISH"
        elif total_score >= 62:
            signal = "KUZATUV"
        else:
            signal = "KUTISH"

        close = float(last["Close"])
        atr = float(last["ATR14"])
        sl = round(close - 1.5 * atr, 2)
        tp = round(close + 3.0 * atr, 2)
        risk_ps = max(close - sl, 0.01)
        shares = min(int((capital * risk_pct) // risk_ps), int(capital // close))

        if fund.days_to_earnings is None:
            e_str = "Noma'lum"
        elif fund.earnings_risk_15d:
            e_str = f"HA ({fund.days_to_earnings}k)"
        else:
            e_str = f"YO'Q ({fund.days_to_earnings}k)"

        evaluated.append(
            CandidateResult(
                ticker=t,
                close=round(close, 2),
                tech_score=t_score,
                fund_score=f_score,
                total_score=total_score,
                signal=signal,
                pe_ratio=round(fund.pe_ratio, 1) if fund.pe_ratio is not None else None,
                rev_growth_pct=round(fund.revenue_growth_pct, 1) if fund.revenue_growth_pct is not None else None,
                debt_to_equity=round(fund.debt_to_equity, 2) if fund.debt_to_equity is not None else None,
                roe_pct=round(fund.roe_pct, 1) if fund.roe_pct is not None else None,
                earnings_15d=e_str,
                rsi14=round(float(last["RSI14"]), 1),
                rel_volume=round(float(last["RelVol"]) if pd.notna(last["RelVol"]) else 1.0, 2),
                stop_loss=sl,
                take_profit=tp,
                rr_ratio=round((tp - close) / risk_ps, 2),
                shares=shares,
                position_value=round(shares * close, 2),
            )
        )

    # Earnings xatari yo'q va yuqori ball olganlarni oldinga chiqarish
    evaluated.sort(key=lambda r: (r.signal != "EARNINGS XATARI", r.total_score, r.tech_score), reverse=True)
    top_results = evaluated[:top_n]

    # 3-bosqich: Top 10 uchun 15 kunlik backtest
    for r in top_results:
        wr, pf, cnt = quick_backtest(price_map[r.ticker])
        r.bt_win_rate = wr
        r.bt_profit_factor = pf
        r.bt_trades = cnt

    csv_path = "swing_top10_natija.csv"
    if top_results:
        pd.DataFrame([r.__dict__ for r in top_results]).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\n=== TOP {len(top_results)} NATIJALAR (Tekshirildi: {len(price_map)} ta) ===")
    if top_results:
        print(pd.DataFrame([r.__dict__ for r in top_results])[
            ["ticker", "close", "tech_score", "fund_score", "total_score", "signal", "earnings_15d", "stop_loss", "take_profit", "shares", "bt_win_rate", "bt_profit_factor"]
        ].to_string(index=False))

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if token and chat_id and top_results and not demo:
        send_telegram_report(token, chat_id, top_results, len(price_map), capital, risk_pct, csv_path)
        print("Telegram hisobot muvaffaqiyatli yuborildi!")
    elif not demo:
        print("Eslatma: TELEGRAM_BOT_TOKEN yoki TELEGRAM_CHAT_ID kiritilmagan (faqat konsolga chiqarildi).")

    return top_results


def main() -> None:
    parser = argparse.ArgumentParser(description="S&P 500 + NASDAQ-100 Swing Telegram Bot")
    parser.add_argument("--demo", action="store_true", help="Internetsiz sinov rejimi")
    args = parser.parse_args()

    capital = float(os.getenv("CAPITAL", "10000"))
    risk_pct = float(os.getenv("RISK_PCT", "1.5")) / 100.0
    universe = os.getenv("UNIVERSE", "all").strip().lower()
    run_pipeline(capital=capital, risk_pct=risk_pct, universe=universe, demo=args.demo)


if __name__ == "__main__":
    main()
