#!/usr/bin/env python3
"""
Swing skrinerning portfel darajasidagi backtesti
================================================
scanner.py dagi texnik qoidalarni bir necha yillik tarixda, butun aksiyalar
ro'yxati bo'yicha, xuddi jonli bot kabi sinaydi va natijani SPY (S&P 500)
"sotib olib ushlab turish" bilan solishtiradi.

Jonli botga mos qoidalar:
- Signal Dushanba va Chorshanba kunlari, oldingi kun yopilish narxi bo'yicha
  (GitHub cron AQSh bozori ochilishidan oldin ishlaydi).
- Filtrlar: narx >= $10, o'rtacha hajm >= 1 mln, 52 haftalik maksimumdan
  -25% dan uzoq emas, texnik ball >= MIN_SCORE.
- Kirish: narx EMA20 ga yaqin (<= 2%) bo'lsa ochilishda, aks holda
  "qaytishini kuting" zonasining yuqori chegarasida limit buyurtma (3 kun amal qiladi).
- Stop = kirish - 1.5*ATR, +1.5*ATR da stop kirish narxiga suriladi,
  maqsad = kirish + 3*ATR, ko'pi bilan 15 savdo kuni ushlanadi.
- Hajm: har savdoda kapitalning RISK_PCT foizi, bozor holati koeffitsienti bilan;
  jami ochiq risk MAX_PORTFOLIO_RISK_PCT dan, jami pozitsiya kapitaldan oshmaydi;
  pasayish bozorida 3 tagacha yangi savdo.
- Komissiya + sirpanish har tomonga BT_COMMISSION_PCT (standart 0.1%).
- Gap: ochilish stopdan past bo'lsa, ochilish narxida chiqiladi.

Cheklovlar (natijani o'qishda yodda tuting):
- Fundamental ko'rsatkichlar va hisobot sanalari tarixiy (point-in-time) emas,
  shuning uchun ular backtestga kirmaydi: bu jonli botning texnik yadrosini sinaydi.
- Ro'yxat bugungi S&P tarkibi (survivorship bias): natija biroz optimistik bo'ladi.
- Soha bo'yicha diversifikatsiya qilinmaydi.

Ishga tushirish:
    python backtest.py --years 5 --universe all
    python backtest.py --demo              # internetsiz, sun'iy ma'lumotda
    python backtest.py --grid              # bir necha MIN_SCORE qiymatini solishtirish
"""

from __future__ import annotations

import argparse
import html
import math
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

import engine
import scanner

INDEX_TICKERS = ("SPY", "QQQ")


# --------------------------------------------------------------------------- #
# Vektorlashtirilgan texnik ball (scanner.score_technical bilan bir xil)
# --------------------------------------------------------------------------- #
def technical_score_series(ind: pd.DataFrame, rs: pd.Series, dist52: pd.Series) -> pd.Series:
    """scanner.score_technical ning har bir kun uchun vektorli nusxasi.

    test_backtest.py ikkalasining natijasi bir xil ekanini tekshiradi.
    """
    close = ind["Close"].astype(float)
    open_p = ind["Open"].astype(float)
    ema20 = ind["EMA20"].astype(float)
    ema50 = ind["EMA50"].astype(float)
    sma200 = ind["SMA200"].astype(float)
    rsi = ind["RSI14"].astype(float)
    rel_vol = ind["RelVol"].astype(float).fillna(1.0)

    up = ema20 > ema50
    trend = np.where(sma200.notna() & (close > sma200) & up, 25, np.where(up, 10, 0))

    dist = np.where(ema20 > 0, (close - ema20) / ema20.where(ema20 > 0, 1.0), 1.0)
    prox = np.where((dist >= -0.02) & (dist <= 0.04), 20, np.where((dist > 0.04) & (dist <= 0.07), 8, 0))

    rsi_pts = np.where((rsi >= 40.0) & (rsi <= 58.0), 15, np.where((rsi > 58.0) & (rsi <= 65.0), 8, 0))

    green = close > open_p
    candle = np.where(green & (rel_vol >= 1.1), 15, np.where(green, 8, 0))

    rs_v = rs.astype(float)
    rs_pts = np.where(rs_v >= 5.0, 15, np.where(rs_v > 0.0, 10, np.where(rs_v >= -3.0, 4, 0)))

    d52 = dist52.astype(float)
    d52_pts = np.where(d52 >= -10.0, 10, np.where(d52 >= -18.0, 5, 0))

    total = trend + prox + rsi_pts + candle + rs_pts + d52_pts
    return pd.Series(total, index=ind.index, dtype=float)


def rolling_rs(close: pd.Series, spy_close: pd.Series) -> pd.Series:
    """Har kun uchun RS vs SPY (scanner.compute_relative_strength formulasi)."""
    spy = spy_close.reindex(close.index).ffill()
    ret20 = (close / close.shift(20) - 1.0) * 100.0
    ret60 = (close / close.shift(60) - 1.0) * 100.0
    spy20 = (spy / spy.shift(20) - 1.0) * 100.0
    spy60 = (spy / spy.shift(60) - 1.0) * 100.0
    return (0.5 * (ret20 - spy20) + 0.5 * (ret60 - spy60)).round(1)


# --------------------------------------------------------------------------- #
# Panel (sana x tiker) tayyorlash
# --------------------------------------------------------------------------- #
@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: List[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    atr: np.ndarray
    ema20: np.ndarray
    score: np.ndarray
    score_v2: np.ndarray
    score_v5: np.ndarray
    rs: np.ndarray
    eligible: np.ndarray  # narx/hajm/52w filtridan o'tganmi (ballsiz)
    regime_mult: np.ndarray  # har kun uchun bozor holati koeffitsienti
    bear: np.ndarray
    spy_close: np.ndarray


def regime_series(price_map: Dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """scanner.assess_market_regime mantiqining har kunlik nusxasi."""
    states = []
    for t in INDEX_TICKERS:
        df = price_map.get(t)
        if df is None:
            continue
        ind = scanner.compute_indicators(df).reindex(dates).ffill()
        c, e20, e50 = ind["Close"], ind["EMA20"], ind["EMA50"]
        bull = (c > e20) & (e20 > e50)
        mid = (~bull) & (c > e50)
        states.append((bull.to_numpy(), mid.to_numpy()))
    n = len(dates)
    if not states:
        return np.full(n, 0.5), np.zeros(n, dtype=bool)
    bull_cnt = sum(s[0].astype(int) for s in states)
    any_mid = np.zeros(n, dtype=bool)
    for s in states:
        any_mid |= s[1]
    checked = len(states)
    mult = np.where(bull_cnt == checked, 1.0, np.where((bull_cnt >= 1) | any_mid, 0.75, 0.5))
    bear = mult == 0.5
    return mult, bear


def build_panel(price_map: Dict[str, pd.DataFrame], liquidity: "engine.EngineConfig" = engine.LEGACY) -> Panel:
    """liquidity: likvidlik qoidasi (skaner bilan bitta funksiya). Standart LEGACY = eski natija."""
    spy = price_map["SPY"]
    dates = pd.DatetimeIndex(spy.index)
    spy_close = spy["Close"].astype(float)
    tickers = sorted(t for t in price_map if t not in INDEX_TICKERS)

    def empty() -> np.ndarray:
        return np.full((len(dates), len(tickers)), np.nan)

    o, h, l, c, atr, ema20, score, score2, score5, rs_arr = (empty() for _ in range(10))
    elig = np.zeros((len(dates), len(tickers)), dtype=bool)

    for j, t in enumerate(tickers):
        ind = scanner.compute_indicators(price_map[t])
        rs = rolling_rs(ind["Close"].astype(float), spy_close)
        high252 = ind["High"].astype(float).rolling(252, min_periods=60).max()
        dist52 = ((ind["Close"] - high252) / high252 * 100.0).round(1)
        sc = technical_score_series(ind, rs.fillna(0.0), dist52.fillna(0.0))
        sc2 = scanner.technical_score_v2_series(ind, rs.fillna(0.0), dist52)
        sc5 = scanner.technical_v5(ind, rs, dist52)
        dollar_ma = (ind["Close"].astype(float) * ind["Volume"].astype(float)).rolling(20, min_periods=20).mean()
        ok = (
            engine.liquid_mask(ind["Close"].astype(float), ind["VolMA20"], dollar_ma, liquidity)
            & (ind["ATR14"].fillna(0.0) > 0)
            & (dist52.fillna(-100.0) >= -25.0)
            & ind["SMA200"].notna()
        )
        frame = pd.DataFrame(
            {
                "o": ind["Open"], "h": ind["High"], "l": ind["Low"], "c": ind["Close"],
                "atr": ind["ATR14"], "ema20": ind["EMA20"], "score": sc, "score2": sc2, "score5": sc5, "rs": rs, "ok": ok,
            }
        ).reindex(dates)
        o[:, j] = frame["o"].to_numpy(float)
        h[:, j] = frame["h"].to_numpy(float)
        l[:, j] = frame["l"].to_numpy(float)
        c[:, j] = frame["c"].to_numpy(float)
        atr[:, j] = frame["atr"].to_numpy(float)
        ema20[:, j] = frame["ema20"].to_numpy(float)
        score[:, j] = frame["score"].to_numpy(float)
        score2[:, j] = frame["score2"].to_numpy(float)
        score5[:, j] = frame["score5"].to_numpy(float)
        rs_arr[:, j] = frame["rs"].to_numpy(float)
        elig[:, j] = frame["ok"].fillna(False).to_numpy(bool)

    mult, bear = regime_series(price_map, dates)
    return Panel(dates, tickers, o, h, l, c, atr, ema20, score, score2, score5, rs_arr, elig, mult, bear, spy_close.to_numpy(float))


# --------------------------------------------------------------------------- #
# Simulyatsiya
# --------------------------------------------------------------------------- #
# Har bir ball tizimi uchun standart minimal ball (bitta manba).
# CLI'da --min-score yoki BT_MIN_SCORE berilsa, u ustun turadi.
DEFAULT_MIN_SCORE: Dict[str, float] = {"v1": 60.0, "v5": 65.0}


def default_min_score(scoring: str) -> float:
    """Ball tizimi uchun standart minimal ball. v2 qiymati scanner.V2_MIN_SCORE dan olinadi."""
    if scoring == "v2":
        return float(scanner.V2_MIN_SCORE)
    return DEFAULT_MIN_SCORE[scoring]


def resolve_min_score(scoring: str, explicit: Optional[float]) -> Tuple[float, str]:
    """Amalda ishlatiladigan minimal ball va uning manbai ("CLI/env" yoki "standart")."""
    if explicit is not None:
        return float(explicit), "CLI/env"
    return default_min_score(scoring), "standart"


@dataclass
class Params:
    capital: float = 10_000.0
    risk_pct: float = 0.015
    max_portfolio_risk_pct: float = 0.06
    min_score: float = 60.0
    top_n: int = 10
    bear_max_picks: int = 3
    stop_atr: float = 1.5
    be_atr: float = 1.5
    target_atr: float = 3.0
    max_hold_days: int = 15
    limit_valid_days: int = 3
    commission_pct: float = 0.001
    signal_weekdays: Tuple[int, ...] = (0, 2)  # Dushanba, Chorshanba
    warmup_days: int = 260
    scoring: str = "v1"  # "v1" yoki "v2" (scanner.SCORING_MODE ga mos)
    # 2-bosqich: umumiy dvigatel parametrlari. Standart qiymatlar eski natijani aynan takrorlaydi;
    # haqiqiy ishga tushirish (main) ularni muhitdan (egasi tasdiqlagan standartlar) oladi.
    min_commission: float = 0.0
    slippage_pct: float = 0.0
    fractional: bool = False
    max_cost_risk: Optional[float] = None
    risk_includes_costs: bool = False
    # Kirish kunining shamini ham tekshirish (paper jurnal bilan bir xil). Eski kod buni o'tkazib
    # yuborardi: kirish kunidagi stop ko'rinmasdi va muddat 1 kun kech hisoblanardi.
    entry_day_check: bool = True
    # True — botning amaldagi bajarilishi (_simulate_bot: skaner darajalari, zaxira, kunlik xronologiya).
    # False — eski simulyatsiya (darajalar haqiqiy ochilishdan, limit bir kun kech): LEGACY va "faqat xarajat"
    # taqqoslash rejimlari va golden testlar uchun.
    bot_parity: bool = True
    gap_reserve: float = 0.02  # market buyurtma gap zaxirasi (paper_journal.GAP_RESERVE_PCT bilan bir xil)
    random_select_seed: Optional[int] = None  # tadqiqot: ball o'rniga tasodifiy tanlov (faqat _simulate_bot)
    exec_cost_mult: float = 1.0  # stress: tanlov/hajm asosiy xarajatda, bajarilishda xarajat × shu son

    def engine_cfg(self) -> "engine.EngineConfig":
        return engine.EngineConfig(
            costs=engine.Costs(self.commission_pct, self.min_commission, self.slippage_pct),
            fractional=self.fractional, max_cost_risk=self.max_cost_risk,
            risk_includes_costs=self.risk_includes_costs,
        )


@dataclass
class Position:
    j: int
    ticker: str
    entry: float
    shares: float
    stop: float
    be_trigger: float
    target: float
    entry_idx: int
    risk_ps: float
    active_stop: float = 0.0
    days_held: int = 0
    fee_risk: float = 0.0  # stopda yopilganda xarajat ($); risk_includes_costs=False bo'lsa 0
    slip_in: float = 0.0  # kirishdagi slippage, $/dona (fill - xom narx)


@dataclass
class Pending:
    j: int
    ticker: str
    limit: float
    atr: float
    shares_budget_risk: float
    created_idx: int


@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry: float
    exit: float
    shares: float
    pnl: float
    r_multiple: float
    reason: str
    fees: float = 0.0  # ikki tomon komissiyasi ($); slippage narxda
    slippage: float = 0.0  # slippage qiymati ($, kirish+chiqish), ma'lumot uchun


@dataclass
class Result:
    params: Params
    equity: pd.Series
    trades: List[Trade] = field(default_factory=list)
    spy_equity: Optional[pd.Series] = None
    skipped: Dict[str, int] = field(default_factory=dict)
    exposure: Optional[pd.Series] = None  # kun oxiridagi pozitsiyalar qiymati / kapital
    open_at_end: int = 0  # oxirgi kunda yopilmay qolgan pozitsiyalar (eski simulyatsiyada bo'lishi mumkin)


def _open_risk(positions: List[Position], costs: Optional["engine.Costs"] = None) -> float:
    """Ochiq risk: narx farqi + (risk xarajatlar bilan hisoblansa) stopdagi QOLGAN xarajat (chiqish
    komissiyasi + slippage; kirish komissiyasi to'langan). paper_journal.exposure_from_journal bilan bir xil."""
    return sum(max(p.entry - p.active_stop, 0.0) * p.shares
               + (engine.exit_cost(p.active_stop, p.shares, costs) if (costs is not None and p.fee_risk) else 0.0)
               for p in positions)


@dataclass
class Order:
    """Bot buyurtmasi (skaner -> paper jurnal kabi): darajalar signal kunida, pul/risk zaxiralangan."""
    j: int
    market: bool
    entry: float
    stop: float
    be: float
    target: float
    shares: float
    res_cash: float
    res_risk: float
    created_idx: int
    bars_seen: int = 0  # bajarilmagan to'liq shamlar soni (NaN sham hisoblanmaydi — paper jurnal kabi)


def _simulate_bot(panel: Panel, p: Params) -> Result:
    """Botning amaldagi bajarilishi (skaner + paper jurnal) bilan bir xil simulyatsiya, kunlik xronologiya:

    - Signal k-kun yopilishidagi ma'lumotdan; darajalar skaner kabi (sentgacha yaxlitlangan).
    - Hajm signal narxida (xarajat/risk chegarasi shu yerda), pul va risk zaxiralanadi (market: +gap zaxirasi).
    - Bajarilishda: market ochilishda, limit kun ichida (limitdan qimmat emas); dona zaxiraga sig'diriladi.
    - Bugungi chiqishlardan tushgan pul va bo'shagan risk/slot faqat ERTAGA ishlatiladi (chiqish kun ichida
      buyurtmadan keyin bo'lgan bo'lishi mumkin); bugun yopilgan tickerga bugun qayta kirilmaydi.
    - Chiqishlar: engine.step_exit (gap stop -> gap maqsad -> kun ichida stop -> maqsad; noaniqda stop avval).
    """
    cfg = p.engine_cfg()
    base_costs = cfg.costs  # tanlov, hajm va zaxira shu xarajat bilan (stressda ham o'zgarmaydi)
    m = p.exec_cost_mult
    costs = engine.Costs(base_costs.commission_pct * m, base_costs.min_commission * m, base_costs.slippage_pct * m)
    cfg_fit = replace(cfg, max_cost_risk=None)
    cash = p.capital
    positions: List[Position] = []
    orders: List[Order] = []
    trades: List[Trade] = []
    equity_vals: List[float] = []
    expo_vals: List[float] = []
    dates = panel.dates
    n = len(dates)
    start = min(p.warmup_days, n - 2)
    skipped: Dict[str, int] = {}

    def skip(key: str) -> None:
        skipped[key] = skipped.get(key, 0) + 1

    def close_pos(pos: Position, raw_price: float, i: int, reason: str) -> None:
        nonlocal cash
        price = engine.exit_fill(raw_price, reason, pos.target, costs)
        fees = costs.round_trip(pos.entry, price, pos.shares)
        pnl = (price - pos.entry) * pos.shares - fees
        cash += price * pos.shares - costs.commission(price, pos.shares)
        planned = pos.risk_ps * pos.shares + pos.fee_risk
        slip = (pos.slip_in + (raw_price - price)) * pos.shares
        trades.append(Trade(pos.ticker, dates[pos.entry_idx], dates[i], pos.entry, price, pos.shares, pnl,
                            pnl / planned if pos.shares else 0.0, reason, fees, slip))

    def bar(i: int, j: int) -> Tuple[float, float, float, float]:
        return panel.open[i, j], panel.high[i, j], panel.low[i, j], panel.close[i, j]

    def execute(od: Order, i: int) -> Optional[bool]:
        """True — bajarildi, False — bekor, None — bugun bajarilmadi (limit)."""
        nonlocal cash
        o, h, l, c = bar(i, od.j)
        if any(math.isnan(x) for x in (o, h, l, c)):
            return None
        od.bars_seen += 1
        if od.market:
            raw = o
            price, at_open = engine.buy_fill(o, costs), True
        else:
            raw = engine.limit_fill(od.entry, o, l)
            if raw is None:
                return None
            price, at_open = engine.buy_fill(raw, costs, od.entry), o <= od.entry
        if price <= od.stop:
            skip("gap stopdan past")
            return False
        fit, _ = engine.size_position(price, od.stop, od.res_risk, od.res_cash, cfg_fit, slip_on_entry=False)
        shares = min(od.shares, fit)
        if m != 1.0:  # stress: haqiqiy (oshirilgan) komissiya bilan naqd zaxiradan oshmasin
            step = 1e-4 if cfg.fractional else 1.0
            while shares > 0 and price * shares + costs.commission(price, shares) > od.res_cash + 1e-9:
                shares = engine.floor_shares(shares - step, cfg.fractional) if cfg.fractional else shares - 1
        if shares <= 0:
            skip("gap: narx zaxiradan oshdi")
            return False
        cash -= price * shares + costs.commission(price, shares)
        risk_ps = max(price - od.stop, 0.01)
        pos = Position(od.j, panel.tickers[od.j], price, shares, od.stop, od.be, od.target, i, risk_ps,
                       active_stop=od.stop,
                       fee_risk=engine.fee_risk(price, od.stop, shares, base_costs, slip_on_entry=False)
                       if p.risk_includes_costs else 0.0, slip_in=price - raw)
        t = engine.OpenTrade(pos.entry, pos.stop, pos.target, pos.be_trigger, pos.active_stop, 0)
        ex = engine.step_exit(t, o, h, l, c, first_day=True, max_hold=p.max_hold_days, last_bar=i == n - 1,
                              entry_at_open=at_open, gap_target_first=True)
        pos.active_stop, pos.days_held = t.active_stop, t.held
        if ex is not None:
            close_pos(pos, ex[0], i, ex[1] + (" (kirish kuni)" if ex[1] in ("stop", "breakeven") else ""))
        else:
            positions.append(pos)
        return True

    for i in range(n):
        if i >= start:
            # Kun boshidagi holat: pul, risk, slotlar va tickerlar shu bo'yicha (bugungi chiqishlar ertaga).
            equity_prev = equity_vals[-1] if equity_vals else p.capital
            avail_cash = cash - sum(od.res_cash for od in orders)
            used_risk = _open_risk(positions, base_costs) + sum(od.res_risk for od in orders)
            held_sod = {pos.j for pos in positions} | {od.j for od in orders}
            slots_sod = len(positions) + len(orders)

            # 1) Ochiq pozitsiyalar (kirish kunidan keyingi shamlar).
            still: List[Position] = []
            for pos in positions:
                o, h, l, c = bar(i, pos.j)
                if math.isnan(c) or math.isnan(o):
                    still.append(pos)
                    continue
                t = engine.OpenTrade(pos.entry, pos.stop, pos.target, pos.be_trigger, pos.active_stop, pos.days_held)
                ex = engine.step_exit(t, o, h, l, c, first_day=False, max_hold=p.max_hold_days,
                                      last_bar=i == n - 1, gap_target_first=True)
                pos.active_stop, pos.days_held = t.active_stop, t.held
                if ex is not None:
                    close_pos(pos, ex[0], i, ex[1])
                else:
                    still.append(pos)
            positions = still

            # 2) Oldingi kunlardagi limit buyurtmalar (zaxira allaqachon ajratilgan).
            keep: List[Order] = []
            for od in orders:
                done = execute(od, i)
                if done is None and od.bars_seen < p.limit_valid_days and not (od.market and od.bars_seen):
                    keep.append(od)
                elif done is None:
                    skip("limit bajarilmadi" if not od.market else "market bajarilmadi")
            orders = keep

            # 3) Bugungi signal (k = i-1 yopilishi), skaner kabi darajalar; market ochilishda, limit bugundan.
            if dates[i].weekday() in p.signal_weekdays and i > 0:
                k = i - 1
                sc = panel.score_v5[k] if p.scoring == "v5" else (panel.score_v2[k] if p.scoring == "v2" else panel.score[k])
                mask = panel.eligible[k] & (sc >= p.min_score)
                if p.random_select_seed is None:
                    cand = [j for j in np.flatnonzero(mask) if j not in held_sod]
                    cand.sort(key=lambda j: (sc[j], panel.rs[k, j]), reverse=True)
                else:  # tasodifiy tanlov bazasi: strategiya bilan AYNAN bir xil nomzodlar to'plami (filtr + ball
                    # chegarasi), faqat tartib tasodifiy — reyting qo'shgan qiymatni o'lchaydi.
                    cand = [int(j) for j in np.flatnonzero(mask) if j not in held_sod]
                    np.random.default_rng((p.random_select_seed, i)).shuffle(cand)
                limit_n = min(p.top_n, p.bear_max_picks) if panel.bear[k] else p.top_n
                slots = max(limit_n - slots_sod, 0)
                risk_budget = equity_prev * p.risk_pct * panel.regime_mult[k]
                port_cap = equity_prev * p.max_portfolio_risk_pct * panel.regime_mult[k]
                for j in cand[:slots]:
                    close_k, ema, atr = panel.close[k, j], panel.ema20[k, j], panel.atr[k, j]
                    if math.isnan(atr) or atr <= 0 or math.isnan(close_k):
                        continue
                    dist_pct = (close_k - ema) / ema * 100.0 if ema > 0 else 0.0
                    market = dist_pct <= 2.0
                    entry = close_k if market else round(min(close_k, max(ema * 1.015, close_k - 0.15 * atr)), 2)
                    stop = round(entry - p.stop_atr * atr, 2)
                    be, target = round(entry + p.be_atr * atr, 2), round(entry + p.target_atr * atr, 2)
                    budget = min(risk_budget, max(port_cap - used_risk, 0.0))
                    shares, why = engine.size_position(entry, stop, budget, max(avail_cash, 0.0), cfg)
                    cash_ps, risk_ps = engine.order_reserve(entry, stop, market, base_costs, p.gap_reserve)
                    if shares > 0:  # zaxira (gap/slippage bilan) pul va riskka sig'sin
                        shares = min(shares, engine.floor_shares(max(avail_cash, 0.0) / cash_ps, cfg.fractional),
                                     engine.floor_shares(budget / risk_ps, cfg.fractional))
                    if shares <= 0:
                        skip("xarajat/risk" if why and "xarajat" in why else "budjet/pul yetmaydi")
                        continue
                    od = Order(j, market, entry, stop, be, target, shares, cash_ps * shares, risk_ps * shares, i)
                    avail_cash -= od.res_cash
                    used_risk += od.res_risk
                    done = execute(od, i)
                    if done is None and (od.bars_seen < p.limit_valid_days) and not (od.market and od.bars_seen):
                        orders.append(od)  # market: NaN ochilishda keyingi to'liq shamda (paper kabi)
                    elif done is None:
                        skip("limit bajarilmadi" if not od.market else "market bajarilmadi")

        # 4) Kun oxiridagi kapital (mark-to-market) va exposure.
        mtm = 0.0
        for pos in positions:
            c = panel.close[i, pos.j]
            mtm += pos.shares * (c if not math.isnan(c) else pos.entry)
        equity_vals.append(cash + mtm)
        expo_vals.append(mtm / (cash + mtm) if cash + mtm > 0 else 0.0)

    equity = pd.Series(equity_vals, index=dates)
    spy = pd.Series(panel.spy_close, index=dates)
    spy_eq = p.capital * spy / spy.iloc[start]
    expo = pd.Series(expo_vals, index=dates)
    return Result(p, equity.iloc[start:], trades, spy_eq.iloc[start:], skipped, expo.iloc[start:], len(positions))


def simulate(panel: Panel, p: Params) -> Result:
    if p.bot_parity:
        return _simulate_bot(panel, p)
    cash = p.capital
    positions: List[Position] = []
    pending: List[Pending] = []
    trades: List[Trade] = []
    equity_vals: List[float] = []
    expo_vals: List[float] = []
    dates = panel.dates
    n = len(dates)
    start = min(p.warmup_days, n - 2)
    cfg = p.engine_cfg()
    costs = cfg.costs
    skipped: Dict[str, int] = {}

    def close_pos(pos: Position, raw_price: float, i: int, reason: str) -> None:
        nonlocal cash
        price = engine.exit_fill(raw_price, reason, pos.target, costs)  # maqsad = sotish limiti
        fees = costs.round_trip(pos.entry, price, pos.shares)
        pnl = (price - pos.entry) * pos.shares - fees
        cash += price * pos.shares - costs.commission(price, pos.shares)
        # R: rejalashtirilgan to'liq risk (narx farqi + xarajatlar, agar hajmda hisoblangan bo'lsa).
        planned = pos.risk_ps * pos.shares + pos.fee_risk
        slip = (pos.slip_in + (raw_price - price)) * pos.shares
        trades.append(
            Trade(pos.ticker, dates[pos.entry_idx], dates[i], pos.entry, price, pos.shares, pnl,
                  pnl / planned if pos.shares else 0.0, reason, fees, slip)
        )

    def open_pos(j: int, raw_price: float, atr: float, i: int, risk_budget: float, at_open: bool = True,
                 limit: Optional[float] = None) -> bool:
        nonlocal cash
        # Limit buyurtma limitdan qimmat bajarilmaydi (engine.buy_fill).
        price = engine.buy_fill(raw_price, costs, limit)
        base = raw_price  # eski: darajalar haqiqiy bajarilish narxidan (bot esa signal narxidan — _simulate_bot)
        stop = base - p.stop_atr * atr
        risk_ps = max(price - stop, 0.01)
        equity_now = cash + sum(
            pos.shares * (panel.close[i - 1, pos.j] if not math.isnan(panel.close[i - 1, pos.j]) else pos.entry)
            for pos in positions
        )
        port_risk_left = equity_now * p.max_portfolio_risk_pct * panel.regime_mult[i - 1] - _open_risk(positions, costs)
        budget = min(risk_budget, max(port_risk_left, 0.0))
        # price allaqachon slippage bilan (haqiqiy fill) -> slip_on_entry=False.
        shares, why = engine.size_position(price, price - risk_ps, budget, cash, cfg, slip_on_entry=False)
        if shares <= 0:
            if why and "xarajat" in why:
                skipped["xarajat/risk"] = skipped.get("xarajat/risk", 0) + 1
            return False
        cash -= price * shares + costs.commission(price, shares)
        pos = Position(j, panel.tickers[j], price, shares, stop, base + p.be_atr * atr,
                       base + p.target_atr * atr, i, risk_ps, active_stop=stop,
                       fee_risk=engine.fee_risk(price, price - risk_ps, shares, costs, slip_on_entry=False)
                       if p.risk_includes_costs else 0.0, slip_in=price - raw_price)
        if p.entry_day_check:
            t = engine.OpenTrade(pos.entry, pos.stop, pos.target, pos.be_trigger, pos.active_stop, 0)
            ex = engine.step_exit(t, panel.open[i, j], panel.high[i, j], panel.low[i, j], panel.close[i, j],
                                  first_day=True, max_hold=p.max_hold_days, last_bar=i == n - 1,
                                  entry_at_open=at_open, gap_target_first=False)
            pos.active_stop, pos.days_held = t.active_stop, t.held
            if ex is not None:
                close_pos(pos, ex[0], i, ex[1] + (" (kirish kuni)" if ex[1] in ("stop", "breakeven") else ""))
                return True
        positions.append(pos)
        return True

    for i in range(n):
        if i >= start:
            # 1) Ochiq pozitsiyalarni shu kun bari bo'yicha tekshirish
            still: List[Position] = []
            for pos in positions:
                o, h, l, c = (panel.open[i, pos.j], panel.high[i, pos.j], panel.low[i, pos.j], panel.close[i, pos.j])
                if math.isnan(c):
                    still.append(pos)
                    continue
                t = engine.OpenTrade(pos.entry, pos.stop, pos.target, pos.be_trigger, pos.active_stop, pos.days_held)
                ex = engine.step_exit(t, o, h, l, c, first_day=pos.entry_idx == i, max_hold=p.max_hold_days,
                                      last_bar=i == n - 1, gap_target_first=False)
                pos.active_stop, pos.days_held = t.active_stop, t.held
                if ex is not None:
                    close_pos(pos, ex[0], i, ex[1])
                    continue
                still.append(pos)
            positions = still

            # 2) Limit buyurtmalar (eski: yaratilgan kunning ertasidan, limit_valid_days kun)
            horizon = p.limit_valid_days

            def try_fill(od: Pending) -> bool:
                fill = engine.limit_fill(od.limit, panel.open[i, od.j], panel.low[i, od.j])
                if fill is None:
                    return False
                o_i = panel.open[i, od.j]
                open_pos(od.j, fill, od.atr, i, od.shares_budget_risk,
                         at_open=not math.isnan(o_i) and o_i <= od.limit, limit=od.limit)
                return True

            keep: List[Pending] = []
            for od in pending:
                if not try_fill(od) and i - od.created_idx < horizon:
                    keep.append(od)
            pending = keep

            # 3) Signal kuni: oldingi kun ma'lumoti bilan tanlash, bugun ochilishda kirish
            if dates[i].weekday() in p.signal_weekdays and i > 0:
                k = i - 1
                held = {pos.j for pos in positions} | {od.j for od in pending}
                sc = panel.score_v5[k] if p.scoring == "v5" else (panel.score_v2[k] if p.scoring == "v2" else panel.score[k])
                mask = panel.eligible[k] & (sc >= p.min_score)
                cand = [j for j in np.flatnonzero(mask) if j not in held]
                cand.sort(key=lambda j: (sc[j], panel.rs[k, j]), reverse=True)
                limit = min(p.top_n, p.bear_max_picks) if panel.bear[k] else p.top_n
                slots = max(limit - len(positions) - len(pending), 0)
                equity_prev = equity_vals[-1] if equity_vals else p.capital
                risk_budget = equity_prev * p.risk_pct * panel.regime_mult[k]
                for j in cand[:slots]:
                    close_k, ema, atr = panel.close[k, j], panel.ema20[k, j], panel.atr[k, j]
                    if math.isnan(atr) or atr <= 0 or math.isnan(panel.open[i, j]):
                        continue
                    dist_pct = (close_k - ema) / ema * 100.0 if ema > 0 else 0.0
                    if dist_pct <= 2.0:
                        open_pos(j, panel.open[i, j], atr, i, risk_budget)
                    else:
                        zone_high = min(close_k, max(ema * 1.015, close_k - 0.15 * atr))
                        pending.append(Pending(j, panel.tickers[j], zone_high, atr, risk_budget, i))

        # 4) Kun oxiridagi kapital (mark-to-market)
        mtm = 0.0
        for pos in positions:
            c = panel.close[i, pos.j]
            mtm += pos.shares * (c if not math.isnan(c) else pos.entry)
        equity_vals.append(cash + mtm)
        expo_vals.append(mtm / (cash + mtm) if cash + mtm > 0 else 0.0)

    equity = pd.Series(equity_vals, index=dates)
    spy = pd.Series(panel.spy_close, index=dates)
    spy_eq = p.capital * spy / spy.iloc[start]
    expo = pd.Series(expo_vals, index=dates)
    return Result(p, equity.iloc[start:], trades, spy_eq.iloc[start:], skipped, expo.iloc[start:], len(positions))


# --------------------------------------------------------------------------- #
# Hisobot
# --------------------------------------------------------------------------- #
def curve_stats(eq: pd.Series) -> Dict[str, float]:
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return {"cagr": 0.0, "max_dd": 0.0, "sharpe": 0.0, "total": 0.0}
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1.0 if eq.iloc[-1] > 0 else -1.0
    dd = (eq / eq.cummax() - 1.0).min()
    rets = eq.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * math.sqrt(252)) if rets.std() > 0 else 0.0
    return {"cagr": cagr * 100, "max_dd": dd * 100, "sharpe": sharpe, "total": total * 100}


def trade_stats(trades: List[Trade]) -> Dict[str, float]:
    if not trades:
        return {"count": 0, "win_rate": 0.0, "pf": 0.0, "avg_r": 0.0, "avg_hold": 0.0}
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [t.pnl for t in trades if t.pnl < 0]
    pf = sum(wins) / abs(sum(losses)) if losses else float("inf")
    holds = [(t.exit_date - t.entry_date).days for t in trades]
    return {
        "count": len(trades),
        "win_rate": len(wins) / len(trades) * 100,
        "pf": pf,
        "avg_r": float(np.mean([t.r_multiple for t in trades])),
        "avg_hold": float(np.mean(holds)),
    }


def yearly_returns(eq: pd.Series) -> pd.Series:
    yearly = eq.groupby(eq.index.year).agg(["first", "last"])
    return (yearly["last"] / yearly["first"] - 1.0) * 100.0


def format_report(res: Result, universe_label: str) -> str:
    s = curve_stats(res.equity)
    b = curve_stats(res.spy_equity) if res.spy_equity is not None else None
    t = trade_stats(res.trades)
    p = res.params
    start, end = res.equity.index[0].date(), res.equity.index[-1].date()
    lines = [
        f"BACKTEST: {universe_label}, {start} — {end}",
        f"Ball tizimi: {p.scoring} | Qoidalar: ball >= {p.min_score:.0f}, TOP {p.top_n}, stop {p.stop_atr}ATR, maqsad {p.target_atr}ATR, "
        f"{p.max_hold_days} kun, risk {p.risk_pct * 100:.1f}%/savdo, portfel riski {p.max_portfolio_risk_pct * 100:.0f}%",
        "",
        f"Savdolar: {t['count']} | Yutuq: {t['win_rate']:.1f}% | PF: {t['pf']:.2f} | O'rtacha: {t['avg_r']:+.2f}R | "
        f"O'rtacha ushlash: {t['avg_hold']:.0f} kun",
        f"Strategiya: yillik {s['cagr']:+.1f}% | jami {s['total']:+.1f}% | max pasayish {s['max_dd']:.1f}% | Sharpe {s['sharpe']:.2f}",
    ]
    if b:
        lines.append(
            f"SPY (ushlab turish): yillik {b['cagr']:+.1f}% | jami {b['total']:+.1f}% | max pasayish {b['max_dd']:.1f}% | Sharpe {b['sharpe']:.2f}"
        )
    yr = yearly_returns(res.equity)
    spy_yr = yearly_returns(res.spy_equity) if res.spy_equity is not None else None
    lines.append("")
    lines.append("Yillar bo'yicha (strategiya / SPY):")
    for year, val in yr.items():
        spy_v = f"{spy_yr.get(year, float('nan')):+.1f}%" if spy_yr is not None else "—"
        lines.append(f"  {year}: {val:+.1f}% / {spy_v}")
    if res.trades:
        reasons = pd.Series([tr.reason for tr in res.trades]).value_counts()
        lines.append("")
        lines.append("Chiqish sabablari: " + ", ".join(f"{k} {v}" for k, v in reasons.items()))
    lines.append("")
    lines.append(
        "Eslatma: fundamental va hisobot sanalari tarixiy emas, ro'yxat bugungi S&P tarkibi (natija biroz optimistik)."
    )
    return "\n".join(lines)


def effective_params_text(p: Params, min_src: str = "standart") -> str:
    """Amalda ishlatilgan barcha parametrlar (hisobotni qayta tiklash uchun)."""
    items = ", ".join(f"{k}={v}" for k, v in sorted(p.__dict__.items()))
    return f"Amaldagi parametrlar (min_score manbai: {min_src}): {items}"


def compare_report(panel: Panel, base: Params) -> str:
    """v1, v2 va v5 ball tizimlarini bir xil qoidalarda, har birining standart chegarasi bilan solishtiradi."""
    rows = ["Tizim | ball>= | savdo | yutuq% |   PF  | o'rt.R | yillik% | max pasayish% | Sharpe"]
    for name in ("v1", "v2", "v5"):
        mn = default_min_score(name)
        prm = Params(**{**base.__dict__, "scoring": name, "min_score": mn})
        res = simulate(panel, prm)
        s, t = curve_stats(res.equity), trade_stats(res.trades)
        rows.append(
            f"{name:5s} | {mn:6.0f} | {t['count']:5d} | {t['win_rate']:6.1f} | {t['pf']:5.2f} | {t['avg_r']:+6.2f} | "
            f"{s['cagr']:+7.1f} | {s['max_dd']:13.1f} | {s['sharpe']:5.2f}"
        )
    rows.append("v2 faqat yillik daromad VA max pasayish yoki Sharpe bo'yicha ham yaxshi bo'lsa, uni yoqing (SCORING=v2).")
    return "\n".join(rows)


def grid_report(panel: Panel, base: Params, scores: List[float]) -> str:
    rows = [f"[{base.scoring}] MIN_SCORE | savdo | yutuq% |   PF  | yillik% | max pasayish%"]
    for sc in scores:
        prm = Params(**{**base.__dict__, "min_score": sc})
        res = simulate(panel, prm)
        s, t = curve_stats(res.equity), trade_stats(res.trades)
        rows.append(
            f"{sc:9.0f} | {t['count']:5d} | {t['win_rate']:6.1f} | {t['pf']:5.2f} | {s['cagr']:+7.1f} | {s['max_dd']:7.1f}"
        )
    rows.append("Diqqat: eng yaxshi qatorni tanlash — moslashtirish (overfitting) xavfi; qo'shni qiymatlar ham yaxshi bo'lishi kerak.")
    return "\n".join(rows)


def send_to_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids = scanner.resolve_target_chat_ids()
    if not token or not chat_ids:
        print("Telegram sozlanmagan, hisobot faqat logda.")
        return
    body = f"<b>📊 Backtest natijasi</b>\n<pre>{html.escape(text[:3800])}</pre>"
    for cid in chat_ids:
        try:
            resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": cid, "text": body, "parse_mode": "HTML"},
                timeout=20,
            )
            if not resp.ok:
                print(f"Telegram xatosi ({resp.status_code}): {resp.text[:200]}")
        except requests.RequestException as e:
            print(f"Telegram xatosi: {e}")


# --------------------------------------------------------------------------- #
# Ma'lumot
# --------------------------------------------------------------------------- #
def demo_price_map(n_days: int = 1300, n_stocks: int = 40, seed: int = 11) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-10", periods=n_days)
    out: Dict[str, pd.DataFrame] = {}
    names = list(INDEX_TICKERS) + [f"S{i:02d}" for i in range(n_stocks)]
    for idx, t in enumerate(names):
        drift = 0.0004 if t in INDEX_TICKERS else rng.normal(0.0005, 0.0006)
        vol = 0.011 if t in INDEX_TICKERS else rng.uniform(0.013, 0.025)
        close = 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, n_days)))
        open_p = close * (1 + rng.normal(0, vol / 3, n_days))
        high = np.maximum(open_p, close) * (1 + np.abs(rng.normal(0, vol / 2, n_days)))
        low = np.minimum(open_p, close) * (1 - np.abs(rng.normal(0, vol / 2, n_days)))
        volume = rng.integers(1_500_000, 8_000_000, n_days).astype(float)
        out[t] = pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)
    return out


def load_real_prices(universe: str, sector: str, years: int) -> Tuple[Dict[str, pd.DataFrame], str]:
    tickers, sec_key = scanner.load_universe(universe, sector)
    fetch = sorted(set(tickers) | set(INDEX_TICKERS))
    print(f"{len(tickers)} ta aksiya + SPY/QQQ, {years} yillik ma'lumot yuklanmoqda...")
    price_map = scanner.download_prices_batched(fetch, period=f"{years}y", min_rows=300)
    label = f"{universe} ({scanner.SECTOR_LABELS_UZ.get(sec_key, sec_key)}), {len(price_map) - 2} ta aksiya"
    return price_map, label


def main() -> None:
    ap = argparse.ArgumentParser(description="Swing skrinerning portfel backtesti")
    ap.add_argument("--demo", action="store_true", help="Internetsiz, sun'iy ma'lumotda")
    ap.add_argument("--years", type=int, default=int(os.getenv("BT_YEARS", "5")))
    ap.add_argument("--universe", default=os.getenv("UNIVERSE", "all"))
    ap.add_argument("--sector", default=os.getenv("SECTOR_FILTER", "all"))
    ap.add_argument(
        "--min-score",
        type=float,
        default=float(os.environ["BT_MIN_SCORE"]) if os.getenv("BT_MIN_SCORE", "").strip() else None,
        help="Minimal ball. Berilmasa, ball tizimining standarti: v1=60, v2=V2_MIN_SCORE, v5=65",
    )
    ap.add_argument("--top-n", type=int, default=int(os.getenv("TOP_N", "10")))
    ap.add_argument("--capital", type=float, default=float(os.getenv("CAPITAL", "10000")))
    ap.add_argument("--risk-pct", type=float, default=float(os.getenv("RISK_PCT", "1.5")))
    ap.add_argument("--max-portfolio-risk", type=float, default=float(os.getenv("MAX_PORTFOLIO_RISK_PCT", "6")))
    ap.add_argument("--commission-pct", type=float, default=float(os.getenv("BT_COMMISSION_PCT") or os.getenv("COMMISSION_PCT") or "0.1"))
    ap.add_argument("--legacy-engine", action="store_true",
                    help="Eski qoidalar: dona bo'yicha likvidlik, xarajat/risk tekshiruvisiz (taqqoslash uchun)")
    ap.add_argument("--grid", action="store_true", help="MIN_SCORE 60..80 ni solishtirish")
    ap.add_argument("--scoring", default=os.getenv("SCORING", "v1"), choices=["v1", "v2", "v5"])
    ap.add_argument("--compare", action="store_true", help="v1 va v2 ball tizimlarini solishtirish")
    ap.add_argument("--telegram", action="store_true", help="Natijani Telegram'ga yuborish")
    ap.add_argument("--out", default="backtest_natija", help="Natija papkasi")
    args = ap.parse_args()

    if args.demo:
        price_map, label = demo_price_map(), "DEMO (sun'iy ma'lumot)"
    else:
        price_map, label = load_real_prices(args.universe.lower(), args.sector.lower(), args.years)
    if "SPY" not in price_map:
        raise SystemExit("SPY ma'lumoti yuklanmadi, backtest qilib bo'lmaydi.")

    min_score, min_src = resolve_min_score(args.scoring, args.min_score)
    params = Params(
        capital=args.capital,
        risk_pct=args.risk_pct / 100.0,
        max_portfolio_risk_pct=args.max_portfolio_risk / 100.0,
        min_score=min_score,
        top_n=args.top_n,
        commission_pct=args.commission_pct / 100.0,
        scoring=args.scoring,
    )
    if args.legacy_engine:
        cfg = engine.LEGACY
        params = replace(params, entry_day_check=False, bot_parity=False)
    else:
        cfg = engine.EngineConfig.from_env(commission_env="BT_COMMISSION_PCT", slippage_env="BT_SLIPPAGE_PCT")
        params = replace(params, min_commission=cfg.costs.min_commission, slippage_pct=cfg.costs.slippage_pct,
                         fractional=cfg.fractional, max_cost_risk=cfg.max_cost_risk, risk_includes_costs=True)
    panel = build_panel(price_map, cfg)
    res = simulate(panel, params)
    report = (format_report(res, label) + "\n\n" + effective_params_text(params, min_src)
              + "\nDvigatel: " + ("ESKI (taqqoslash)" if args.legacy_engine else cfg.describe()))
    if res.skipped:
        report += "\nO'tkazib yuborilgan savdolar: " + ", ".join(f"{k} {v}" for k, v in res.skipped.items())
    if args.compare:
        report += "\n\nV1/V2/V5 FAQAT TEXNIK SOLISHTIRISH (fundamental/news/halal tarixiy filtrlari yo‘q):\n" + compare_report(panel, params)
    if args.grid:
        report += "\n\n" + grid_report(panel, params, [60, 65, 70, 75, 80])
    print(report)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hisobot.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    pd.DataFrame([t.__dict__ for t in res.trades]).to_csv(os.path.join(args.out, "savdolar.csv"), index=False)
    pd.DataFrame({"strategiya": res.equity, "spy": res.spy_equity}).to_csv(os.path.join(args.out, "kapital.csv"))
    print(f"\nNatijalar: {args.out}/ (hisobot.txt, savdolar.csv, kapital.csv)")

    if args.telegram:
        send_to_telegram(report)


if __name__ == "__main__":
    main()
