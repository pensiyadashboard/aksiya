"""Umumiy savdo dvigateli: xarajatlar, likvidlik, hajm, buyurtma bajarilishi va chiqish qoidalari.

Bitta qoidalar to'plami uch joyda ishlatiladi:
- backtest.simulate (portfel backtesti),
- analysis_v5.historical_v5 (Telegram'dagi "Tarix" ko'rsatkichi),
- paper_journal.update_outcomes (paper jurnal).

Toza funksiyalar: tarmoq, fayl va global holat yo'q. Parametrlar muhit o'zgaruvchilaridan
`EngineConfig.from_env()` orqali o'qiladi va hisobotda ko'rsatiladi.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    v = float(raw)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} manfiy bo'lmagan son bo'lishi kerak: {raw!r}")
    return v


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "ha"):
        return True
    if raw in ("0", "false", "no", "yo'q"):
        return False
    raise ValueError(f"{name} true/false bo'lishi kerak: {raw!r}")


# --------------------------------------------------------------------------- #
# Xarajatlar
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Costs:
    commission_pct: float = 0.001  # har tomonga, ulush (0.001 = 0.1%)
    min_commission: float = 0.0  # buyurtma boshiga minimal komissiya, $
    slippage_pct: float = 0.0  # har tomonga, ulush

    def commission(self, price: float, shares: float) -> float:
        """Bitta buyurtma komissiyasi ($). 0 dona = 0."""
        if shares <= 0:
            return 0.0
        return max(self.min_commission, price * shares * self.commission_pct)

    def buy_price(self, price: float) -> float:
        return price * (1 + self.slippage_pct)

    def sell_price(self, price: float) -> float:
        return price * (1 - self.slippage_pct)

    def round_trip(self, entry: float, exit_: float, shares: float) -> float:
        return self.commission(entry, shares) + self.commission(exit_, shares)


# --------------------------------------------------------------------------- #
# Konfiguratsiya (egasi tasdiqlagan standartlar, 2026-12-11)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EngineConfig:
    costs: Costs = field(default_factory=Costs)
    fractional: bool = False
    min_dollar_volume: float = 20_000_000.0  # 20 kunlik o'rtacha Close*Volume
    min_share_volume: float = 0.0  # eski filtr (dona), standart o'chiq
    min_price: float = 10.0
    max_cost_risk: Optional[float] = 0.10  # (komissiya+slippage)/risk; None = tekshirilmaydi
    risk_includes_costs: bool = True  # haqiqiy risk = narx farqi + ikki tomon xarajati <= budjet

    @classmethod
    def from_env(cls, commission_env: str = "COMMISSION_PCT", slippage_env: str = "SLIPPAGE_PCT",
                 commission_default: float = 0.1, slippage_default: float = 0.05) -> "EngineConfig":
        """Skaner, paper jurnal va backtest uchun bir xil standartlar (slippage 0.05% hammasida)."""
        mcr = _env_float("MAX_COST_RISK_PCT", 10.0)
        return cls(
            costs=Costs(
                commission_pct=_env_float(commission_env, _env_float("COMMISSION_PCT", commission_default)) / 100.0,
                min_commission=_env_float("MIN_COMMISSION_USD", 0.0),
                slippage_pct=_env_float(slippage_env, _env_float("SLIPPAGE_PCT", _env_float("PAPER_SLIPPAGE_PCT", slippage_default))) / 100.0,
            ),
            fractional=_env_bool("FRACTIONAL_SHARES", False),
            min_dollar_volume=_env_float("MIN_DOLLAR_VOLUME", 20_000_000.0),
            min_share_volume=_env_float("MIN_SHARE_VOLUME", 0.0),
            min_price=_env_float("MIN_PRICE", 10.0),
            max_cost_risk=None if mcr == 0 else mcr / 100.0,
        )

    def describe(self) -> str:
        c = self.costs
        mcr = "o'chiq" if self.max_cost_risk is None else f"{self.max_cost_risk * 100:.0f}%"
        return (
            f"komissiya {c.commission_pct * 100:.2f}% (min ${c.min_commission:.2f}), slippage {c.slippage_pct * 100:.2f}%, "
            f"kasr aksiya {'ha' if self.fractional else 'yo‘q'}, likvidlik ≥ ${self.min_dollar_volume / 1e6:.0f}M/kun"
            + (f" va ≥ {self.min_share_volume:,.0f} dona" if self.min_share_volume else "")
            + f", xarajat/risk ≤ {mcr}"
        )


LEGACY = EngineConfig(costs=Costs(0.001, 0.0, 0.0), fractional=False, min_dollar_volume=0.0,
                      min_share_volume=1_000_000.0, min_price=10.0, max_cost_risk=None,
                      risk_includes_costs=False)


# --------------------------------------------------------------------------- #
# Likvidlik
# --------------------------------------------------------------------------- #
def is_liquid(close: float, share_vol_ma: float, dollar_vol_ma: float, cfg: EngineConfig) -> bool:
    """Bitta qoida skaner va backtest uchun. NaN = o'tmaydi (agar chegara > 0 bo'lsa)."""
    def ok(x: float, lim: float) -> bool:
        return lim <= 0 or (x is not None and math.isfinite(x) and x >= lim)

    return ok(close, cfg.min_price) and ok(share_vol_ma, cfg.min_share_volume) and ok(dollar_vol_ma, cfg.min_dollar_volume)


def liquid_mask(close, share_vol_ma, dollar_vol_ma, cfg: EngineConfig):
    """pandas Series uchun vektorli versiya (is_liquid bilan bir xil)."""
    m = close.fillna(0.0) >= cfg.min_price if cfg.min_price > 0 else close.notna() | close.isna()
    if cfg.min_share_volume > 0:
        m &= share_vol_ma.fillna(0.0) >= cfg.min_share_volume
    if cfg.min_dollar_volume > 0:
        m &= dollar_vol_ma.fillna(0.0) >= cfg.min_dollar_volume
    return m


# --------------------------------------------------------------------------- #
# Hajm
# --------------------------------------------------------------------------- #
def floor_shares(x: float, fractional: bool) -> float:
    if not math.isfinite(x) or x <= 0:
        return 0
    if fractional:
        return math.floor(x * 10_000) / 10_000
    return int(x)


def fee_risk(entry: float, stop: float, shares: float, costs: Costs, slip_on_entry: bool = True) -> float:
    """Stopda yopilganda xarajatlar ($): kirish va chiqish komissiyasi + slippage.
    slip_on_entry=False: entry allaqachon slippage bilan (haqiqiy fill)."""
    slip = ((entry if slip_on_entry else 0.0) + stop) * costs.slippage_pct * shares
    return costs.commission(entry, shares) + costs.commission(stop, shares) + slip


def exit_cost(stop: float, shares: float, costs: Costs) -> float:
    """Ochiq pozitsiyani stopda yopishning qolgan xarajati ($): chiqish komissiyasi + slippage.
    Kirish komissiyasi allaqachon to'langan, shuning uchun ochiq risk hisobiga kirmaydi."""
    return costs.commission(stop, shares) + stop * costs.slippage_pct * shares if shares > 0 else 0.0


def order_reserve(entry: float, stop: float, market: bool, costs: Costs, gap_reserve: float = 0.02) -> Tuple[float, float]:
    """Bir dona uchun ajratiladigan (pul, risk) zaxirasi — paper jurnal va backtest uchun bitta qoida.
    Market buyurtmada ochilish gapi uchun qo'shimcha zaxira (gap_reserve). Minimal komissiya buyurtma
    boshiga bo'lgani uchun bu yerda emas: bajarilishda size_position zaxiraga sig'diradi."""
    worst = entry * (1 + costs.slippage_pct + (gap_reserve if market else 0.0))
    cash = worst * (1 + costs.commission_pct)
    risk = max(worst - stop, 0.01) + (worst + stop) * costs.commission_pct + stop * costs.slippage_pct
    return cash, risk


def size_position(entry: float, stop: float, risk_budget: float, cash_available: float,
                  cfg: EngineConfig, slip_on_entry: bool = True) -> Tuple[float, str]:
    """(dona, sabab). Dona: risk budjeti va naqd pulga sig'adigan eng katta son (xarajatlar bilan).

    Sabab bo'sh bo'lmasa, dona 0: savdo o'tkazib yuboriladi.
    Haqiqiy risk (narx farqi + ikki tomon komissiyasi) budjetdan oshmaydi.
    """
    c = cfg.costs
    risk_ps = entry - stop
    if not (math.isfinite(entry) and math.isfinite(stop)) or entry <= 0 or risk_ps <= 0:
        return 0, "risk darajalari noto'g'ri"

    def cost(n: float) -> float:
        return fee_risk(entry, stop, n, c, slip_on_entry)

    def total_risk(n: float) -> float:
        return n * risk_ps + (cost(n) if cfg.risk_includes_costs else 0.0)

    def cash_need(n: float) -> float:
        return n * entry + c.commission(entry, n)

    pct_cost_ps = ((entry + stop) * c.commission_pct + ((entry if slip_on_entry else 0.0) + stop) * c.slippage_pct
                   if cfg.risk_includes_costs else 0.0)
    if cfg.fractional:
        shares = floor_shares(min(risk_budget / (risk_ps + pct_cost_ps), cash_available / (entry * (1 + c.commission_pct))), True)
    else:  # // — eski hisob bilan bit-bit bir xil
        shares = max(int(min(risk_budget // (risk_ps + pct_cost_ps), cash_available // (entry * (1 + c.commission_pct)))), 0)
    # Minimal komissiya tufayli budjetdan oshsa, sig'guncha kamaytiramiz (ikkilik qidiruv).
    if shares > 0 and (total_risk(shares) > risk_budget + 1e-9 or cash_need(shares) > cash_available + 1e-9):
        lo, hi = 0.0, float(shares)
        for _ in range(60):
            mid = (lo + hi) / 2
            if total_risk(mid) <= risk_budget + 1e-9 and cash_need(mid) <= cash_available + 1e-9:
                lo = mid
            else:
                hi = mid
        shares = floor_shares(lo, cfg.fractional)
        while shares > 0 and (total_risk(shares) > risk_budget + 1e-9 or cash_need(shares) > cash_available + 1e-9):
            shares = floor_shares(shares - (0.0001 if cfg.fractional else 1), cfg.fractional)
    if shares <= 0:
        return 0, "risk/kapital budjeti 1 donaga yetmaydi"
    if cfg.max_cost_risk is not None and cost(shares) > cfg.max_cost_risk * shares * risk_ps:
        return 0, f"xarajat riskning {cost(shares) / (shares * risk_ps) * 100:.0f}% i (chegara {cfg.max_cost_risk * 100:.0f}%)"
    return shares, ""


# --------------------------------------------------------------------------- #
# Buyurtma bajarilishi va chiqish qoidalari
# --------------------------------------------------------------------------- #
def limit_fill(limit: float, o: float, low: float) -> Optional[float]:
    """Limit buyurtma: past ≤ limit bo'lsa min(ochilish, limit); aks holda None."""
    if low is None or math.isnan(low) or low > limit:
        return None
    return min(o, limit) if (o is not None and not math.isnan(o)) else limit


def buy_fill(raw: float, costs: Costs, limit: Optional[float] = None) -> float:
    """Kirish narxi (slippage bilan). Limit buyurtma hech qachon limitdan qimmat bajarilmaydi:
    slippage faqat limitgacha yomonlashtiradi (min(raw*(1+s), limit)). Komissiya alohida."""
    p = costs.buy_price(raw)
    return min(p, limit) if limit is not None else p


def exit_fill(raw: float, reason: str, target: float, costs: Costs) -> float:
    """Chiqish narxi (slippage bilan). Maqsad — sotish limiti: maqsaddan arzon bajarilmaydi
    (max(raw*(1-s), maqsad)). Stop/breakeven/muddat — market: to'liq slippage."""
    p = costs.sell_price(raw)
    return max(p, target) if reason.startswith("maqsad") else p


@dataclass
class OpenTrade:
    entry: float
    stop: float
    target: float
    be_trigger: float
    active_stop: float = float("nan")
    held: int = 0

    def __post_init__(self) -> None:
        if math.isnan(self.active_stop):
            self.active_stop = self.stop


def step_exit(t: OpenTrade, o: float, h: float, low: float, c: float, first_day: bool, max_hold: int,
              last_bar: bool = False, target_on_entry_day: bool = False,
              entry_at_open: bool = True, gap_target_first: bool = True) -> Optional[Tuple[float, str]]:
    """Bitta kunlik shamni qo'llaydi. Chiqish bo'lsa (narx, sabab), aks holda None.

    Tartib: ochilishda gap stop -> ochilishda gap maqsad (ochilish kunning birinchi narxi) -> sham ichida
    stop -> sham ichida maqsad (noaniq: stop avval, konservativ) -> breakeven (keyingi shamdan) -> muddat.
    Kirish kuni: ochilish = kirish, shuning uchun gap tekshirilmaydi; maqsad standart bo'yicha
    keyingi kundan (target_on_entry_day=True — eski historical_v5 xatti-harakati).

    Kirish kunidagi xronologiya (sham ichida tartib noma'lum, shuning uchun eng yomoni olinadi):
    - market (ochilishda kirish): kunning pasti kirishdan KEYIN bo'lgan deb hisoblanadi -> stop shu kuni.
    - limit (kun ichida bajarilgan, entry_at_open=False): pasti fill'dan keyin deb hisoblanadi (stop shu
      kuni), lekin kun yuqorisi fill'dan OLDIN bo'lgan bo'lishi mumkin -> breakeven shu kuni ko'tarilmaydi,
      maqsad ham olinmaydi.
    """
    if not first_day and o <= t.active_stop:
        return o, "stop (gap)"
    # Ochilish — kunning birinchi narxi: ochilishda maqsaddan yuqori bo'lsa, savdo shu yerda yopiladi,
    # keyingi kun ichidagi past (stop) undan KEYIN bo'ladi. gap_target_first=False — eski tartib
    # (historical_v5 signal balli o'zgarmasligi uchun va LEGACY backtest).
    if gap_target_first and not first_day and o >= t.target:
        return o, "maqsad (gap)"
    if low <= t.active_stop:
        return t.active_stop, ("stop" if t.active_stop < t.entry else "breakeven")
    if not first_day and o >= t.target:
        return o, "maqsad (gap)"
    if (not first_day or target_on_entry_day) and h >= t.target:
        return t.target, "maqsad"
    if h >= t.be_trigger and (not first_day or entry_at_open):
        t.active_stop = max(t.active_stop, t.entry)
    t.held += 1
    if t.held >= max_hold or last_bar:
        return c, "muddat"
    return None
