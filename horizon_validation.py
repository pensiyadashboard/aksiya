"""Research-only temporal validation primitives. Session indices, not calendar days."""
from dataclasses import dataclass
from math import isfinite

HORIZONS = (1, 3, 10, 15, 21, 63)

@dataclass(frozen=True)
class Window:
    decision: int
    entry: int
    exit: int

def window(decision: int, horizon: int) -> Window:
    if type(decision) is not int or decision < 0 or horizon not in HORIZONS:
        raise ValueError("invalid session or horizon")
    return Window(decision, decision + 1, decision + horizon)

def training_indices(decisions, horizon, test_start):
    """Only labels whose exit precedes the first test decision."""
    return tuple(d for d in decisions if window(d, horizon).exit < test_start)

def realized_return(opens, closes, decision, horizon, cost_bps=0):
    w = window(decision, horizon)
    if not isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("invalid per-side cost")
    if w.entry >= len(opens) or w.exit >= len(closes):
        return None
    a, b = opens[w.entry], closes[w.exit]
    if not all(isfinite(x) and x > 0 for x in (a,b)):
        return None
    c = cost_bps / 10000
    return b * (1-c) / (a * (1+c)) - 1
