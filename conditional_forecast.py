"""Read-only experimental conditional forecasts. No trade or order integration.

Fixed nearest-neighbour model on price-derived features, with chronological
non-overlapping evaluation. Current constituents and adjusted prices may bias
historical results. This is not a validated cross-sectional trading strategy.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

HORIZONS = (5, 15, 60)
MIN_TRAIN = 10
MIN_EVAL = 8

def _aligned(frame, spy, asof):
    try:
        c = frame["Close"].loc[:asof].astype(float)
        s = spy["Close"].loc[:asof].astype(float)
        if not c.index.is_unique or not s.index.is_unique:
            return None
        c, s = c.sort_index().align(s.sort_index(), join="right")
        if not len(s) or str(s.index[-1].date()) != str(asof):
            return None
        # Missing sessions must not compress time or become zero returns.
        data = pd.DataFrame({"c": c, "s": s})
        return data.where(np.isfinite(data) & (data > 0))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None

def _features(data):
    c, s = data.c, data.s
    ret = c.pct_change(fill_method=None)
    return np.column_stack([
        (c/c.shift(5)-s/s.shift(5))*100,
        (c/c.shift(20)-s/s.shift(20))*100,
        (c/c.shift(60)-s/s.shift(60))*100,
        (c/c.rolling(50).mean()-1)*100,
        ret.rolling(20).std()*100,
    ])

def _predict(x, y, query):
    if len(y) < MIN_TRAIN or not np.isfinite(query).all():
        return None
    scale = np.maximum(x.std(axis=0), 1e-6)
    distance = np.sum(((x-query)/scale)**2, axis=1)
    k = min(len(y), max(5, int(math.sqrt(len(y)))))
    near = y[np.argsort(distance, kind="stable")[:k]]
    return float(np.median(near)), float(np.quantile(near,.1)), float(np.quantile(near,.9))

def forecasts(frame, spy, asof):
    data = _aligned(frame, spy, asof)
    if data is None or len(data) < 100:
        return {}
    f = _features(data)
    c = data.c.to_numpy()
    out = {}
    last = len(c)-1
    for h in HORIZONS:
        # Training samples end at or before decision time. Non-overlapping
        # observations anchored to the latest completed market session.
        rows = []
        for i in range(last-h, 59, -h):
            if (np.isfinite(f[i]).all() and np.isfinite(c[i:i+h+1]).all()):
                rows.append((i, (c[i+h]/c[i]-1)*100))
        rows.reverse()
        if len(rows) < MIN_TRAIN or not np.isfinite(f[last]).all():
            continue
        idx = np.array([i for i,y in rows])
        y = np.array([y for i,y in rows])
        x = f[idx]
        # Each evaluation prediction only uses observations that have matured.
        # Evaluate last third; at least eight non-overlapping tests required
        # before calling even the internal diagnostic favourable.
        errors, baseline, hits = [], [], []
        start = max(MIN_TRAIN, 2*len(y)//3)
        for j in range(start,len(y)):
            allowed = idx[:j]+h <= idx[j]
            tx, ty = x[:j][allowed], y[:j][allowed]
            p = _predict(tx,ty,x[j])
            if p is None:
                continue
            errors.append(abs(p[0]-y[j]))
            baseline.append(abs(float(np.median(ty))-y[j]))
            hits.append((p[0]>0)==(y[j]>0))
        p = _predict(x,y,f[last])
        if p is None:
            continue
        mae = float(np.mean(errors)) if errors else None
        base_mae = float(np.mean(baseline)) if baseline else None
        out[h] = {"estimate":p[0], "low":p[1], "high":p[2],
                  "train_n":len(y), "eval_n":len(errors), "mae":mae,
                  "baseline_mae":base_mae,
                  "direction_hit":float(np.mean(hits))*100 if hits else None,
                  "better_baseline":bool(len(errors)>=MIN_EVAL and mae < base_mae)}
    return out
