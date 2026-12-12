import numpy as np
import pandas as pd
from conditional_forecast import forecasts, _predict
from types import SimpleNamespace
import watchlist

def market():
    rng = np.random.default_rng(20261212)
    dates = pd.bdate_range(end="2026-12-11", periods=1250)
    s = 100*np.exp(np.cumsum(rng.normal(.0002,.01,len(dates))))
    c = 100*np.exp(np.cumsum(rng.normal(.0004,.02,len(dates))))
    return pd.DataFrame({"Close":c},index=dates),pd.DataFrame({"Close":s},index=dates)

def test_conditional_model_all_horizons_and_future_exclusion():
    c,s = market()
    day = "2026-12-11"
    p = forecasts(c,s,day)
    assert set(p) == {5,15,60}
    for h,r in p.items():
        assert r["low"] <= r["estimate"] <= r["high"]
        assert r["eval_n"] < r["train_n"]
        assert r["mae"] >= 0 and r["baseline_mae"] >= 0
        if r["eval_n"] < 8:
            assert not r["better_baseline"]
    future = pd.DataFrame({"Close":[1e9]},index=pd.to_datetime(["2026-12-14"]))
    assert forecasts(pd.concat([c,future]),pd.concat([s,future]),day) == p

def test_missing_and_bad_data_are_not_valid_predictions():
    c,s=market()
    assert forecasts(c.iloc[:-1],s,"2026-12-11") == {}
    assert forecasts(c,s,"2026-12-12") == {}
    assert forecasts(c.tail(30),s.tail(30),"2026-12-11") == {}
    assert _predict(np.ones((2,5)),np.ones(2),np.ones(5)) is None

def test_constant_returns_and_model_display():
    c,s=market()
    c["Close"]=100.
    s["Close"]=100.
    p=forecasts(c,s,"2026-12-11")
    assert all(r["estimate"]==0 and r["mae"]==0 and not r["better_baseline"] for r in p.values())
    candidate=SimpleNamespace(ticker="ABC",price_date="2026-12-11",news_status="empty")
    out=watchlist.build_research_messages([candidate],{"ABC":c,"SPY":s},{},{})
    assert all(len(m)<=3500 for m in out)
    txt=" ".join(out)
    assert "5 sessiya" in txt and "15 sessiya" in txt and "60 sessiya" in txt
    assert "ustunligi tasdiqlanmagan" in txt and "Savdo uchun tasdiqlanmagan" in txt
