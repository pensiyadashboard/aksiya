import numpy as np
import pytest
from model_lab import summary, trade, leaders, COST


def test_stop_first_and_target():
    assert trade(np.array([[100,120,90,100]]),.04)==(-.04-COST,"stop")
    assert trade(np.array([[100,110,99,108]]),.04)==(.08-COST,"target")


def test_gap_cost_and_time():
    value,reason=trade(np.array([[100,101,99,100],[80,90,70,88]]),.04)
    assert reason=="gap" and value==pytest.approx(-.20-COST)
    assert trade(np.array([[100,101,99,100]]),.04)==(-COST,"time")


def test_missing_exit_is_not_free_profit():
    assert trade(np.array([[100,101,99,np.nan]]),.04)==(-1.,"missing")
    assert trade(np.array([[np.nan,101,99,100]]),.04)==(0.,"no_open")


def test_portfolio_math_and_leaders():
    assert summary([.1,-.1])==pytest.approx((-.01,-.1,.5))
    assert leaders(np.arange(8),np.arange(8)).tolist()==[7,6,5,4,3]


def test_cash_when_models_disagree_or_market_weak():
    from model_lab import selective
    ids=np.array([2,4,6,8])
    pred=[np.array([.02,-.01,.03,.02]),np.array([.01,.02,-.01,.04])]
    trend=np.array([.2,.2,.2,-.1])
    assert selective(ids,pred,trend,True).tolist()==[2]
    assert not selective(ids,pred,trend,False).size
