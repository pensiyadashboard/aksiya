import numpy as np
import horizon_rules as hr


def test_ranking_respects_horizon():
    p=np.array([.51,.50])
    r=np.array([.02,.01])
    x=np.array([[0,-1,1,1,1],[0,1,-1,-1,-1]])
    for h in hr.RULES:
        assert hr.rank([0,1],p,r,x,h)[0]==0
        assert hr.rank([0,1],p,r,x,h,True)[0]==(0 if h<=5 else 1)


def test_stability_gate():
    assert not hr.compare([])[0]
    assert not hr.compare([[0,.02]]*29)[0]
    assert not hr.compare([[0,.01]]*25+[[0,-.001]]*15)[0]
    assert not hr.compare([[0,.01]]*39+[[0,-.01]])[0]
    assert hr.compare([[0,.01]]*40)[0]


def test_history_is_required():
    assert not hr.valid([(.05,0.,1)]*19)
    assert not hr.valid([(.05,.06,1)]*20)
    assert hr.valid([(.05,.01,1)]*20)
