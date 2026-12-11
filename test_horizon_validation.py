import pytest
from horizon_validation import window, training_indices, realized_return, HORIZONS

@pytest.mark.parametrize("h", HORIZONS)
def test_no_future_training_labels(h):
    assert training_indices(range(100), h, 80) == tuple(range(80-h))
    assert window(10,h).entry == 11

def test_next_open_and_cost():
    assert realized_return([1,100,100],[1,110,120],0,1) == pytest.approx(.1)
    assert realized_return([1,100],[1,110],0,1,10) < .1

def test_unmatured_and_bad_price():
    assert realized_return([1,100],[1,110],0,3) is None
    assert realized_return([1,0],[1,110],0,1) is None

def test_invalid_cost():
    with pytest.raises(ValueError):
        realized_return([1,100],[1,110],0,1,-1)
