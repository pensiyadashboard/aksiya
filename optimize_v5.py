from dataclasses import replace
from itertools import product
import argparse
import numpy as np
import pandas as pd
import backtest as b

def slice_panel(p, start, end):
    return replace(p, **{k: v[start:end] for k,v in vars(p).items() if isinstance(v,(np.ndarray,pd.DatetimeIndex))})

def evaluate(panel, params):
    r=b.simulate(panel,params)
    return {**b.curve_stats(r.equity), **b.trade_stats(r.trades)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--demo',action='store_true')
    args=ap.parse_args()
    prices=b.demo_price_map() if args.demo else b.load_real_prices('all','all',7)[0]
    p=b.build_panel(prices)
    cut=int(len(p.dates)*0.7)
    if cut<520 or len(p.dates)-cut<120:
        raise ValueError('Insufficient history')
    train=slice_panel(p,0,cut)
    test=slice_panel(p,cut-260,len(p.dates))
    base=b.Params(scoring='v5',min_score=b.default_min_score('v5'))
    rows=[]
    for score,stop,ratio,hold,bear in product([65,70,75,80,85],[1.5,2.0],[1.5,2.0],[5,10,15,20,30],[0,3]):
        prm=replace(base,min_score=score,stop_atr=stop,be_atr=stop,target_atr=stop*ratio,max_hold_days=hold,bear_max_picks=bear)
        m=evaluate(train,prm)
        rows.append((prm,m))
    eligible=[(prm,m) for prm,m in rows if m['count']>=50 and np.isfinite(m['sharpe'])]
    if not eligible:
        raise ValueError('No configuration has 50 training trades')
    winner,metrics=max(eligible,key=lambda x:x[1]['sharpe'])
    print('TRAIN END',train.dates[-1],'TEST START',p.dates[cut],'TEST END',p.dates[-1])
    print('CONFIGURATIONS',len(rows),'SELECTED',winner,'TRAIN',metrics)
    for name,prm in [('baseline',base),('selected',winner),('selected_double_cost',replace(winner,commission_pct=winner.commission_pct*2))]:
        print(name,evaluate(test,prm))
    pd.DataFrame([{**vars(prm),**m} for prm,m in rows]).to_csv('optimization_train.csv',index=False)

if __name__=='__main__':
    main()
