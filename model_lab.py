"""Independent forward paper portfolios. No broker or Telegram credentials."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

COST = .002
K = 5
H = (3,5,10,15)


def trade(bars, risk):
    if not len(bars) or not np.isfinite(bars[0,0]) or bars[0,0]<=0:
        return 0., "no_open"
    entry = bars[0,0]
    stop, goal = entry*(1-risk), entry*(1+2*risk)
    for op,hi,lo,cl in bars:
        if not np.isfinite([op,hi,lo,cl]).all() or min(op,hi,lo,cl)<=0:
            return -1., "missing"
        if op<=stop:
            return op/entry-1-COST,"gap"
        if op>=goal:
            return goal/entry-1-COST,"target"
        if lo<=stop:
            return -risk-COST,"stop"
        if hi>=goal:
            return 2*risk-COST,"target"
    return cl/entry-1-COST,"time"


def summary(vals):
    a=np.asarray(vals)
    nav=np.cumprod(np.r_[1.,1+a])
    return nav[-1]-1, (nav/np.maximum.accumulate(nav)-1).min(), (a>0).mean()


def factors(c,v,hi,lo,spy):
    ret=c.pct_change(fill_method=None)
    vol=ret.rolling(20).std()
    atr=((hi.combine(c.shift(),np.maximum)-lo.combine(c.shift(),np.minimum))/c).rolling(14).mean()
    risk=(1.5*atr).clip(.02,.06)
    dol=(c*v).rolling(20).median()
    ok=((c>=10)&(dol>=50e6)&(v>0)&(atr<.055)&(vol<.045)&
        (ret.abs().rolling(60).max()<.20)&(c.rolling(252).count()==252))
    feats=[c/c.shift(k)-1 for k in (1,3,5,10,20,60,120)]
    feats.extend([vol,atr,c/c.rolling(50).mean()-1,c/c.rolling(60).max()-1,
                  (v/v.rolling(20).mean()).clip(0,6),np.log(dol.clip(lower=1)),
                  (c/c.shift(20)).sub(spy/spy.shift(20),axis=0)])
    x=np.stack([a.to_numpy(dtype=np.float32) for a in feats],axis=-1)
    return x,ok.to_numpy() & np.isfinite(x).all(axis=2),risk.to_numpy()


def models(x,y):
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor
    algos=[LGBMRegressor(n_estimators=65,num_leaves=12,min_child_samples=120,
                         learning_rate=.05,random_state=42,n_jobs=2,verbosity=-1),
           CatBoostRegressor(iterations=65,depth=4,learning_rate=.06,random_seed=42,
                             thread_count=2,verbose=False,allow_writing_files=False)]
    return [m.fit(x,np.clip(y,-.15,.15)) for m in algos]


def leaders(pred, ids):
    order=np.argsort(-pred,kind="stable")[:K]
    return ids[order]


def selective(ids, predictions, trend, allowed):
    if not allowed:
        return ids[:0]
    a,b=predictions[:2]
    keep=(a>0)&(b>0)&(trend>0)
    return leaders(np.minimum(a,b)[keep],ids[keep])


def run(c,o,v,hi,lo,spy,spyopen):
    x,ok,risk=factors(c,v,hi,lo,spy)
    bars=np.stack([a.to_numpy() for a in (o,hi,lo,c)],axis=-1)
    dates=c.index
    end=len(c)-1
    lines=["AQSh • virtual sinov • "+str(dates[-1].date()),
           "Har muddat alohida. 5 ta teng ulush, keyingi ochilish. Xarajat 0.20%.",
           "Stop 1.5 × o‘rtacha kunlik diapazon (2–6%), maqsad stop masofasining 2 baravari.",
           "Bir kunda ikkalasi tegsa stop birinchi. Natija yig‘ma, pasayish davr oxirlari bo‘yicha.",
           "SPY ayni sanalarda kirib chiqadi. Joriy listing, tarixdan chiqib ketgan aksiyalar yetishmaydi.",
           "Bu virtual kuzatuv. V5, yangiliklar va halollik filtrlari bu tajribaga kirmaydi."]
    if "SMJF" in c and pd.Timestamp("2026-08-26") in dates:
        i=c.columns.get_loc("SMJF")
        t=dates.get_loc("2026-08-26")
        print("SMJF audit",bars[t+1:t+4,i],risk[t,i],ok[t,i])
    regime=((spy>spy.rolling(200).mean()) & (spy>spy.rolling(50).mean())).to_numpy()
    lines.append("Tanlab • SPY 50 va 200 kunlik o‘rtachadan yuqori, 60 kunlik o‘sish va ikki model bahosi musbat. Bo‘sh ulushlar naqd, foizsiz. Bu qoida birinchi natijalar ko‘rilgach qo‘shildi.")
    ledger=[]
    if Path("previous.md").exists():
        prev=Path("previous.md").read_text()
        ledger=json.loads(prev.split("<!--LEDGER ")[1].split(" -->")[0])
    rows=[]
    for h in H:
        start=end-(504//h)*h
        algos=None
        names=["LightGBM","CatBoost","Trend","Tanlab","SPY"]
        perf={name:[] for name in names}
        active=0
        for t in range(start,end+1,h):
            if algos is None or t-refit>=126 or t==end:
                refit=t
                rng=np.random.default_rng(13+h)
                samples=[]
                for j in range(t-h,max(251,t-756),-h):
                    ids=np.flatnonzero(ok[j])
                    if len(ids):
                        for i in rng.choice(ids,min(len(ids),180),replace=False):
                            z,reason=trade(bars[j+1:j+h+1,i],risk[j,i])
                            if reason not in ("missing","no_open"):
                                samples.append((j,i,z))
                if len(samples)<500:
                    raise ValueError("Insufficient training history")
                a,b,y=map(np.asarray,zip(*samples))
                algos=models(x[a,b],y)
            ids=np.flatnonzero(ok[t])
            if len(ids)<K:
                raise ValueError("Insufficient liquid universe")
            preds=[m.predict(x[t,ids]) for m in algos]+[x[t,ids,5]]
            baskets=[leaders(pred,ids) for pred in preds]+[selective(ids,preds,x[t,ids,5],regime[t])]
            for name,selected in zip(names,baskets):
                if name=="Tanlab" and t<end and len(selected):
                    active+=1
                if t==end:
                    if not any(e[:3]==[str(dates[t].date()),h,name] for e in ledger):
                        ledger.append([str(dates[t].date()),h,name,
                            [[c.columns[i],round(float(risk[t,i]),6)] for i in selected]])
                    continue
                results=[trade(bars[t+1:t+h+1,i],risk[t,i]) for i in selected]
                perf[name].append(sum(r for r,_ in results)/K)
                for i,(r,reason) in zip(selected,results):
                    rows.append([dates[t],h,name,c.columns[i],r,reason])
            if t<end:
                perf["SPY"].append(spy.iloc[t+h]/spyopen.iloc[t+1]-1-COST)
        lines.append(f"\n{h} kun • {len(perf['SPY'])} davr • {dates[start].date()} – {dates[end].date()}")
        lines.append(f"Tanlab • {active} faol davr")
        for name,values in perf.items():
            net,dd,hit=summary(values)
            mid=len(values)//2
            first,second=[summary(a)[0] for a in (values[:mid],values[mid:])]
            lines.append(f"{name} • {net:+.2%} • pasayish {dd:.2%} • foydali davrlar {hit:.0%} • ikki yarim {first:+.1%} / {second:+.1%}")
    lines.append("\nOldindan qayd etilgan virtual kuzatuv • yakunlangan guruhlar")
    today=str(dates[-1].date())
    for h in H:
        for name in names[:4]:
            done=[]
            for day,hold,model,picks in ledger:
                if hold!=h or model!=name or pd.Timestamp(day) not in dates:
                    continue
                j=dates.get_loc(day)
                if j+h>end:
                    continue
                done.append(sum([trade(bars[j+1:j+h+1,c.columns.get_loc(sym)],dist)[0]
                                     if sym in c else -1. for sym,dist in picks])/K)
            lines.append(f"{h} kun • {name} • {len(done)} guruh"+(f" • o‘rtacha {np.mean(done):+.2%}" if done else " • muddat kutilmoqda"))
    lines.append("\nBugungi virtual ro‘yxat • avtomatik xarid yo‘q")
    for day,hold,model,picks in ledger:
        if day==today and model=="Tanlab":
            lines.append(f"{hold} kun • "+(", ".join(s for s,_ in picks) or "Naqd"))
    pd.DataFrame(rows,columns=["date","days","model","ticker","net","exit"]).to_csv("lab.csv",index=False)
    print("\n".join(lines))
    ledger=[e for e in ledger if pd.Timestamp(e[0])>=dates[-253]]
    Path("LAB.md").write_text("# Model sinovi\n\n~~~\n"+"\n".join(lines)+"\n~~~\n\n<!--LEDGER "+json.dumps(ledger)+" -->\n")


def main():
    import scanner, us_equities
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import exchange_calendars as xc
    now = datetime.now(ZoneInfo("America/New_York"))
    cal = xc.get_calendar("XNYS")
    day = pd.Timestamp(now.date()) - pd.Timedelta(days=int(now.hour < 17))
    last = cal.date_to_session(day, direction="previous")
    dates = cal.sessions[cal.sessions <= last][-1200:].tz_localize(None)
    companies = {}
    exchanges = us_equities.directory(companies)
    names = sorted(exchanges)
    data = scanner.download_prices_batched(["SPY", "QQQ"] + names, period="5y", min_rows=1)
    missed = sorted(set(names) - data.keys())
    if 0 < len(missed) <= len(names)*.25:
        data.update(scanner.download_prices_batched(missed, period="5y", min_rows=1, attempts=1))
    for df in data.values():
        df.index = df.index.tz_localize(None).normalize()
    if "SPY" not in data or dates[-1] not in data["SPY"].index:
        raise ValueError("SPY yopilish narxi eskirgan")
    spy = data["SPY"].Close.reindex(dates)
    def panel(col):
        return pd.DataFrame({s: data[s][col] for s in names if s in data}, index=dates)
    c, o, v = map(panel, ("Close", "Open", "Volume"))
    c, o = c.where(c > 0), o.where(o > 0)
    coverage = us_equities.audit(names, exchanges, c, v)
    print(coverage, flush=True)
    n = c.iloc[-1].count()
    if n < max(300, len(names)*.75):
        raise ValueError(f"Qamrov past {n}/{len(names)}")
    run(c,o,v,panel("High"),panel("Low"),spy,data["SPY"].Open.reindex(dates))


if __name__ == "__main__":
    main()
