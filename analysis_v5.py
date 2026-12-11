"""V5 scoring. Missing inputs do not imply good quality."""
import math, os, json, re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

def finite(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None

def ramp(x,a,b):
    y=(x-a)/(b-a)
    return y.clip(0,1) if hasattr(y,"clip") else max(0,min(1,y))

def technical_v5(ind, rs, dist52):
    c=ind.Close.astype(float); h=ind.High.astype(float); l=ind.Low.astype(float); v=ind.Volume.astype(float)
    e20=ind.EMA20; e50=ind.EMA50; atr=ind.ATR14.replace(0,np.nan)
    trend=8*(c>ind.SMA200)+6*(e20>e50)+6*(e50>e50.shift(10))
    support=l.shift(1).rolling(20).min()
    resistance=h.shift(1).rolling(20).max()
    proximity=1-ramp(((c-e20)/atr).abs(),0,3)
    room=ramp((resistance-c)/atr,0,3)
    levels=5*proximity+3*ramp((c-support)/atr,0,2)+7*np.maximum(room,(c>resistance).astype(float))
    relative=15*ramp(rs,-3,8)
    obv=(np.sign(c.diff()).fillna(0)*v).cumsum()
    relv=v/v.shift(1).rolling(20).mean().replace(0,np.nan)
    volume=7*ramp(relv,0.8,1.8)+8*(obv>obv.shift(10))
    rsi=10*(1-ramp((ind.RSI14-52).abs(),5,20))
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=macd-macd.ewm(span=9,adjust=False).mean()
    macd_pts=5*(macd>0)+5*(hist>hist.shift(1))
    weekly=5*(c>c.rolling(25).mean())+5*(c.rolling(25).mean()>c.rolling(25).mean().shift(5))
    confirm=5*((c>h.shift(1))&(c>ind.Open))
    return pd.Series(trend+levels+relative+volume+rsi+macd_pts+weekly+confirm,index=ind.index).fillna(0).clip(0,100)

def fundamental_v5(f):
    x=f.extra or {}; factors=[]
    financial=f.raw_sector in {"Financial Services","Financials","Real Estate"}
    def add(value,weight,fn):
        n=finite(value)
        factors.append((weight,None if n is None else weight*fn(n)))
    pe=finite(x.get("forwardPE"))
    if pe is None or pe<=0: pe=finite(x.get("trailingPE"))
    add(pe,10,lambda n:ramp(n,60,15) if n>0 else 0)
    add(x.get("earningsGrowth"),15,lambda n:ramp(n,-.05,.25))
    add(x.get("revenueGrowth"),10,lambda n:ramp(n,0,.20))
    rev=finite(x.get("totalRevenue")); fcf=finite(x.get("freeCashflow"))
    add(fcf/rev if rev and fcf is not None and not financial else None,15,lambda n:ramp(n,0,.20))
    add(x.get("operatingMargins") if not financial else None,10,lambda n:ramp(n,.02,.25))
    add(f.debt_to_equity if not financial else None,10,lambda n:ramp(n,3,.3) if n>=0 else 0)
    add(x.get("returnOnEquity"),10,lambda n:ramp(n,.04,.20))
    peg=finite(x.get("trailingPegRatio"))
    if peg is None: peg=finite(x.get("pegRatio"))
    add(peg,5,lambda n:ramp(n,3,1) if n>0 else 0)
    add(x.get("enterpriseToEbitda") if not financial else None,5,lambda n:ramp(n,30,8) if n>0 else 0)
    eps=finite(x.get("trailingEps")); forward=finite(x.get("forwardEps"))
    add((forward/eps-1) if eps and eps>0 and forward is not None else None,10,lambda n:ramp(n,-.10,.25))
    return round(sum(p for w,p in factors if p is not None)),sum(w for w,p in factors if p is not None)

def historical_v5(ind,scores,max_hold=15,fee=.001):
    """Technical-only: next open, gaps, costs, conservative stop-first.

    Chiqish qoidalari engine.step_exit dan (backtest va paper jurnal bilan bitta). Signal balliga
    ta'sir qilmasligi uchun eski xatti-harakat saqlangan: kirish kunida maqsad ham tekshiriladi
    (target_on_entry_day=True) va ochilishdagi maqsad gapi kun ichidagi stopdan keyin tekshiriladi
    (gap_target_first=False). Bu LEGACY ko'rsatkich: backtest/paper bilan TO'LIQ teng emas.
    Buni o'zgartirish 3-bosqich qarori (v5 history_score va signal o'zgaradi).
    """
    import engine
    out=[]; i=260
    while i+max_hold<len(ind):
        if scores.iloc[i]<65 or not math.isfinite(float(ind.ATR14.iloc[i])) or ind.ATR14.iloc[i]<=0:
            i+=1; continue
        atr=float(ind.ATR14.iloc[i]); entry=float(ind.Open.iloc[i+1]); risk=1.5*atr
        if entry<=risk: i+=1; continue
        t=engine.OpenTrade(entry=entry, stop=entry-risk, target=entry+2*risk, be_trigger=entry+risk)
        exit_p=entry
        for j in range(i+1,i+max_hold+1):
            bar=ind.iloc[j]; o,h,l,c=map(float,(bar.Open,bar.High,bar.Low,bar.Close))
            ex=engine.step_exit(t,o,h,l,c,first_day=(j==i+1),max_hold=max_hold,target_on_entry_day=True,
                               gap_target_first=False)
            if ex is not None:
                exit_p=ex[0]; break
        out.append((exit_p-entry-fee*(exit_p+entry))/risk)
        i=j+1
    if not out: return 0.,0.,0
    wins=sum(x for x in out if x>0); losses=-sum(x for x in out if x<0)
    return round(100*sum(x>0 for x in out)/len(out),1),round(min(99,wins/losses),2) if losses else (99. if wins else 0.),len(out)

def data_fresh(date):
    age=(datetime.now(ZoneInfo("America/New_York")).date()-pd.Timestamp(date).date()).days
    return 0<=age<=4

def halal_status(ticker):
    """Dated external screening; no automatic religious certification."""
    try:
        row=json.loads(os.getenv("HALAL_VERIFIED_JSON","{}")).get(ticker.upper(),{})
        age=(datetime.now(timezone.utc).date()-datetime.fromisoformat(row["date"]).date()).days
        if 0<=age<=90 and str(row.get("standard","")).strip() and str(row.get("source","")).strip():
            if row.get("status")=="pass": return "Tasdiqlangan"
            if row.get("status")=="fail": return "Mos emas"
    except (ValueError,TypeError,KeyError,AttributeError): pass
    return "Noma’lum"

NEWS_CACHE = {}  # ticker -> 7 kunlik sarlavhalar (Gemini qayta so'ramasligi uchun)
NEWS_BAD = r"\b(fraud|bankruptcy|investigation|recall|downgrade|cuts guidance|profit warning|offering)\b"
NEWS_GOOD = r"\b(raises guidance|upgrade|beats estimates|new contract)\b"


def classify_news(items, now=None):
    """yfinance news ro'yxatidan (ball, izoh, holat, sarlavhalar). Holat: ok | empty | error.

    Ro'yxat tartibiga ishonilmaydi: barcha elementlar (maks. 100) sanasi bo'yicha saralanadi va
    7 kunlik eng yangi 10 ta sarlavha olinadi. Formati buzilgan element bo'lsa — error (fail-closed).
    Muvaffaqiyatli, lekin 7 kunda sanali sarlavhasi yo'q feed = "empty" (neytral 50), xavfsizlik isboti emas.
    """
    now = now or datetime.now(timezone.utc)
    if items is None:
        items = []
    if not isinstance(items, list):
        return 50.0, f"yangilik formati noto'g'ri ({type(items).__name__})", "error", []
    dated = []
    for item in items[:100]:
        if not isinstance(item, dict):
            return 50.0, "yangilik elementi formati noto'g'ri", "error", []
        content = item.get("content")
        if content is not None and not isinstance(content, dict):
            return 50.0, "yangilik elementi formati noto'g'ri", "error", []
        x = content or item
        stamp = x.get("pubDate") or x.get("providerPublishTime")
        title = x.get("title")
        if title is not None and not isinstance(title, str):
            return 50.0, "yangilik sarlavhasi formati noto'g'ri", "error", []
        try:
            dt = datetime.fromtimestamp(stamp, timezone.utc) if isinstance(stamp, (int, float)) and not isinstance(stamp, bool) else datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError, OverflowError, OSError):
            continue  # sanasiz element hisobga olinmaydi
        age = (now - dt).total_seconds() / 86400
        if 0 <= age <= 7 and title and title.strip():
            dated.append((dt, title.strip()))
    dated.sort(key=lambda p: p[0], reverse=True)
    titles = [t for _, t in dated[:10]]
    if not titles:
        return 50.0, "7 kunda sanali sarlavha yo'q (neytral, xavfsizlik isboti emas)", "empty", titles
    text = " ".join(titles).lower()
    bad = bool(re.search(NEWS_BAD, text))
    good = bool(re.search(NEWS_GOOD, text))
    return (25.0 if bad else 65.0 if good else 50.0), f"{len(titles)} sanali sarlavha; kalit-so'z filtri, mustaqil tasdiq emas", "ok", titles


def news_context(ticker, fetch=None):
    """(ball, izoh, holat). Holat: ok | empty | error.

    error = yangilikni olib bo'lmadi: noma'lum, signal faqat kuzatuv (bo'sh feed bilan aralashtirilmaydi).
    """
    try:
        if fetch is None:
            import yfinance as yf
            items = yf.Ticker(ticker).news
        else:
            items = fetch(ticker)
        if items is not None and not isinstance(items, list):
            raise TypeError(f"kutilmagan format: {type(items).__name__}")
    except Exception as e:  # noqa: BLE001 - tarmoq/format xatosi: noma'lum
        return 50.0, f"yangilik olinmadi ({type(e).__name__})", "error"
    try:
        score, note, status, titles = classify_news(items or [])
    except Exception as e:  # noqa: BLE001 - kutilmagan format: noma'lum, yiqilmaydi
        return 50.0, f"yangilik formati noto'g'ri ({type(e).__name__})", "error"
    if status == "error":
        return score, note, status
    NEWS_CACHE[ticker] = titles
    return score, note, status
