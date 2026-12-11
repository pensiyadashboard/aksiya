"""Tiker nomi o'zgarishlari (masalan FB -> META) bo'yicha tarixiy S&P 500 a'zoligini narx ma'lumotiga moslash.

Muammo: tarixiy a'zolik fayli (fja05680/sp500) o'sha kungi tikerni yozadi (2021 yilda "FB"), narx ma'lumoti esa
bugungi tiker bilan ("META"). Moslashtirilmasa, nomi o'zgargan, lekin indeksda qolgan kompaniya o'tmishda "a'zo
emas" bo'lib qoladi va PIT (o'sha kungi a'zolar) universe'idan noto'g'ri chiqib ketadi.

Nomzod qoidasi (tekshiriladigan, taxminsiz):
  1) a'zolik faylining ketma-ket ikki kunida eski tiker chiqqan va yangi tiker kirgan (bir sanada);
  2) eski tikerning narxi ma'lumotda yo'q, yangi tikerniki bor;
  3) Wikipedia joriy tarkib jadvalida yangi tikerning "Date added" sanasi o'zgarish sanasidan kamida 30 kun OLDIN —
     ya'ni kompaniya o'sha kuni indeksga yangi qo'shilmagan, faqat belgisi o'zgargan.
  O'sha sanada bittaga-bitta bo'lmasa — "ambiguous", avtomatik ishlatilmaydi.
Natija qo'lda ko'rib chiqiladi va research/ticker_renames.csv ga yoziladi; shundan keyingina tahlilda ishlatiladi.
Kelajakka qarash yo'q: nomi o'zgarishi kompaniya daromadi haqida ma'lumot bermaydi; a'zolik sanalari o'zgarmaydi.
Savdo tavsiyasi emas, Telegram'siz.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
MIN_GAP_DAYS = 30


def norm(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


def membership_sets(raw: bytes) -> Tuple[pd.Series, List[frozenset]]:
    m = pd.read_csv(io.BytesIO(raw), parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return m["date"], [frozenset(norm(x) for x in str(s).split(",")) for s in m["tickers"]]


def swap_events(dates: pd.Series, sets: List[frozenset], start=None) -> List[Tuple[pd.Timestamp, frozenset, frozenset]]:
    out = []
    for i in range(1, len(sets)):
        if start is not None and dates.iloc[i] < pd.Timestamp(start):
            continue
        rem, add = sets[i - 1] - sets[i], sets[i] - sets[i - 1]
        if rem and add:
            out.append((dates.iloc[i], rem, add))
    return out


def wiki_constituents(tables: List[pd.DataFrame]) -> Dict[str, Tuple[str, pd.Timestamp]]:
    """Joriy tarkib jadvali: {tiker: (kompaniya nomi, Date added)}."""
    for t in tables:
        cols = {str(c).strip().lower(): c for c in t.columns}
        if "symbol" in cols and "date added" in cols:
            name_col = cols.get("security")
            out = {}
            for _, r in t.iterrows():
                d = pd.to_datetime(str(r[cols["date added"]])[:10], errors="coerce")
                out[norm(r[cols["symbol"]])] = (str(r[name_col]) if name_col is not None else "", d)
            if len(out) >= 400:
                return out
    raise ValueError("Wikipedia jadvalida Symbol / Date added topilmadi")


def resolve(t: str, alias: Dict[str, str]) -> str:
    seen = set()
    while t in alias and t not in seen:
        seen.add(t); t = alias[t]
    return t


def rename_candidates(events, have_price: set, wiki: Dict[str, Tuple[str, pd.Timestamp]],
                      min_gap_days: int = MIN_GAP_DAYS, known: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Bir sanada narxsiz chiqqan eski tiker(lar) va qoidaga mos kirgan yangi tiker(lar). Faqat bittaga-bitta
    bo'lsa "ok"; aks holda hamma juftlar "ambiguous" (qo'lda ko'rib chiqiladi, avtomatik ishlatilmaydi)."""
    # known — allaqachon ko'rib chiqilgan o'zgarishlar: zanjir (HCP -> PEAK -> DOC) uchun oraliq belgilar
    # "narxi bor" deb, bugungi belgisi orqali tekshiriladi; ular qayta nomzod qilinmaydi.
    alias = {} if known is None or known.empty else dict(zip(known["old"], known["new"]))
    priced = lambda t: resolve(t, alias) in have_price  # noqa: E731
    w = lambda t: wiki.get(resolve(t, alias))  # noqa: E731
    rows = []
    for d, rem, add in events:
        olds = sorted(t for t in rem if not priced(t))
        news = sorted(t for t in add if priced(t) and w(t) is not None and pd.notna(w(t)[1])
                      and w(t)[1] <= d - pd.Timedelta(days=min_gap_days))
        if not olds or not news:
            continue
        status = "ok" if len(olds) == 1 and len(news) == 1 else "ambiguous"
        for old in olds:
            for new in news:
                rows.append({"old": old, "new": new, "date": d.date().isoformat(), "name": w(new)[0],
                             "date_added": w(new)[1].date().isoformat(), "status": status})
    return pd.DataFrame(rows, columns=["old", "new", "date", "name", "date_added", "status"])


def load_renames(path: str) -> pd.DataFrame:
    r = pd.read_csv(path, comment="#")
    r["old"], r["new"] = r["old"].map(norm), r["new"].map(norm)
    r["date"] = pd.to_datetime(r["date"])
    return r.sort_values("date").reset_index(drop=True)


def apply_renames(dates: pd.Series, sets: List[frozenset], renames: Optional[pd.DataFrame]) -> List[frozenset]:
    """O'zgarish sanasidan OLDINGI har bir a'zolik ro'yxatida eski tikerni yangisiga almashtiradi.
    Ketma-ket o'zgarishlar (A->B->C) sana tartibida qo'llanadi. Sanadan keyin eski tiker boshqa kompaniyaga
    berilgan bo'lsa ham u o'zgarmaydi."""
    if renames is None or renames.empty:
        return list(sets)
    out = [set(s) for s in sets]
    for _, r in renames.sort_values("date").iterrows():
        for i, d in enumerate(dates):
            if d < r["date"] and r["old"] in out[i] and r["new"] not in out[i]:
                out[i].discard(r["old"]); out[i].add(r["new"])
    return [frozenset(s) for s in out]


def coverage(dates, sets, have_price: set, start) -> Dict[str, int]:
    sel = [s for d, s in zip(dates, sets) if d >= pd.Timestamp(start)]
    ever = set().union(*sel) if sel else set()
    return {"ever": len(ever), "no_price": len(ever - have_price), "with_price": len(ever & have_price),
            "avg_daily_with_price": int(round(sum(len(s & have_price) for s in sel) / max(1, len(sel))))}


def main(argv=None):
    import horizon_study as hs
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--membership", required=True)
    ap.add_argument("--wiki-html", help="saqlangan sahifa (berilmasa internetdan olinadi)")
    ap.add_argument("--renames", help="ko'rib chiqilgan research/ticker_renames.csv (qamrovni solishtirish uchun)")
    ap.add_argument("--out", default="map_out")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pm, sha = hs.load_frozen(a.data)
    have = {norm(t) for t in pm}
    start = min(df.index.min() for df in pm.values())
    raw = open(a.membership, "rb").read()
    dates, sets = membership_sets(raw)
    if a.wiki_html:
        html = open(a.wiki_html, "rb").read()
    else:
        import requests
        from scanner import HTTP_HEADERS
        html = requests.get(WIKI_URL, headers=HTTP_HEADERS, timeout=20).content
    open(os.path.join(a.out, "wiki_sp500.html"), "wb").write(html)
    wiki = wiki_constituents(pd.read_html(io.BytesIO(html)))
    rn = load_renames(a.renames) if a.renames else None
    cand = rename_candidates(swap_events(dates, sets, start), have, wiki, known=rn)
    cand.to_csv(os.path.join(a.out, "rename_candidates.csv"), index=False)
    L = ["# Tiker nomi o'zgarishlari xaritasi (nomzodlar)", "",
         f"- Narx sha256 `{sha[:16]}…`, a'zolik sha256 `{hashlib.sha256(raw).hexdigest()[:16]}…`, "
         f"Wikipedia sahifa sha256 `{hashlib.sha256(html).hexdigest()[:16]}…`; oyna {pd.Timestamp(start).date()} dan", "",
         f"- Qamrov (xaritasiz): {coverage(dates, sets, have, start)}"]
    if rn is not None:
        L.append(f"- Qamrov (xarita bilan, {len(rn)} ta o'zgarish): {coverage(dates, apply_renames(dates, sets, rn), have, start)}")
    L += ["", f"Nomzodlar: {len(cand)} (ok {int((cand['status'] == 'ok').sum())}, ambiguous {int((cand['status'] == 'ambiguous').sum())})", "",
          "```csv", cand.to_csv(index=False).strip(), "```"]
    text = "\n".join(L)
    open(os.path.join(a.out, "ticker_map.md"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
