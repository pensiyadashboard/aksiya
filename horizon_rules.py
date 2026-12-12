"""Paired walk-forward comparison of pre-V5 leaders. No portfolio orders."""
import numpy as np

RULES = {
    3: "Hajm va 2 kunlik narx harakati",
    5: "5 kunlik o‘sish va hajm",
    10: "10 va 60 kunlik trend, past tebranish",
    15: "60 kunlik trend va past tebranish",
}


def rank(pool, p, r, features, h, trial=False):
    def key(i):
        mom, trend, vol, flow, two = features[i,:5]
        extra = {3: .6*flow+.4*two, 5: .65*mom+.35*flow,
                 10: .4*mom+.35*trend-.25*vol,
                 15: .6*trend-.4*vol}[h] if trial else 0.
        return (p[i]+.025*extra, r[i], -i)
    return sorted(pool, key=key, reverse=True)


def valid(sample):
    if len(sample) < 20:
        return False
    avg, ref, _ = np.mean(sample, axis=0)
    return avg > max(0., ref)


def compare(pairs):
    if not pairs:
        return False,"Taqqoslash uchun juft natija yo‘q"
    a = np.array(pairs, dtype=float)
    old, new = a.T
    diff = new-old
    n = len(a)
    se = diff.std(ddof=1)/np.sqrt(n) if n>1 else float("inf")
    # Conservative screen, not a claim of statistical significance.
    use = bool(n>=30 and np.sum(diff!=0)>=15 and new.mean()>0
               and diff.mean()>2*se and np.min(new)>=np.min(old)
               and (new>0).mean()>=(old>0).mean()
               and all(block.mean()>0 for block in np.array_split(diff,2)))
    text = (f"{n} davr • sof {old.mean():+.2%} → {new.mean():+.2%} • "
            f"foydali {(old>0).mean():.1%} → {(new>0).mean():.1%} • "
            f"eng yomon {old.min():+.2%} → {new.min():+.2%} • "
            + ("yangi tartib" if use else "avvalgi tartib"))
    return use,text
