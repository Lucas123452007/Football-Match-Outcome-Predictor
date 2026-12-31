"""Score run.py's output.  python score.py WORKDIR [seed]"""
import sys; W = sys.argv[1]; sys.path.insert(0, W); SEED = sys.argv[2] if len(sys.argv) > 2 else "0"
import numpy as np, pandas as pd, predictor as P
from scipy.stats import binomtest
df, ex, S = pd.read_pickle(W+"/t.pkl"); R = pd.read_pickle(f"{W}/r{SEED}.pkl")
ok = R["current"].notna().all(1); d = df.loc[ok[ok].index]; y = d.FTR.map(P.LABELS.index).to_numpy(); n = len(d)
early, close = d[["mH","mD","mA"]].to_numpy(), d[["cmH","cmD","cmA"]].to_numpy()
b, cb = d[["bH","bD","bA"]].to_numpy().argmax(1), d[["cbH","cbD","cbA"]].to_numpy().argmax(1)
ll = lambda p: -np.log(np.clip(p[np.arange(n), y], 1e-9, 1))
pk = {k: P.pick_rule(r.loc[d.index].to_numpy(), close if k[0] == "2" or k[:2] in ("3b","3c") else early) for k, r in R.items()}
L = {k: ll(r.loc[d.index].to_numpy()) for k, r in R.items()}
print(n, "games. bookmaker early", round((b==y).mean()*100, 2), "closing", round((cb==y).mean()*100, 2),
      "| log loss early", round(ll(early).mean(), 4), "closing", round(ll(close).mean(), 4))
seas = d.Season.to_numpy(); rng = np.random.default_rng(1)
def cmp(a, c):  # picks a vs c: gained, lost, exact two-sided p
    g, l = int(((a==y)&(c!=y)).sum()), int(((a!=y)&(c==y)).sum()); return g, l, round(binomtest(g, g+l).pvalue, 3) if g+l else 1
rows = []
for k in R:
    lateodds = k[0] == "2" or k[:2] in ("3b","3c"); ref = "2b closing odds in training too" if k[:2] in ("3b","3c") else "current"
    dl = L[k] - L[ref]; se = dl.std()/np.sqrt(n)
    rows.append({"idea": k, "acc": (pk[k]==y).mean()*100, "vs same-time bookie": cmp(pk[k], cb if lateodds else b), "vs early bookie": cmp(pk[k], b),
                 "ref": ref[:7], "vs ref": cmp(pk[k], pk[ref]), "dlogloss x1000": dl.mean()*1000, "z": dl.mean()/se if se else 0,
                 **{s: ((pk[k]==y)[seas==s].mean() - (pk[ref]==y)[seas==s].mean())*100 for s in np.unique(seas)}})
print("bookie closing vs bookie early", cmp(cb, b), {s: round(((cb==y)[seas==s].mean()-(b==y)[seas==s].mean())*100, 2) for s in np.unique(seas)})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("log loss", {k[:2]: round(v.mean(), 4) for k, v in L.items()})
