"""python score.py WORKDIR SEEDS   scores run.py's output on identical games"""
import sys; W = sys.argv[1]; sys.path.insert(0, W)
import numpy as np, pandas as pd, predictor as P
from scipy.stats import binomtest
df, F = pd.read_pickle(W+"/x.pkl"); seeds = sys.argv[2].split(",")
RR = {s: pd.read_pickle(f"{W}/rx{s}.pkl") for s in seeds}
d = df.loc[RR[seeds[0]]["E0 current"].index]; y = d.FTR.map(P.LABELS.index).to_numpy(); n = len(d); s_ = d.Season.to_numpy(); wk = d.Date.dt.strftime("%G%V").to_numpy()
M = {k: d[[k+x for x in "HDA"]].to_numpy() for k in ("b","cb","m","cm","pm","pcm","x","cx")}
ll = lambda p: -np.log(np.clip(p[np.arange(n), y], 1e-9, 1))
def cmp(a, c):
    g, l = int(((a==y)&(c!=y)).sum()), int(((a!=y)&(c==y)).sum()); return f"{g}-{l} p={binomtest(g,g+l).pvalue:.2f}" if g+l else "same"
def z(a, c):  # clustered by week
    e = pd.Series(a-c).groupby(wk).sum(); return e.sum()/np.sqrt((e**2).sum()) if (e != 0).any() else 0
def boot(a, c):  # 95% CI for accuracy difference, resampling weeks
    e = pd.Series(((a==y)*1.-(c==y))).groupby(wk).agg(["sum","size"]).to_numpy(); r = np.random.default_rng(1).integers(0, len(e), (4000, len(e)))
    return (np.percentile(e[r,0].sum(1)/e[r,1].sum(1), [2.5,97.5])*100).round(2)
print(n, "games", {k: int((s_==k).sum()) for k in np.unique(s_)}, "\n\nOdds alone (no model)")
for k, r in (("b","m"),("m","m"),("pm","m"),("x","m"),("cb","cm"),("cm","cm"),("pcm","cm"),("cx","cm")):
    print(f"{k:4} acc {(M[k].argmax(1)==y).mean()*100:.2f}  logloss {ll(M[k]).mean():.4f}  vs {r}: {cmp(M[k].argmax(1),M[r].argmax(1))}  z {z(ll(M[k]),ll(M[r])):.2f}")
print("exchange vs power-devigged average: early z %.2f closing z %.2f" % (z(ll(M["x"]),ll(M["pm"])), z(ll(M["cx"]),ll(M["pcm"]))))
for s in seeds:
    R = {k: v.to_numpy() for k, v in RR[s].items()}; rows = []
    # rule market: what the 3% rule compares with. current uses the average; exchange variants use the exchange
    picks = {k: P.pick_rule(p, M[("c" if k[0]=="C" else "")+("m" if k[1]=="0" else "x")]) for k, p in R.items()}
    for k in list(R):  # rule change alone, model untouched
        if k[1] == "0": R[k[0]+"5 same model, rule follows exchange"] = R[k]; picks[k[0]+"5 same model, rule follows exchange"] = P.pick_rule(R[k], M["x" if k[0]=="E" else "cx"])
    for k in sorted(R, key=lambda k: (k[0]=="C", k)):
        r = next(q for q in R if q[:2] == k[0]+"0"); c = k[0]=="C"; ok = picks[k]==y; rk = picks[r]==y
        rows.append({"variant": k, "acc": ok.mean()*100, "logloss": ll(R[k]).mean(), "vs current": cmp(picks[k],picks[r]), "CI": boot(picks[k],picks[r]), "ll z": z(ll(R[k]),ll(R[r])),
                     "vs B365": cmp(picks[k],M["cb" if c else "b"].argmax(1)), "vs exch fav": cmp(picks[k],M["cx" if c else "x"].argmax(1)), **{q: (ok[s_==q].mean()-rk[s_==q].mean())*100 for q in np.unique(s_)}})
    print("\nseed", s); print(pd.DataFrame(rows).round(4).to_string(index=False))
