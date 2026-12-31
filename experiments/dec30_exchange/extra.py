"""Seed-averaged summary, bad-price check, and early exchange vs later bookmaker odds.  python extra.py WORKDIR"""
import sys; W = sys.argv[1]; sys.path.insert(0, W)
import numpy as np, pandas as pd, predictor as P
df, F = pd.read_pickle(W+"/x.pkl"); RR = [pd.read_pickle(f"{W}/rx{s}.pkl") for s in range(3)]
d = df.loc[RR[0]["E0 current"].index]; y = d.FTR.map(P.LABELS.index).to_numpy(); n = len(d); wk = d.Date.dt.strftime("%G%V").to_numpy()
M = {k: d[[k+x for x in "HDA"]].to_numpy() for k in ("b","cb","m","cm","x","cx")}
ll = lambda p: -np.log(np.clip(p[np.arange(n), y], 1e-9, 1))
def z(e): e = pd.Series(e).groupby(wk).sum(); return e.sum()/np.sqrt((e**2).sum())
def ci(e):
    e = pd.Series(e).groupby(wk).agg(["sum","size"]).to_numpy(); r = np.random.default_rng(1).integers(0, len(e), (4000, len(e)))
    return (np.percentile(e[r,0].sum(1)/e[r,1].sum(1), [2.5,97.5])*100).round(2)
def ok(k, R): return P.pick_rule(R[k].to_numpy(), M[("c" if k[0]=="C" else "")+("m" if k[1]=="0" else "x")]) == y
print(n, "games, mean of 3 seeds. B365 favourite early %.2f closing %.2f" % tuple((M[k].argmax(1)==y).mean()*100 for k in ("b","cb")))
for k in sorted(RR[0], key=lambda k: (k[0]=="C", k)):
    r = next(q for q in RR[0] if q[:2] == k[0]+"0"); a = np.mean([ok(k,R)*1. for R in RR],0); b = np.mean([ok(r,R)*1. for R in RR],0)
    la = np.mean([ll(R[k].to_numpy()) for R in RR],0); lb = np.mean([ll(R[r].to_numpy()) for R in RR],0)
    print(f"{k:38} acc {a.mean()*100:.2f}  diff {(a-b).mean()*100:+.2f}pp CI {ci(a-b)}  extra correct {(a-b).sum():+.1f}  logloss {la.mean():.4f}" + (f" z {z(la-lb):+.2f}" if k!=r else ""))
print("early exchange minus closing average, log loss %.4f z %.2f; accuracy %.2f vs %.2f" % ((ll(M["x"])-ll(M["cm"])).mean(), z(ll(M["x"])-ll(M["cm"])), (M["x"].argmax(1)==y).mean()*100, (M["cm"].argmax(1)==y).mean()*100))
print("exchange and average favourite differ: early", (M["x"].argmax(1)!=M["m"].argmax(1)).sum(), "closing", (M["cx"].argmax(1)!=M["cm"].argmax(1)).sum())
print("games by weekday (%)", (d.Date.dt.day_name().value_counts(normalize=True)*100).round(1).to_dict())
