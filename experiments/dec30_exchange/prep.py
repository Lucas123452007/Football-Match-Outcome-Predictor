"""Feature table for the Betfair Exchange test.  python prep.py WORKDIR  (WORKDIR: copy of predictor.py, espn.py, data/)"""
import sys; W = sys.argv[1]; sys.path.insert(0, W)
import numpy as np, pandas as pd, predictor as P
from pathlib import Path
from scipy.optimize import brentq
KEY = ["Div", "Date", "HomeTeam", "AwayTeam"]
raw = pd.concat([pd.read_csv(f, encoding="utf-8-sig", encoding_errors="ignore", on_bad_lines="skip")
                 for f in sorted((Path(W)/"data").glob("*_[0-9]*.csv"))]).dropna(subset=["HomeTeam"])
raw["Date"] = pd.to_datetime(raw.Date, dayfirst=True, format="mixed")
raw = raw.drop_duplicates(KEY).reset_index(drop=True)
def prop(c):
    v = 1/raw[c].to_numpy(float); return v/v.sum(1, keepdims=True)
def power(c):  # strips the margin allowing for favourite-longshot bias: p_i = q_i^k, sum = 1
    v = 1/raw[c].to_numpy(float); out = np.full(v.shape, np.nan)
    for i, q in enumerate(v):
        if np.isfinite(q).all() and q.sum() >= 1: out[i] = q**brentq(lambda k: (q**k).sum()-1, .5, 3)
    return out
o = raw[KEY].copy()
for s, pre in (("b","B365"),("cb","B365C"),("cm","AvgC"),("x","BFE"),("cx","BFEC")):
    o[[s+x for x in "HDA"]] = prop([pre+x for x in "HDA"])
for s, pre in (("pm","Avg"),("pcm","AvgC")): o[[s+x for x in "HDA"]] = power([pre+x for x in "HDA"])
o["cAHh"] = raw.AHCh
for s, a in (("cm_over","B365C"),("x_over","BFE"),("cx_over","BFEC")):
    v = 1/raw[[a+">2.5", a+"<2.5"]].to_numpy(float); o[s] = v[:,0]/v.sum(1)
df, feats = P.build()
df = df.merge(o, on=KEY, how="left", validate="one_to_one")
for s in ("cm","x","cx"): df[s+"_logit"] = np.log(df[s+"H"]/df[s+"A"])
df = df[df.FTR.notna() & (df.Season >= "1415")].reset_index(drop=True)
pd.to_pickle((df, feats), W+"/x.pkl")
h = df[df.Season >= "2425"]
print("games", len(h), "early+closing exchange", h[["xH","cxH"]].notna().all(axis=1).sum())
print("biggest gaps to the average bookmaker (home/draw/away, max):")
g = (h[["xH","xD","xA"]].to_numpy()-h[["mH","mD","mA"]].to_numpy()); g2 = (h[["cxH","cxD","cxA"]].to_numpy()-h[["cmH","cmD","cmA"]].to_numpy())
print("early mean", np.nanmean(g,0).round(4), "abs quantiles", np.nanquantile(np.abs(g).max(1),[.5,.95,.99,1]).round(3), "closing", np.nanquantile(np.abs(g2).max(1),[.5,.95,.99,1]).round(3))
print(h.assign(gap=np.abs(g).max(1)).nlargest(6,"gap")[["Div","Date","HomeTeam","AwayTeam","mH","mD","mA","xH","xD","xA","cmH","cxH","gap"]].round(3).to_string())
print("missing by month\n", h[h.xH.isna()].groupby([h.Div, h.Date.dt.to_period("M")]).size())
