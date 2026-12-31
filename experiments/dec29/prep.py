"""Build one feature table for every Dec 29 test.  python prep.py WORKDIR  (WORKDIR: predictor.py, data/, extra/, cups.csv)"""
import sys; W = sys.argv[1]; sys.path.insert(0, W)
import re, numpy as np, pandas as pd, predictor as P
from pathlib import Path
KEY = ["Div", "Date", "HomeTeam", "AwayTeam"]
raw = pd.concat([pd.read_csv(f, encoding="utf-8-sig", encoding_errors="ignore", on_bad_lines="skip")
                 for f in sorted((Path(W)/"data").glob("*_[0-9]*.csv"))]).dropna(subset=["HomeTeam"])
raw["Date"] = pd.to_datetime(raw.Date, dayfirst=True, format="mixed")
raw = raw.drop_duplicates(KEY).reset_index(drop=True)
def imp(d, cols):
    v = 1 / d[cols].to_numpy(float); return v / v.sum(1, keepdims=True)
o = raw[KEY].copy()
for s, c in (("b", ["B365H","B365D","B365A"]), ("cb", ["B365CH","B365CD","B365CA"]), ("cm", ["AvgCH","AvgCD","AvgCA"])):
    o[[s+"H", s+"D", s+"A"]] = imp(raw, c)
o["cAHh"] = raw.AHCh; v = 1/raw[["B365C>2.5","B365C<2.5"]].to_numpy(float); o["cm_over"] = v[:,0]/v.sum(1)
# bookmaker disagreement at the early odds: spread of margin-free chances over the real books, best-price margin
# Pinnacle and exchange are left out: Pinnacle is no longer in the live feed.
def disagree(suffix, mx, avg):
    books = [b for b in ["B365","BW","IW","LB","WH","SJ","VC","BF","BFD","BMGM","BV","CL","1XB","PP","SKB"] if all(b+suffix+x in raw for x in "HDA")]
    a = np.stack([imp(raw, [b+suffix+x for x in "HDA"]) for b in books])
    with np.errstate(all="ignore"):
        sd = np.nanstd(a, 0); fav = np.where(np.isnan(a).any(2), np.nan, a.argmax(2))
        split = 1 - np.nanmean(fav == np.nanmedian(fav, 0), 0) * len(books) / (~np.isnan(fav)).sum(0)
    r = 1/mx.to_numpy(float); q = 1/avg.to_numpy(float)
    return np.c_[sd, r.sum(1), q.sum(1) - r.sum(1), split]
D = ["dsH","dsD","dsA","ds_best","ds_gap","ds_split"]
col = lambda new, old: raw[new].fillna(raw[old])
mx = pd.concat([col("Max"+x, "BbMx"+x) for x in "HDA"], axis=1); av = pd.concat([col("Avg"+x, "BbAv"+x) for x in "HDA"], axis=1)
o[D] = disagree("", mx, av)
o[["c"+d for d in D]] = disagree("C", raw[["MaxCH","MaxCD","MaxCA"]], raw[["AvgCH","AvgCD","AvgCA"]])

df, feats = P.build()
df = df.merge(o, on=KEY, how="left")
df["cm_logit"] = np.log(df.cmH/df.cmA)
for x in "HDA": df["mv"+x] = df["cm"+x] - df["m"+x]
df["mv_logit"], df["mv_AH"] = df.cm_logit - df.m_logit, df.cAHh - df.AHh

# cup and European games
cups = pd.read_csv(W+"/cups.csv", parse_dates=["Date"]); cups["team"] = cups.espn.map(P.espn_names(df)); cups = cups.dropna(subset=["team"])
cups["euro"] = cups.cup.str.startswith(("uefa", "fifa"))
print("cup rows for league teams", len(cups), "teams", cups.team.nunique())
lg = pd.concat([df[["Date", s+"Team"]].rename(columns={s+"Team": "team"}) for s in ("Home","Away")])
allg = {t: np.sort(g.Date.unique()) for t, g in pd.concat([lg, cups[["Date","team"]]]).groupby("team")}
cupg = {t: np.sort(g.Date.unique()) for t, g in cups.groupby("team")}
eurg = {t: np.sort(g.Date.unique()) for t, g in cups[cups.euro].groupby("team")}
day = np.timedelta64(1, "D"); none = np.array([], "datetime64[ns]")
def fat(t, d):
    d = np.datetime64(d); a, c, e = allg[t], cupg.get(t, none), eurg.get(t, none)
    prev = a[a < d]; rest = min((d-prev[-1])/day, 14) if len(prev) else 14
    n14 = ((a < d) & (a >= d-14*day)).sum()
    return rest, n14, ((c < d) & (c >= d-4*day)).any(), ((e < d) & (e >= d-4*day)).any(), ((c > d) & (c <= d+4*day)).any()
F = ["trest","n14","cup_before","euro_before","cup_after"]
for s, k in (("Home","h"),("Away","a")):
    df[[f"f{k}_{f}" for f in F]] = np.array([fat(t, d) for t, d in zip(df[s+"Team"], df.Date)], float)
for f in F: df[f"fd_{f}"] = df["fh_"+f] - df["fa_"+f]
sets = {"feats": feats, "dis": D, "cdis": ["c"+d for d in D], "mv": ["mvH","mvD","mvA","mv_logit","mv_AH"],
        "cup": [f"f{k}_{f}" for k in "had" for f in F]}

# extra leagues, features built the same way inside each league, no possession/lineups
P.DATA = Path(W)/"extra"; P.LEAGUES = {"D1": 0, "F1": 0, "E1": 0}
(P.DATA/"fixtures.csv").write_bytes((Path(W)/"data/fixtures.csv").read_bytes())
P.add_espn = lambda d: d.assign(poss_h=np.nan, poss_a=np.nan, h_missing=np.nan, a_missing=np.nan)
ex, _ = P.build(); ex = ex.assign(**{f: 0 for f in feats if f.startswith("lg_")})
ex = ex[ex.FTR.notna() & (ex.Season >= "1415")]
pd.to_pickle((df, ex, sets), W+"/t.pkl")
m = df[df.FTR.notna() & (df.Season >= "1415")]
print(m.groupby("Season")[["bH","cmH","dsH","ds_best","cdsH","mvH","ds_split","AHh"]].agg(lambda s: s.notna().mean()).round(2))
print(m[["fh_"+f for f in F]].groupby(m.Season).mean().round(2)); print(ex.groupby(["Div"]).size())
print(m[D+["mvH"]].describe().round(3).to_string())
