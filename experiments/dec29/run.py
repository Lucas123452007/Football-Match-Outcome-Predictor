"""Walk-forward test of each idea, 2020-21 to 2026-27 so far.  python run.py WORKDIR [seed] [ideas, e.g. current,2a,3b]
Each season is predicted by models trained only on earlier games (2026-27: retrained monthly)."""
import sys; W = sys.argv[1]; sys.path.insert(0, W); SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
import os; os.environ["OMP_NUM_THREADS"] = "1"
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, predictor as P
from concurrent.futures import ProcessPoolExecutor
df, ex, S = pd.read_pickle(W+"/t.pkl")
df = df[df.FTR.notna() & (df.Season >= "1415")]
F = S["feats"]; MK = ["mH","mD","mA","m_logit","AHh","m_over"]; CL = ["cmH","cmD","cmA","cm_logit","cAHh","cm_over"]
ev = df[["bH","cbH","cmH"]].notna().all(1)
late = df.copy(); late[MK] = np.where(df[CL].notna().all(1).to_numpy()[:, None], df[CL], df[MK])  # closing odds where they exist
# name: (train table, test table, extra features, extra training rows)
V = {"current": (df, df, [], None),
     "2a closing odds at pick time, same training": (df, late, [], None),
     "2b closing odds in training too": (late, late, [], None),
     "3a early disagreement": (df, df, S["dis"], None),
     "3b closing + movement": (late, late, S["mv"], None),
     "3c closing + movement + disagreement": (late, late, S["mv"]+S["cdis"], None),
     "4 cup and European fatigue": (df, df, S["cup"], None),
     "5a + Bundesliga, Ligue 1": (df, df, [], ["D1","F1"]),
     "5b + Bundesliga, Ligue 1, Championship": (df, df, [], ["D1","F1","E1"])}
if len(sys.argv) > 3: V = {k: v for k, v in V.items() if k.split()[0] in sys.argv[3].split(",")}
folds = []
for s in ["2021","2122","2223","2324","2425","2526"]:
    t = df.index[(df.Season == s) & ev]; folds.append((s, t, df[df.Season == s].Date.min()))
for _, g in df[(df.Season == "2627") & ev].groupby(df.Date.dt.to_period("M")): folds.append(("2627", g.index, g.Date.min()))
def job(a):
    name, (s, te, cut) = a; trt, tet, add, lg = V[name]; cols = F + add
    tr = trt[trt.Date < cut]
    if lg: tr = pd.concat([tr, ex[ex.Div.isin(lg) & (ex.Date < cut)]])
    X = tet.loc[te, cols]; ps = []
    for n, m in P.models().items():
        if n == "xgboost": m.set_params(n_jobs=1, random_state=SEED)
        ps.append(P.proba(P.fit(m, tr[cols], tr.FTR), X, tr[cols]))
    return name, te, np.mean(ps, 0)
if __name__ == "__main__":
    R = {k: pd.DataFrame(index=df.index, columns=list("HDA"), dtype=float) for k in V}
    with ProcessPoolExecutor(4) as pool:
        for n, te, p in pool.map(job, [(n, f) for n in V for f in folds]): R[n].loc[te] = p
    pd.to_pickle(R, f"{W}/r{SEED}.pkl")
