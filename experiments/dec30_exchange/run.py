"""Walk-forward, 2024-25 to Dec 2026, retrained every two months.  python run.py WORKDIR SEED"""
import sys, os; os.environ["OMP_NUM_THREADS"] = "1"; W = sys.argv[1]; sys.path.insert(0, W); SEED = int(sys.argv[2])
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, predictor as P
from concurrent.futures import ProcessPoolExecutor
df, F = pd.read_pickle(W+"/x.pkl"); MK = ["mH","mD","mA","m_logit"]
def swap(base, cols, to=MK):  # use these odds where they exist, else keep base
    d = base.copy(); ok = d[cols].notna().all(axis=1); d.loc[ok, to] = d.loc[ok, cols].to_numpy(); return d
late = swap(df, ["cmH","cmD","cmA","cm_logit","cAHh","cm_over"], MK+["AHh","m_over"])
ex, exl = swap(df, ["xH","xD","xA","x_logit"]), swap(late, ["cxH","cxD","cxA","cx_logit"])
exo, exlo = swap(ex, ["x_over"], ["m_over"]), swap(exl, ["cx_over"], ["m_over"])
def dev(base, x):  # extra features: exchange minus bookmaker, 0 where there was no exchange price
    d = base.copy()
    for k in "HDA": d["dv"+k] = (d[x+k]-d["m"+k]).fillna(0)
    return d
DV = ["dvH","dvD","dvA"]
# name: (train table, extra features, {result name: test table})
V = {"early": (df, [], {"E0 current": df, "E1 exchange at pick time only": ex,
                         "C0 current, closing odds": late, "C1 closing exchange at pick time only": exl}),
     "earlyx": (ex, [], {"E2 exchange in training too": ex}), "earlyo": (exo, [], {"E3 E2 + exchange goals line": exo}),
     "earlyd": (dev(df,"x"), DV, {"E4 exchange gap as extra inputs": dev(df,"x")}),
     "latex": (exl, [], {"C2 closing exchange in training too": exl}),
     "lated": (dev(late,"cx"), DV, {"C4 closing gap as extra inputs": dev(late,"cx")})}
ev = df[(df.Season >= "2425") & df[["bH","cbH","xH","cxH","cmH","pmH","pcmH"]].notna().all(axis=1)]
folds = [(g.Date.min(), g.index) for _, g in ev.groupby((ev.Date.dt.year*12+ev.Date.dt.month-1)//2)]
def job(a):
    v, (cut, te) = a; trt, add, tests = V[v]; cols = F+add; tr = trt[trt.Date < cut]
    out = {k: 0 for k in tests}
    for n, m in P.models().items():
        if n == "xgboost": m.set_params(n_jobs=1, random_state=SEED)
        m = P.fit(m, tr[cols], tr.FTR)
        for k, t in tests.items(): out[k] = out[k] + P.proba(m, t.loc[te, cols], tr[cols])/2
    return te, out
if __name__ == "__main__":
    R = {}
    with ProcessPoolExecutor(4) as pool:
        for te, out in pool.map(job, [(v, f) for v in V for f in folds]):
            for k, p in out.items(): R.setdefault(k, []).append(pd.DataFrame(p, te, list("HDA")))
    pd.to_pickle({k: pd.concat(v).sort_index() for k, v in R.items()}, f"{W}/rx{SEED}.pkl"); print("seed", SEED, len(ev), "games", len(folds), "folds")
