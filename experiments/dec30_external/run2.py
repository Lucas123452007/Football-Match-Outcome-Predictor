"""Walk-forward test, 2020-21 to Dec 2026, same folds as experiments/dec29/run.py.  python run2.py SEED
E = odds a few days before (as the Mon/Fri picks), C = closing odds (close to the matchday refresh). M = odds-only logistic plus the idea."""
import sys, os; os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,"/home/user/w/bt"); SEED=int(sys.argv[1])
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, predictor as P
from concurrent.futures import ProcessPoolExecutor
df,S=pd.read_pickle("t.pkl"); df=df[df.FTR.notna()&(df.Season>="1415")].copy(); F=S["feats"]
ic=[c for c in S["injuries"]+S["fit_rating"]]; df.loc[df.Date>"2026-09-28",ic]=np.nan  # injury file ends here
MK=["mH","mD","mA","m_logit","AHh","m_over"]; CL=["cmH","cmD","cmA","cm_logit","cAHh","cm_over"]; ev=df[["bH","cbH","cmH"]].notna().all(axis=1)
late=df.copy(); late[MK]=np.where(df[CL].notna().all(axis=1).to_numpy()[:,None],df[CL],df[MK]); T={"E":df,"C":late}
IDEAS={"base":[], "xg":S["xg"],"xg_rating":S["xg_rating"],"dominance":S["dominance"],"player_impact":S["player_impact"],"injuries":S["injuries"],"value":S["value"],"actual_xi":S["actual_xi"],"referee":S["referee"]}
IDEAS["all_live"]=S["xg"]+S["xg_rating"]+S["dominance"]+S["player_impact"]; IDEAS["everything"]=IDEAS["all_live"]+S["injuries"]+S["value"]+S["fit_rating"]
folds=[(s,df.index[(df.Season==s)&ev],df[df.Season==s].Date.min()) for s in["2021","2122","2223","2324","2425","2526"]]
folds+=[("2627",g.index,g.Date.min()) for _,g in df[(df.Season=="2627")&ev].groupby(df.Date.dt.to_period("M"))]
def job(a):
    (o,k),(s,te,cut)=a; d=T[o[0]]; tr=d[d.Date<cut]; mk="M" in o; cols=(MK if mk else F)+IDEAS[k]; ps=[]
    for n,m in P.models().items():
        if mk and n=="xgboost": continue
        if n=="xgboost": m.set_params(n_jobs=1,random_state=SEED)
        ps.append(P.proba(P.fit(m,tr[cols],tr.FTR),d.loc[te,cols],tr[cols]))
    return (o,k),te,np.mean(ps,0)
if __name__=="__main__":
    kinds=["E","C"]+(["EM","CM"] if SEED==0 else [])
    V=[(o,k) for o in kinds for k in IDEAS]; R={v:pd.DataFrame(index=df.index,columns=list("HDA"),dtype=float) for v in V}
    with ProcessPoolExecutor(4) as pool:
        for v,te,p in pool.map(job,[(v,f) for v in V for f in folds]): R[v].loc[te]=p
    pd.to_pickle((R,df),f"r_{SEED}.pkl")
