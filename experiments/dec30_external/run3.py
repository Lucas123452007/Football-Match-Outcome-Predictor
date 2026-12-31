"""Follow-ups: python run3.py SEED -> r3_SEED.pkl (single injury features, swap shots for xG, repaired Serie A shots)"""
import sys; import run2 as R2; from run2 import *
import verify as V
K=V.K
j=pd.read_parquet(V.D+"opta_joined.pq"); j=j[(j.Div=="I1")&j.Season.isin(["1819","1920","2021"])].set_index(K)
old=P.load
def load():
    d=old().set_index(K); c=["HS","AS","HST","AST"]; f=j[["h_totalScoringAtt","a_totalScoringAtt","h_ontargetScoringAtt","a_ontargetScoringAtt"]].astype(float); f.columns=c; i=d.index.intersection(f.index); d.loc[i,c]=f.loc[i]; return d.reset_index()
P.load=load; fixd,_=P.build(); P.load=old
SH=[c for c in F if c[2:] in("sf5","sa5","stf5","sta5","sf10","sa10","stf10","sta10")]
fx=df[K].merge(fixd[K+SH],on=K,how="left").set_index(df.index); print("rows changed by repair",(~np.isclose(fx[SH],df[SH],equal_nan=True)).any(axis=1).sum(),len(SH))
Dd={"df":df,"late":late}
for d in Dd.values(): d[["fix_"+c for c in SH]]=fx[SH].to_numpy()
NOSH=[c for c in F if c not in SH]
FE={"base":F,"repair":NOSH+["fix_"+c for c in SH],"swap_xg":NOSH+S["xg"],"inj_value":F+["xd_inj_value"],"inj_share":F+["xd_inj_share"]}
MM={"inj_value":["xd_inj_value"],"inj_share":["xd_inj_share"],"xi_only":["xd_xi_rating"],"base":[]}
def job(a):
    (o,k),(s,te,cut)=a; d=late if o[0]=="C" else df; tr=d[d.Date<cut]; mk="M" in o; cols=MK+MM[k] if mk else FE[k]; ps=[]
    for n,m in P.models().items():
        if n=="xgboost":
            if mk: continue
            m.set_params(n_jobs=1,random_state=SEED)
        ps.append(P.proba(P.fit(m,tr[cols],tr.FTR),d.loc[te,cols],tr[cols]))
    return (o,k),te,np.mean(ps,0)
if __name__=="__main__":
    VV=[(o,k) for o in("E","C") for k in FE]+([(o,k) for o in("EM","CM") for k in MM] if SEED==0 else []); R={v:pd.DataFrame(index=df.index,columns=list("HDA"),dtype=float) for v in VV}
    with ProcessPoolExecutor(4) as pool:
        for v,te,p in pool.map(job,[(v,f) for v in VV for f in folds]): R[v].loc[te]=p
    pd.to_pickle((R,df),f"r3_{SEED}.pkl")
