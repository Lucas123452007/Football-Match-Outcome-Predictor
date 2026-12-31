"""python score2.py : pools the 3 seeds' picks; compares every idea with the same model without it"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, numpy as np, pandas as pd, predictor as P
PX=sys.argv[1] if len(sys.argv)>1 else "r"
Q=[pd.read_pickle(f"{PX}_{s}.pkl") for s in(0,1,2) if os.path.exists(f"{PX}_{s}.pkl")]; df=Q[0][1]
ok=Q[0][0][("E","base")].notna().all(axis=1); d=df[ok]; y=d.FTR.map(P.LABELS.index).to_numpy(); n=len(d); a=np.arange(n)
mk={"E":d[["mH","mD","mA"]].to_numpy(),"C":d[["cmH","cmD","cmA"]].to_numpy()}; bk={"E":d[["bH","bD","bA"]].to_numpy().argmax(1),"C":d[["cbH","cbD","cbA"]].to_numpy().argmax(1)}
ll=lambda p:-np.log(np.clip(p[a,y],1e-9,1)); print(n,"games; bookie correct early",round((bk["E"]==y).mean()*100,2),"close",round((bk["C"]==y).mean()*100,2),"| market log loss",round(ll(mk["E"]).mean(),4),round(ll(mk["C"]).mean(),4))
def res(v):
    ps=[q[0][v].loc[d.index].to_numpy() for q in Q if v in q[0]]; o=v[0][0]
    return np.mean([P.pick_rule(p,mk[o])==y for p in ps],0),np.mean([ll(p) for p in ps],0)
rng=np.random.default_rng(1); wk=pd.factorize(d.Date.dt.to_period("W"))[0]; NW=wk.max()+1; B=rng.integers(0,NW,(2000,NW))
def ci(x):  # bootstrap by week
    s=np.bincount(wk,x,NW); c=np.bincount(wk,minlength=NW); b=s[B].sum(1)/c[B].sum(1); return np.percentile(b,[2.5,97.5])
rows=[]
for v in Q[0][0]:
    c,l=res(v); bc,bl=res((v[0],"base")); dc,dl=(c-bc)*100,(l-bl)*1000; e=(c-(bk[v[0][0]]==y))*100
    rows.append({"odds":v[0],"idea":v[1],"correct%":c.mean()*100,"vs bookie":e.mean(),"bookie CI":np.round(ci(e),2),"vs base pp":dc.mean(),"CI":np.round(ci(dc),2),"logloss":l.mean(),"dLL x1000":dl.mean(),"LL CI":np.round(ci(dl),2),"seasons better":sum(dl[d.Season==s].mean()<0 for s in d.Season.unique())})
print(pd.DataFrame(rows).round(3).to_string(index=False))
if PX!="r": sys.exit()
m=(d.Date<="2026-09-28").to_numpy()
for v in[("E","injuries"),("C","injuries"),("EM","injuries"),("CM","injuries"),("EM","actual_xi"),("CM","actual_xi")]:
    c,l=res(v); bc,bl=res((v[0],"base")); print(v,"to Sep 2026 n",m.sum(),"pp",round((c-bc)[m].mean()*100,2),"dLL",round((l-bl)[m].mean()*1000,2),"by season",{s:round((l-bl)[(d.Season==s).to_numpy()].mean()*1000,2) for s in d.Season.unique()})
