"""Pre-kickoff features from the outside sources. Everything for a game uses only games/records dated before it."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sp, verify as V
from scipy.sparse.linalg import spsolve
D=V.D; K=V.K; P=V.P; TM="/home/user/salimt/football-datasets/datalake/transfermarkt/"
df,feats=P.build()
o=V.raw[K].copy(); im=lambda c:(lambda v:v/v.sum(1,keepdims=True))(1/V.raw[c].to_numpy(float))
for s,c in (("b",["B365H","B365D","B365A"]),("cb",["B365CH","B365CD","B365CA"]),("cm",["AvgCH","AvgCD","AvgCA"])): o[[s+x for x in "HDA"]]=im(c)
o["cAHh"]=V.raw.AHCh; v=1/V.raw[["B365C>2.5","B365C<2.5"]].to_numpy(float); o["cm_over"]=v[:,0]/v.sum(1)
df=df.merge(o,on=K,how="left"); df["cm_logit"]=np.log(df.cmH/df.cmA)
j=pd.read_parquet(D+"opta_joined.pq",columns=K+["match_id","home_team_id","away_team_id"]+[s+c for s in("h_","a_") for c in("xg","npxg","xgot","xa","bigChanceCreated","touchesInOppBox","totalScoringAtt")])
df=df.merge(j.rename(columns=lambda c:"o"+c if c[:2] in("h_","a_") else c),on=K,how="left").sort_values("Date",kind="stable").reset_index(drop=True)
for s in("oh_","oa_"):
    nul=df[s+"totalScoringAtt"].fillna(0)==0; df.loc[nul,[s+"bigChanceCreated",s+"touchesInOppBox"]]=np.nan  # Opta detail missing, not zero
S={}
# --- long table
C=["npxg","xgot","xa","bigChanceCreated","touchesInOppBox"]
L=pd.concat([pd.DataFrame({"i":df.index,"side":s,"team":df[t],"Date":df.Date,"Season":df.Season,**{c+"F":df[f"o{s}_{c}"] for c in C},**{c+"A":df[f"o{r}_{c}"] for c in C}}) for s,r,t in(("h","a","HomeTeam"),("a","h","AwayTeam"))]).sort_values(["Date","i"],kind="stable")
def put(L,cols,name):
    out=[]
    for s in "ha": 
        d=L[L.side==s].set_index("i")[cols].add_prefix(f"x{s}_"); df[d.columns]=d.reindex(df.index); out+=list(d.columns)
    for c in cols: df["xd_"+c]=df["xh_"+c]-df["xa_"+c]; out.append("xd_"+c)
    S[name]=out
g=L.groupby("team")
for w in(5,10,20):
    for c in("npxgF","npxgA"): L[f"{c}{w}"]=g[c].transform(lambda s:s.shift(1).rolling(w,min_periods=min(w,3)).mean())
L["npxgD20"]=L.npxgF20-L.npxgA20
put(L,["npxgF5","npxgA5","npxgF10","npxgA10","npxgF20","npxgA20","npxgD20"],"xg")
dc=[]
for c in("bigChanceCreated","touchesInOppBox","xgot"):
    L[c+"D"]=L[c+"F"]-L[c+"A"]; L[c+"D10"]=g[c+"D"].transform(lambda s:s.shift(1).rolling(10,min_periods=3).mean()); dc.append(c+"D10")
put(L,dc,"dominance")
# --- opponent-adjusted xG attack/defence ratings, updated after each game
att,de,seen={}, {}, {}; R=np.full((len(df),4),np.nan); LR=.06; H=.15
hx,ax=df.oh_npxg.to_numpy(),df.oa_npxg.to_numpy(); hg,ag=df.FTHG.to_numpy(),df.FTAG.to_numpy()
for i,r in enumerate(df[["HomeTeam","AwayTeam","Season"]].itertuples(index=False)):
    for t in r[:2]:
        if t not in att: att[t],de[t]=-.12,-.12
        elif seen[t]!=r[2]: att[t]*=.8; de[t]*=.8
        seen[t]=r[2]
    h,a=r[0],r[1]; R[i]=att[h],de[h],att[a],de[a]
    if hx[i]==hx[i] and hg[i]==hg[i]:
        eh=hx[i]*.7+hg[i]*.3-(1.35+H+att[h]-de[a]); ea=ax[i]*.7+ag[i]*.3-(1.35-H+att[a]-de[h])
        att[h]+=LR*eh; de[a]-=LR*eh; att[a]+=LR*ea; de[h]-=LR*ea
df[["xr_ah","xr_dh","xr_aa","xr_da"]]=R; df["xr_d"]=R[:,0]+R[:,1]-R[:,2]-R[:,3]; df["xr_t"]=R[:,0]-R[:,1]+R[:,2]-R[:,3]
S["xg_rating"]=["xr_ah","xr_dh","xr_aa","xr_da","xr_d","xr_t"]
# --- player impact: time-weighted ridge of match xG+goal margin on who played, refit monthly on past games only
lu=pd.read_parquet(D+"s_lu.pq"); lu["mins"]=lu.minutes_played.fillna(0).clip(0,90)
mi=df.dropna(subset=["match_id"]).reset_index().set_index("match_id")["index"]; lu["i"]=lu.match_id.map(mi); lu=lu.dropna(subset=["i"]); lu["i"]=lu.i.astype(int)
lu["sg"]=np.where(lu.team_position=="home",1,-1); pid=pd.Categorical(lu.player_id); lu["p"]=pid.codes; NP=len(pid.categories)
X=sp.csr_matrix((lu.sg*lu.mins/90,(lu.i,lu.p)),shape=(len(df),NP)); y=(.7*(df.oh_npxg-df.oa_npxg)+.3*(df.FTHG-df.FTAG)).to_numpy()
dn=(df.Date-df.Date.min()).dt.days.to_numpy(); ok=~np.isnan(y)
def ridge(cut,lam=12.,hl=400):
    m=np.flatnonzero(ok&(dn<cut)&(dn>cut-1500)); w=.5**((cut-dn[m])/hl); A=X[m]; c=np.unique(A.indices); A=A[:,c]; yy=y[m]-np.average(y[m],weights=w)
    G=(A.T@A.multiply(w[:,None]).tocsr()).toarray(); G[np.diag_indices_from(G)]+=lam; r=np.zeros(NP); r[c]=cho_solve(cho_factor(G,overwrite_a=True),A.T@(w*yy)); return r
from scipy.linalg import cho_factor,cho_solve
import multiprocessing as mp
cuts=[int(g.min()) for _,g in pd.Series(dn).groupby(df.Date.dt.to_period("M")) if g.min()>330]
with mp.get_context("fork").Pool(4) as pool: RR=dict(zip(cuts,pool.map(ridge,cuts)))
import time; print("ratings done",time.process_time())
# --- squads: injuries and values as they stood the day before the game
lk=pd.read_parquet(D+"link.pq").set_index("player_id").tm; tm=np.array([lk.get(c,-1) for c in pid.categories],dtype=int)
inj=pd.read_csv(TM+"player_injuries/player_injuries_updated_20260929.csv",usecols=["player_id","from_date","end_date","injury_reason"],parse_dates=["from_date","end_date"]).dropna(subset=["from_date"])
inj["end_date"]=inj.end_date.fillna(inj.from_date+pd.Timedelta(days=30)); IJ={k:g[["from_date","end_date"]].to_numpy("datetime64[D]") for k,g in inj[inj.player_id.isin(set(tm))].groupby("player_id")}
mv=pd.read_csv(TM+"player_market_value/player_market_value.csv",parse_dates=["date_unix"]); mv=mv[mv.player_id.isin(set(tm))].sort_values("date_unix"); MV={k:(g.date_unix.to_numpy("datetime64[D]"),g.value.to_numpy(float)) for k,g in mv.groupby("player_id")}
by={k:(g.p.to_numpy(),g.mins.to_numpy(),g.is_starter.to_numpy(bool)) for k,g in lu.groupby(["i","sg"])}
hist={}; rows=[]; mon=None; day=df.Date.to_numpy("datetime64[D]")
for i in range(len(df)):
    k=(df.Date[i].year,df.Date[i].month)
    if k!=mon and dn[i]>330: r=RR[int(dn[i])]; mon=k
    for t,sg,side in((df.HomeTeam[i],1,"h"),(df.AwayTeam[i],-1,"a")):
        q=hist.setdefault(t,[]); f={"i":i,"side":side}
        if len(q)>=5 and mon:
            m=np.zeros(NP); 
            for p_,mm,_ in q[-10:]: m[p_]+=mm
            sq=np.flatnonzero(m); sh=m[sq]/m[sq].sum()*11
            d=day[i]; out=np.array([any((x[0]<d)&(x[1]>=d) for x in IJ.get(tm[p_],())) for p_ in sq]); known=tm[sq]>0
            f["exp_rating"]=(r[sq]*sh).sum(); av=np.where(out,0,sh); f["fit_rating"]=(r[sq]*av).sum()/max(av.sum(),1)*11
            last=q[-1]; f["lastxi_rating"]=r[last[0][last[2]]].sum()
            f["inj_n"]=out.sum(); f["inj_share"]=sh[out].sum(); f["inj_impact"]=(np.maximum(r[sq],0)*sh)[out].sum()
            val=np.full(len(sq),np.nan)
            for n,p_ in enumerate(sq):
                z=MV.get(tm[p_])
                if z is not None:
                    e=np.searchsorted(z[0],d)-1
                    if e>=0: val[n]=z[1][e]
            g_=~np.isnan(val)&(val>0)
            if sh[g_].sum()>4: f["log_value"]=np.log((val[g_]*sh[g_]).sum()/sh[g_].sum()); f["inj_value"]=np.nansum(np.where(out&g_,val*sh,0))/np.nansum(np.where(g_,val*sh,0))
        b=by.get((i,sg))
        if b is not None and mon and (b[2].sum()>=10): f["xi_rating"]=r[b[0][b[2]]].sum()
        rows.append(f)
        if b is not None and b[1].sum()>0: q.append(b)
F=pd.DataFrame(rows)
put(F,["exp_rating","lastxi_rating"],"player_impact"); put(F,["inj_n","inj_share","inj_impact","inj_value"],"injuries"); put(F,["log_value"],"value"); put(F,["xi_rating"],"actual_xi")
put(F,["fit_rating"],"fit_rating"); S["player_inj"]=S["player_impact"]+S["injuries"]+S["fit_rating"]
# --- referee: past home-win and draw tendency, shrunk
rf=pd.read_parquet(D+"ref.pq").rename(columns={"ref":"rid"}); df=df.merge(rf.drop_duplicates(K),on=K,how="left")
for n,x in(("H",(df.FTR=="H")-df.mH.fillna(.45)),("D",(df.FTR=="D")-df.mD.fillna(.26))):
    q=x.where(df.FTR.notna()&df.rid.notna()).groupby(df.rid); df["ref_"+n]=(q.cumsum()-x.where(df.rid.notna()))/(q.cumcount()+30)
S["referee"]=["ref_H","ref_D"]
# --- repair: football-data's Serie A shot counts 2018-21 exclude blocked shots; use Opta's
S["feats"]=feats; pd.to_pickle((df,S),"t.pkl"); print(len(df),{k:len(v) for k,v in S.items()})
z=df[(df.Season>="1516")&df.FTR.notna()]; res=(z.FTR=="H").astype(float)-(z.FTR=="A")-(z.mH-z.mA); m=(z.FTR=="H").astype(float)-(z.FTR=="A")
print(pd.DataFrame({c:{"cover":z[c].notna().mean(),"corr_result":z[c].corr(m),"corr_beyond_odds":z[c].corr(res),"t":z[c].corr(res)*np.sqrt(z[c].notna().sum())} for c in["elo_diff","m_logit","xd_npxgD20","xr_d","xd_bigChanceCreatedD10","xd_touchesInOppBoxD10","xd_exp_rating","xd_fit_rating","xd_lastxi_rating","xd_xi_rating","xd_inj_n","xd_inj_share","xd_inj_impact","xd_inj_value","xd_log_value","ref_H"]}).T.round(3).to_string())
