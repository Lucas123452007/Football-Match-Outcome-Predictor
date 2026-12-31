"""Join each outside source to our own football-data matches and measure agreement.  python verify.py"""
import sys; sys.path.insert(0,"/home/user/w/bt")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, sqlite3, predictor as P
D="/home/user/w/dl/"; K=["Div","Date","HomeTeam","AwayTeam"]
raw=pd.concat([pd.read_csv(f,encoding="utf-8-sig",encoding_errors="ignore",on_bad_lines="skip").assign(Season=f.stem[-4:]) for f in sorted(P.DATA.glob("*_[0-9]*.csv"))]).dropna(subset=["HomeTeam","FTR"])
raw["Date"]=pd.to_datetime(raw.Date,dayfirst=True,format="mixed"); raw=raw.drop_duplicates(K).reset_index(drop=True)
def names(o):
    """their team name -> ours: the pair sharing most (date, league) match days. o: Div, Date, h, a"""
    f=lambda d,h,a,n: pd.concat([d[["Div","Date",c]].rename(columns={c:n}) for c in (h,a)])
    b=f(raw,"HomeTeam","AwayTeam","fd").merge(f(o,"h","a","x"),on=["Div","Date"]).groupby(["fd","x"]).size().sort_values(ascending=False).reset_index()
    return b.drop_duplicates("x").set_index("x").fd   # several source names may be one club
def join(o,label):
    m=names(o); o=o.assign(HomeTeam=o.h.map(m),AwayTeam=o.a.map(m))
    o=o.drop_duplicates(K)
    j=raw.merge(o,on=K,how="inner",suffixes=("","_o")); 
    # games on a different date (time zones, corrections): same season and pairing
    left=raw.merge(j[K],on=K,how="left",indicator=True).query("_merge=='left_only'")
    print(f"\n## {label}: {len(o)} games, {len(j)} matched on date+teams; scores agree {((j.hg==j.FTHG)&(j.ag==j.FTAG)).mean():.4%}")
    bad=j[(j.hg!=j.FTHG)|(j.ag!=j.FTAG)]; print(bad[K+["FTHG","FTAG","hg","ag"]].head(8).to_string(index=False) if len(bad) else "no score mismatch")
    return j
def cmp(j,a,b,n): 
    d=j[[a,b]].dropna().astype(float); print(f"   {n}: n={len(d)} corr={d.corr().iloc[0,1]:.3f} means {d[a].mean():.2f}/{d[b].mean():.2f} exact={np.isclose(d[a],d[b]).mean():.1%} meanabsdiff={(d[a]-d[b]).abs().mean():.2f}")
if __name__=="__main__":
    # Opta (pannadata)
    fx=pd.read_parquet(D+"s_fix.pq"); fx=fx[(fx.season>="2013")&(fx.match_status!="Fixture")]
    ps=pd.read_parquet(D+"s_ps.pq"); xm=pd.read_parquet(D+"s_xm.pq")
    t=ps.groupby(["match_id","team_id"])[["totalScoringAtt","ontargetScoringAtt","bigChanceCreated","touchesInOppBox"]].sum()
    x=xm.groupby(["match_id","team_id"])[["xg","npxg","xgot","xa"]].sum(); t=t.join(x)
    o=fx.rename(columns={"home_team":"h","away_team":"a","home_score":"hg","away_score":"ag"}); o["Div"]=o.competition.map({"EPL":"E0","La_Liga":"SP1","Serie_A":"I1"}); o["Date"]=pd.to_datetime(o.local_date.fillna(o.match_date).str[:10])
    o[["hg","ag"]]=o[["hg","ag"]].astype(float)
    for s in ("home","away"): o=o.merge(t.add_prefix(s[0]+"_"),left_on=["match_id",s+"_team_id"],right_index=True,how="left")
    j=join(o,"Opta via pannadata"); cmp(j,"HS","h_totalScoringAtt","home shots"); cmp(j,"AST","a_ontargetScoringAtt","away SOT"); cmp(j,"HxG","h_xg","xG vs football-data xG"); cmp(j,"AxG","a_xg","away xG same")
    j.to_parquet(D+"opta_joined.pq"); print(j.groupby("Season").h_xg.agg(["size","count","mean"]).T.round(2).to_string())
    print("goals per xG by season",(j.assign(g=j.FTHG+j.FTAG,x=j.h_xg+j.a_xg).groupby("Season")[["g","x"]].sum().pipe(lambda d:d.g/d.x)).round(2).to_dict())
    # 11footy
    fr=[]
    for f,d in (("england.premier-league","E0"),("spain.la-liga","SP1"),("italy.serie-a","I1")):
        c=sqlite3.connect(D+f+".db")
        fr.append(pd.read_sql("""with x as (select match_id,team_id,sum(xg) xg from shots where layer='tracked' group by 1,2)
          select m.match_id mid11, m.local_date Date,h.name h,a.name a,m.home_goals hg,m.away_goals ag,xh.xg h11,xa.xg a11
          from matches m join teams h on h.team_id=m.home_team_id join teams a on a.team_id=m.away_team_id join seasons z using(season_id)
          left join x xh on xh.match_id=m.match_id and xh.team_id=m.home_team_id left join x xa on xa.match_id=m.match_id and xa.team_id=m.away_team_id
          where z.season>=2013 and m.status='played'""",c).assign(Div=d))
    e=pd.concat(fr); e["Date"]=pd.to_datetime(e.Date); q=join(e,"11footy"); cmp(q,"HxG","h11","home xG vs football-data")
    z=j.merge(q[K+["h11","a11"]],on=K); cmp(z,"h_xg","h11","11footy xG vs Opta-model xG")
    # xgmind
    g=pd.read_csv("/home/user/ddzyx/xgmind-football-xg-dataset/data/european_football_xg_matches.csv"); g=g[g.league.isin(["Premier League","La Liga","Serie A"])&g.country.isin(["England","Spain","Italy"])]
    g["Div"]=g.country.map({"England":"E0","Spain":"SP1","Italy":"I1"}); g["Date"]=pd.to_datetime(g.match_date.str[:10]); g=g.rename(columns={"home_team":"h","away_team":"a","home_score":"hg","away_score":"ag"})
    q=join(g,"xgmind"); cmp(q,"HS","shots_total_home","shots"); cmp(q,"HxG","xg_home","vs football-data xG"); z=j.merge(q[K+["xg_home"]],on=K); cmp(z,"h_xg","xg_home","xgmind vs Opta-model")
    # frozen Understat
    u=pd.read_parquet(D+"understat_roster.parquet"); print("\nunderstat roster", u.league_code.unique(), u.season_input.min(), u.season_input.max(), u.columns.tolist()[-4:])
