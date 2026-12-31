"""Is the injury file right? Of players listed as out on a match day, how many actually played? Also agreement with withqwerty's per-game status."""
import pandas as pd, numpy as np, json, glob
D="/home/user/w/dl/"; lk=pd.read_parquet(D+"link.pq")[["player_id","tm"]]
i=pd.read_csv("/home/user/salimt/football-datasets/datalake/transfermarkt/player_injuries/player_injuries_updated_20260929.csv",parse_dates=["from_date","end_date"]).rename(columns={"player_id":"tm"}).dropna(subset=["from_date","end_date"])
lu=pd.read_parquet(D+"s_lu.pq"); lu["d"]=pd.to_datetime(lu.match_date.str[:10]); lu=lu[lu.d>="2015-08-01"].merge(lk,on="player_id")
x=lu.merge(i[["tm","from_date","end_date"]],on="tm"); x=x[(x.from_date<x.d)&(x.end_date>=x.d)].drop_duplicates(["match_id","player_id"])
played=x.minutes_played.fillna(0)>0; print("on team sheet while listed injured",len(x),"played",played.sum(),"of",(lu.minutes_played.fillna(0)>0).sum(),"appearances =",round(played.sum()/(lu.minutes_played.fillna(0)>0).sum()*100,2),"%")
a=[]
for f in glob.glob("/home/user/withqwerty/availability-data/raw/*/*/*.json"):
    if f.split("/")[-3] not in("GB1","ES1","IT1"): continue
    j=json.load(open(f))
    for c in j["competitions"]:
        if c["code"]==f.split("/")[-3]:
            for p in c["players"]:
                n=sum(m["status"]=="injured" for m in p["matches"]); a.append((int(p["tmId"]),int(f.split("/")[-2]),str(j.get("scrapedAt","")),n,sum(m["status"]=="suspended" for m in p["matches"])))
a=pd.DataFrame(a,columns=["tm","s","at","inj","sus"]); print("availability-data rows",len(a),"last scrape",a["at"].max())
i["s"]=i.from_date.dt.year-(i.from_date.dt.month<7); g=i.groupby(["tm","s"]).games_missed.sum().rename("gm").reset_index()
m=a.merge(g,on=["tm","s"],how="left").fillna({"gm":0}); print("players with 1+ injured league games:",(m.inj>0).sum(),"of whom in the injury file:",round((m.gm[m.inj>0]>0).mean()*100,1),"% ; corr games missed",round(m.inj.corr(m.gm),3))
