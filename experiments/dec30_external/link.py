"""Opta player id -> 11footy id (same match, club, shirt number) -> birth date -> Transfermarkt id (birth date + name)."""
import pandas as pd, sqlite3, unicodedata, re, verify as V
from rapidfuzz import fuzz
D=V.D; K=V.K
fr=[]; mt=[]
for f,d in (("england.premier-league","E0"),("spain.la-liga","SP1"),("italy.serie-a","I1")):
    c=sqlite3.connect(D+f+".db")
    mt.append(pd.read_sql("select match_id mid11,local_date Date,h.name h,a.name a,home_team_id ht,away_team_id at,(select referee_id from match_officials o where o.match_id=m.match_id and role like '%eferee%' limit 1) ref from matches m join teams h on h.team_id=home_team_id join teams a on a.team_id=away_team_id join seasons z using(season_id) where z.season>=2013 and m.status='played'",c).assign(Div=d))
    fr.append(pd.read_sql("select match_id mid11,team_id,player_id p11,shirt_number sn from match_players where shirt_number is not null",c))
    if d=="E0": print(pd.read_sql("select role,count(*) n from match_officials group by 1",c).to_string())
m=pd.concat(mt); m["Date"]=pd.to_datetime(m.Date); nm=V.names(m); m["HomeTeam"],m["AwayTeam"]=m.h.map(nm),m.a.map(nm)
j=pd.read_parquet(D+"opta_joined.pq"); m=m.merge(j[K+["match_id"]],on=K); m[K+["ref"]].to_parquet(D+"ref.pq")
e=pd.concat(fr).merge(m,on="mid11"); e["team_position"]=(e.team_id==e.ht).map({True:"home",False:"away"})
lu=pd.read_parquet(D+"s_lu.pq"); 
x=lu.merge(e[["match_id","team_position","p11","sn"]],left_on=["match_id","team_position","shirt_number"],right_on=["match_id","team_position","sn"])
n=x.groupby(["player_id","p11"]).size().reset_index(name="n").sort_values("n",ascending=False); tot=n.groupby("player_id").n.sum()
n=n.drop_duplicates("player_id").drop_duplicates("p11"); n["share"]=n.n/n.player_id.map(tot); n=n[n.share>.6]
pl=pd.read_sql("select player_id p11,name,birth_date from players",sqlite3.connect(D+"players.db")); n=n.merge(pl,on="p11")
norm=lambda s: re.sub("[^a-z ]","",unicodedata.normalize("NFKD",re.sub(r"\(\d+\)","",str(s))).encode("ascii","ignore").decode().lower().replace("-"," ")).strip()
o=pd.read_parquet(D+"s_pl.pq").drop_duplicates("player_id").set_index("player_id"); n["on"]=[norm(f"{o.first_name.get(i)} {o.last_name.get(i)}") for i in n.player_id]; n["kn"]=[norm(o.player_name.get(i)) for i in n.player_id]; n["en"]=n.name.map(norm)
print("opta players",lu.player_id.nunique(),"linked to 11footy",len(n),"names agree",sum(fuzz.token_set_ratio(a,b)>=60 or fuzz.token_set_ratio(k,b)>=60 for a,k,b in zip(n.on,n.kn,n.en))/len(n))
t=pd.read_csv("/home/user/salimt/football-datasets/datalake/transfermarkt/player_profiles/player_profiles.csv",usecols=["player_id","player_name","date_of_birth"]).rename(columns={"player_id":"tm","date_of_birth":"birth_date"}); t["tn"]=t.player_name.map(norm)
c=n.dropna(subset=["birth_date"]).merge(t,on="birth_date"); c["s"]=[max(fuzz.token_set_ratio(b,a),fuzz.token_set_ratio(b,k),fuzz.token_set_ratio(b,e)) for a,k,e,b in zip(c.on,c.kn,c.en,c.tn)]
c=c[c.s>=75].sort_values("s",ascending=False).drop_duplicates("player_id").drop_duplicates("tm"); print("linked to Transfermarkt",len(c),"with dob",n.birth_date.notna().mean())
# no birth date: accept only an exact full name that is unique in Transfermarkt and plays in 2010s-20s age range
u=t[t.birth_date.between("1974","2010")]; u=u[~u.tn.duplicated(keep=False)]; r=n[~n.player_id.isin(c.player_id)&n.birth_date.isna()]
two=pd.concat([r.assign(tn=r.en),r.assign(tn=r.on),r.assign(tn=[norm(f"{o.known_name.get(i)}") for i in r.player_id])]); two=two[two.tn.str.contains(" ")].merge(u[["tm","tn"]],on="tn").drop_duplicates("player_id").drop_duplicates("tm"); two=two[~two.tm.isin(c.tm)]
print("added by unique exact name",len(two)); c=pd.concat([c,two.assign(s=100)])
c[["player_id","tm","on","tn","s"]].to_parquet(D+"link.pq"); print(c.sort_values("s").head(8)[["on","kn","tn","s"]].to_string())
w=lu.assign(mins=lu.minutes_played.fillna(0)); w["l"]=w.player_id.isin(c.player_id); print("share of minutes linked by season",(w[w.l].groupby("season").mins.sum()/w.groupby("season").mins.sum()).round(3).to_dict())
