# cut the 3 leagues out of the big Opta files
import pandas as pd, pyarrow.dataset as ds, pyarrow.compute as pc
D="/home/user/w/dl/"; C=["EPL","La_Liga","Serie_A"]
def cut(f,cols,out,key="competition"):
    d=ds.dataset(D+f); t=d.to_table(columns=cols,filter=pc.field(key).isin(C)).to_pandas(); t.to_parquet(D+out); print(out,len(t)); return t
fx=cut("opta_fixtures.parquet",["match_id","match_date","match_status","home_team","away_team","home_team_id","away_team_id","home_score","away_score","competition","season","local_date","referee_name"],"s_fix.pq")
print(fx.groupby(["competition","season","match_status"]).size().unstack().to_string())
x=cut("opta_xmetrics_bymatch.parquet",["match_id","player_id","team_id","xg","npxg","xa","xgot","chain_xg","gsaa","shots","goals","minutes","competition","season","team_name"],"s_xm.pq")
l=cut("opta_lineups.parquet",["match_id","match_date","player_id","player_name","team_id","team_name","team_position","position","shirt_number","is_starter","minutes_played","team_average_age","competition","season"],"s_lu.pq")
p=cut("opta_player_stats.parquet",["match_id","match_date","player_id","player_name","team_id","team_name","team_position","position","gameStarted","minsPlayed","home_score","away_score","competition","season","touches","totalScoringAtt","ontargetScoringAtt","bigChanceCreated","bigChanceMissed","bigChanceScored","touchesInOppBox","penAreaEntries","successfulFinalThirdPasses","accuratePass","totalPass","goals","goalAssist","totalAttAssist","possWonAtt3rd","wonTackle","interceptionWon","duelWon","duelLost","progressiveCarries","errorLeadToShot","ballRecovery","saves"],"s_ps.pq")
for n,d in (("xm",x),("lu",l),("ps",p)): print(n,d.groupby(["season","competition"]).match_id.nunique().unstack().to_string())
