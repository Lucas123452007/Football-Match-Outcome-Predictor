"""European and domestic cup games from ESPN, one row per team per game -> cups.csv in the work dir.
   python cups.py WORKDIR"""
import sys, json, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
CUPS = ["uefa.champions","uefa.champions_qual","uefa.europa","uefa.europa_qual","uefa.europa.conf","uefa.europa.conf_qual","uefa.super_cup",
        "eng.fa","eng.league_cup","eng.charity","esp.copa_del_rey","esp.super_cup","ita.coppa_italia","ita.super_cup","fifa.cwc"]
def get(k):
    c, m = k
    u = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{c}/scoreboard?dates={m}&limit=900"
    for _ in range(4):
        try: return k, json.load(urllib.request.urlopen(u, timeout=40)).get("events", [])
        except urllib.error.HTTPError as e: err = e.code
        except Exception as e: err = repr(e)
    return k, err
months = [f"{p.year}{p.month:02d}" for p in pd.period_range("2014-07", "2027-01", freq="M")]
rows, bad = [], []
with ThreadPoolExecutor(12) as ex:
    for (c, m), ev in ex.map(get, [(c, m) for c in CUPS for m in months]):
        if not isinstance(ev, list): bad.append((c, m, ev)); continue
        for e in ev:
            k = e["competitions"][0]
            if k["status"]["type"]["name"] in ("STATUS_POSTPONED","STATUS_CANCELED","STATUS_ABANDONED"): continue
            for t in k["competitors"]:
                rows.append({"cup": c, "event": e["id"], "Date": e["date"][:10], "espn": t["team"]["displayName"]})
d = pd.DataFrame(rows).drop_duplicates(["event", "espn"]); d.to_csv(sys.argv[1] + "/cups.csv", index=False)
print(len(d), "failed:", len(bad), pd.Series([(b[0], b[2]) for b in bad]).value_counts().to_dict())
d["s"] = pd.to_datetime(d.Date).dt.to_period("Y"); print((d.groupby(["cup","s"]).size()/2).unstack().fillna(0).astype(int).to_string())
