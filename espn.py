"""Fetch per-match possession and starting lineups from ESPN's public feed, incrementally.

    python espn.py      # fills data/espn_matches.csv and data/espn_lineups.csv (only new games are fetched)
"""
import json, urllib.request
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data"
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SLUG = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1"}
MATCHES, LINEUPS, RECENT = DATA / "espn_matches.csv", DATA / "espn_lineups.csv", DATA / "espn_recent.csv"


def get(url):
    for _ in range(3):
        try:
            return json.load(urllib.request.urlopen(url, timeout=30))
        except Exception:
            pass
    return {}


def scoreboard(div, day):
    rows = []
    for e in get(f"{BASE}/{SLUG[div]}/scoreboard?dates={day:%Y%m%d}").get("events", []):
        c = e["competitions"][0]
        if not c["status"]["type"].get("completed"):
            continue
        t = {x["homeAway"]: x for x in c["competitors"]}
        poss = {k: next((float(s["displayValue"]) for s in v.get("statistics", []) if s["name"] == "possessionPct"), None)
                for k, v in t.items()}
        rows.append({"Div": div, "Date": day.date(), "event": e["id"], "espn_home": t["home"]["team"]["displayName"],
                     "espn_away": t["away"]["team"]["displayName"], "poss_h": poss["home"], "poss_a": poss["away"]})
    return rows


def decimal(american):
    try:
        a = float(american)
    except (TypeError, ValueError):
        return None
    return round(1 + (a / 100 if a > 0 else 100 / -a), 3)


def dig(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def gap_rows(div, day):
    """Every game on a day, played or not, with score and DraftKings odds: fills football-data's lag."""
    rows = []
    for e in get(f"{BASE}/{SLUG[div]}/scoreboard?dates={day:%Y%m%d}").get("events", []):
        c = e["competitions"][0]
        st = c["status"]["type"]
        if st.get("name") in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"):
            continue
        t = {x["homeAway"]: x for x in c["competitors"]}
        done = bool(st.get("completed"))
        hg, ag = (int(t["home"]["score"]), int(t["away"]["score"])) if done else (None, None)
        stat = lambda side, n: next((float(x["displayValue"]) for x in t[side].get("statistics", []) if x["name"] == n), None) if done else None
        o = (c.get("odds") or [None])[0] or {}
        ml = lambda k: decimal(dig(o, "moneyline", k, "close", "odds"))
        tot = lambda k: decimal(dig(o, "total", k, "close", "odds"))
        h, d, a = ml("home"), ml("draw"), ml("away")
        ah = dig(o, "pointSpread", "home", "close", "line")
        ah = None if ah in (None, "") else float(ah)
        rows.append({"Div": div, "Date": day.date(), "kickoff": e["date"], "espn_home": t["home"]["team"]["displayName"],
                     "espn_away": t["away"]["team"]["displayName"], "FTHG": hg, "FTAG": ag,
                     "FTR": None if not done else "H" if hg > ag else "A" if ag > hg else "D",
                     "HS": stat("home", "totalShots"), "AS": stat("away", "totalShots"),
                     "HST": stat("home", "shotsOnTarget"), "AST": stat("away", "shotsOnTarget"),
                     "B365H": h, "B365D": d, "B365A": a, "AvgH": h, "AvgD": d, "AvgA": a,
                     "AHh": ah,
                     "B365>2.5": tot("over") if o.get("overUnder") == 2.5 else None,
                     "B365<2.5": tot("under") if o.get("overUnder") == 2.5 else None})
    return rows


def recent(fd):
    """ESPN games from the day after football-data's last result to 10 days ahead -> data/espn_recent.csv.
    ponytail: odds here are DraftKings (via ESPN) standing in for Bet365 until football-data catches up."""
    last = pd.to_datetime(fd.Date, dayfirst=True, format="mixed").max()
    todo = [(div, d) for div in SLUG for d in pd.date_range(last + timedelta(days=1), pd.Timestamp(date.today()) + timedelta(days=10))]
    with ThreadPoolExecutor(12) as ex:
        rows = [r for rs in ex.map(lambda k: gap_rows(*k), todo) for r in rs]
    out = pd.DataFrame(rows, columns=["Div", "Date", "kickoff", "espn_home", "espn_away", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST", "B365H", "B365D",
                                      "B365A", "AvgH", "AvgD", "AvgA", "AHh", "B365>2.5", "B365<2.5"])
    out.to_csv(RECENT, index=False)
    print(f"ESPN gap fill: {out.FTR.notna().sum()} results and {out.FTR.isna().sum()} fixtures after {last:%Y-%m-%d}")
    return {(r.Div, pd.Timestamp(r.Date)) for r in out.itertuples() if pd.notna(r.FTR)}


def lineup(div, event):
    d = get(f"{BASE}/{SLUG[div]}/summary?event={event}")
    return [{"event": event, "team": r["team"]["displayName"], "player": p["athlete"]["id"]}
            for r in d.get("rosters", []) for p in r.get("roster", []) if p.get("starter")]


def main():
    fd = pd.concat(pd.read_csv(f, encoding="utf-8-sig", encoding_errors="ignore", usecols=["Div", "Date", "FTR"])
                   .assign(season=f.stem.split("_")[1]) for lg in SLUG for f in DATA.glob(f"{lg}_*.csv"))
    fd = fd[fd.FTR.notna() & (fd.season >= "1415")]
    days = {(r.Div, d) for r in fd.itertuples() for d in [pd.to_datetime(r.Date, dayfirst=True, format="mixed")]}
    days |= recent(fd)  # possession and lineups for games football-data hasn't posted yet
    old = pd.read_csv(MATCHES, dtype={"event": str}) if MATCHES.exists() else pd.DataFrame(columns=["Div", "Date", "event"])
    done = {(r.Div, str(r.Date)) for r in old.itertuples()}
    todo = sorted(k for k in days if (k[0], str(k[1].date())) not in done)
    print(f"scoreboards to fetch: {len(todo)}")
    with ThreadPoolExecutor(12) as ex:
        new = [r for rows in ex.map(lambda k: scoreboard(*k), todo) for r in rows]
    matches = pd.concat([old, pd.DataFrame(new)]).drop_duplicates("event")
    matches.to_csv(MATCHES, index=False)

    lu = pd.read_csv(LINEUPS, dtype={"event": str, "player": str}) if LINEUPS.exists() else pd.DataFrame(columns=["event"])
    need = matches[~matches.event.astype(str).isin(set(lu.event))]
    print(f"lineups to fetch: {len(need)}")
    with ThreadPoolExecutor(12) as ex:
        new = [r for rows in ex.map(lambda r: lineup(r.Div, r.event), need.itertuples()) for r in rows]
    pd.concat([lu, pd.DataFrame(new)]).to_csv(LINEUPS, index=False)
    print(f"{len(matches)} matches, possession missing on {matches.poss_h.isna().sum()}")


if __name__ == "__main__":
    main()
