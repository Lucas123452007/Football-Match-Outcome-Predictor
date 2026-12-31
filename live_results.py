"""Live scores for logged predictions, from ESPN: python live_results.py  ->  site/scores.json

Needs only pandas (no model). One row per logged prediction, with ESPN's state (pre / in / post),
the score, whether our pick and the bookmaker favourite were right, and the DraftKings price of each
(for finished games the last price before kickoff), which the dashboard's $10 bets use.
"""
import difflib, json, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from espn import decimal, dig, get

HERE = Path(__file__).parent
DATA = HERE / "data"
SLUG = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1"}
LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A"}
NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
OUT = HERE / "site" / "scores.json"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def fd_matches():
    cols = ["Div", "Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]
    files = sorted(f for lg in SLUG for f in DATA.glob(f"{lg}_*.csv"))
    recent = [f for f in files if f.stem.split("_")[1] >= "2425"] + [DATA / "fixtures.csv"]
    df = pd.concat(pd.read_csv(f, encoding="utf-8-sig", encoding_errors="ignore", on_bad_lines="skip")
                   .reindex(columns=cols) for f in recent)
    df = df[df.Div.isin(SLUG)].dropna(subset=["HomeTeam"])
    df["Date"] = pd.to_datetime(df.Date, dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
    return df.drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="last")


def name_map(fd):
    """ESPN name -> football-data name, by which pair shares the most match days (as predictor.add_espn)."""
    em = pd.read_csv(DATA / "espn_matches.csv")
    em["Date"] = em.Date.astype(str)
    both = pd.concat([fd[["Div", "Date", "HomeTeam"]].set_axis(["Div", "Date", "fd"], axis=1),
                      fd[["Div", "Date", "AwayTeam"]].set_axis(["Div", "Date", "fd"], axis=1)]).merge(
        pd.concat([em[["Div", "Date", "espn_home"]].set_axis(["Div", "Date", "espn"], axis=1),
                   em[["Div", "Date", "espn_away"]].set_axis(["Div", "Date", "espn"], axis=1)]), on=["Div", "Date"])
    pairs = both.groupby(["fd", "espn"]).size().sort_values(ascending=False).reset_index()
    return pairs.drop_duplicates("espn").drop_duplicates("fd").set_index("espn").fd.to_dict()


def scoreboard(div, day):
    out = []
    for e in get(f"{ESPN}/{SLUG[div]}/scoreboard?dates={day.replace('-', '')}").get("events", []):
        c = e["competitions"][0]
        t = {x["homeAway"]: x for x in c["competitors"]}
        st = c["status"]["type"]
        off = st["state"] == "post" and not st.get("completed")  # postponed or abandoned: no result, no bet
        o = (c.get("odds") or [None])[0]
        price = lambda k: decimal(dig(o, "moneyline", k, "close", "odds"))
        out.append({"Div": div, "event": e["id"], "home": t["home"]["team"]["displayName"], "away": t["away"]["team"]["displayName"],
                    "hg": t["home"].get("score"), "ag": t["away"].get("score"), "kickoff": e["date"],
                    "state": "pre" if off else st["state"], "detail": st.get("shortDetail", ""),
                    "odds": {"H": price("home"), "D": price("draw"), "A": price("away")}})
    return out


def last_prices(g):
    """DraftKings' win/draw/loss prices at kickoff. ESPN drops them from the scoreboard once a game starts
    but keeps them on the match page."""
    picks = get(f"{ESPN}/{SLUG[g['Div']]}/summary?event={g['event']}").get("pickcenter") or []
    o = next((x for x in picks if "draftkings" in dig(x, "provider", "name").lower().replace(" ", "")), None)
    return {"H": decimal(dig(o, "homeTeamOdds", "moneyLine")), "D": decimal(dig(o, "drawOdds", "moneyLine")),
            "A": decimal(dig(o, "awayTeamOdds", "moneyLine"))}


def saved_prices():
    """Prices already fetched for finished games: they do not change, so each match page is read once."""
    try:
        rows = json.loads(OUT.read_text())["rows"]
    except (OSError, ValueError, KeyError):
        return {}
    return {(r["Div"], r["Date"], r["match"]): {k: r[f"odds_{k}"] for k in "HDA"} for r in rows
            if r["state"] == "post" and all(r.get(f"odds_{k}") for k in "HDA")}


def main():
    log = pd.read_csv(HERE / "predictions_log.csv")
    log["Date"] = pd.to_datetime(log.Date).dt.strftime("%Y-%m-%d")
    fd = fd_matches()
    log = log.merge(fd, on=["Div", "Date", "HomeTeam", "AwayTeam"], how="left")
    names = name_map(fd)
    teams = {div: sorted(set(log[log.Div == div].HomeTeam) | set(log[log.Div == div].AwayTeam)) for div in SLUG}

    def to_fd(div, n):
        if n in names:
            return names[n]
        close = difflib.get_close_matches(n, teams[div], n=1, cutoff=0.5)
        return close[0] if close else n

    days = {(r.Div, d) for r in log.itertuples() for d in
            (r.Date, (datetime.fromisoformat(r.Date) + timedelta(days=1)).strftime("%Y-%m-%d"))}
    games, saved, todo = {}, saved_prices(), []
    with ThreadPoolExecutor(12) as ex:
        for found in ex.map(lambda k: scoreboard(*k), sorted(days)):
            for g in found:
                games[(g["Div"], to_fd(g["Div"], g["home"]), to_fd(g["Div"], g["away"]))] = g
        for r in log.itertuples():
            g = games.get((r.Div, r.HomeTeam, r.AwayTeam))
            if g and g["state"] != "pre":
                old = saved.get((r.Div, r.Date, f"{r.HomeTeam} v {r.AwayTeam}")) if g["state"] == "post" else None
                if old:
                    g["odds"] = old
                else:
                    todo.append(g)
        for g, odds in zip(todo, ex.map(last_prices, todo)):
            g["odds"] = odds

    rows = []
    for r in log.itertuples():
        g = games.get((r.Div, r.HomeTeam, r.AwayTeam), {})
        state = g.get("state", "pre")
        hg, ag = (int(g["hg"]), int(g["ag"])) if state != "pre" and g.get("hg") not in (None, "") else (None, None)
        res = None if hg is None else "H" if hg > ag else "A" if ag > hg else "D"
        odds = g.get("odds") or dict.fromkeys("HDA")
        # favourite: the one logged with the pick, else Bet365's early odds, else DraftKings
        b365 = {k: getattr(r, f"B365{k}") for k in "HDA"}
        bookie = r.book_pick if pd.notna(r.book_pick) else next(
            (min(o, key=o.get) for o in (b365, odds) if all(pd.notna(v) for v in o.values())), None)
        rows.append({
            "Div": r.Div, "League": LEAGUES[r.Div], "Date": r.Date, "kickoff": g.get("kickoff"),
            "match": f"{r.HomeTeam} v {r.AwayTeam}", "HomeTeam": r.HomeTeam, "AwayTeam": r.AwayTeam,
            "state": state, "detail": g.get("detail", ""), "home_goals": hg, "away_goals": ag,
            "score": None if hg is None else f"{hg}-{ag}",
            "pick": r.pick, "pick_label": NAMES[r.pick], "confidence": getattr(r, f"p{r.pick}"), "pick_pct": round(100 * getattr(r, f"p{r.pick}")),
            "bookie_pick": bookie, "bookie_label": NAMES.get(bookie),
            "odds_H": odds["H"], "odds_D": odds["D"], "odds_A": odds["A"],
            "pick_odds": odds[r.pick], "bookie_odds": odds.get(bookie),
            "result": res if state == "post" else None, "result_label": NAMES.get(res) if state == "post" else None,
            "correct": None if state != "post" else int(r.pick == res),
            "bookie_correct": None if state != "post" or not bookie else int(bookie == res),
            "result_pct": None if state != "post" else round(100 * getattr(r, f"p{res}")),
        })
    OUT.parent.mkdir(exist_ok=True)
    meta = [{"label": "live_results.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Built at", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    OUT.write_text(json.dumps({"rows": rows, "meta": meta}))
    done = [x for x in rows if x["state"] == "post"]
    print(f"{len(rows)} predictions, {len(done)} finished, {sum(x['correct'] for x in done)} correct, "
          f"{sum(1 for x in rows if x['state'] == 'in')} in play")
    no_price = [x["match"] for x in done if not x["pick_odds"]]
    if no_price:
        print("no DraftKings price for:", no_price)
    unmatched = [x["match"] for x in rows if (x["Div"], x["HomeTeam"], x["AwayTeam"]) not in games]
    if unmatched:
        print("no ESPN game found for:", unmatched)


if __name__ == "__main__":
    main()
