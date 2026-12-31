"""Build the JSON files the dashboard reads: python site_data.py  ->  site/*.json

Run after `predictor.py predict` / `track`. Each file is {"rows": [...], "meta": [...]}.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import predictor as P

OUT = P.HERE / "site"
NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}


def clean(df):
    return json.loads(df.to_json(orient="records", date_format="iso", double_precision=3))


def save(name, rows, note):
    OUT.mkdir(exist_ok=True)
    meta = [{"label": "Built by", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Note", "value": note},
            {"label": "Built at", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    print(name, len(rows))


def main():
    df = P.add_elo(P.add_espn(P.load()))
    cur = df[df.Season == P.CURRENT]
    played = cur[cur.FTR.notna()]

    # long form: one row per team per played match this season
    pts = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}
    long = pd.concat([
        pd.DataFrame({"Div": played.Div, "Date": played.Date, "team": played.HomeTeam, "opp": played.AwayTeam,
                      "venue": "H", "gf": played.FTHG, "ga": played.FTAG, "sh": played.HS, "sot": played.HST,
                      "poss": played.poss_h, "elo": played.elo_h,
                      "pts": played.FTR.map(lambda r: pts[r][0])}),
        pd.DataFrame({"Div": played.Div, "Date": played.Date, "team": played.AwayTeam, "opp": played.HomeTeam,
                      "venue": "A", "gf": played.FTAG, "ga": played.FTHG, "sh": played.AS, "sot": played.AST,
                      "poss": played.poss_a, "elo": played.elo_a,
                      "pts": played.FTR.map(lambda r: pts[r][1])})]).sort_values("Date", kind="stable")
    long["res"] = long.pts.map({3: "W", 1: "D", 0: "L"})

    # current rating = pre-match Elo of each team's next fixture (that row already includes every played game)
    upcoming = cur[cur.FTR.isna()]
    now_elo = pd.concat([upcoming[["HomeTeam", "elo_h"]].set_axis(["team", "elo"], axis=1),
                         upcoming[["AwayTeam", "elo_a"]].set_axis(["team", "elo"], axis=1)]).groupby("team").elo.first()

    g = long.groupby(["Div", "team"])
    teams = pd.DataFrame({
        "played": g.size(), "won": g.res.apply(lambda s: (s == "W").sum()),
        "drawn": g.res.apply(lambda s: (s == "D").sum()), "lost": g.res.apply(lambda s: (s == "L").sum()),
        "gf": g.gf.sum(), "ga": g.ga.sum(), "points": g.pts.sum(),
        "form": g.res.apply(lambda s: "".join(s.tail(5))),
        "possession": g.poss.mean().round(1), "shots_pg": g.sh.mean().round(1),
        "gf_pg": g.gf.mean().round(2), "ga_pg": g.ga.mean().round(2),
        "last_elo": g.elo.last(),
    }).reset_index()
    teams["gd"] = teams.gf - teams.ga
    teams["rating"] = teams.team.map(now_elo).fillna(teams.last_elo).round(0).astype(int)
    teams["league"] = teams.Div.map(P.LEAGUES)
    teams = teams.sort_values(["Div", "points", "gd", "gf"], ascending=[True, False, False, False])
    teams["pos"] = teams.groupby("Div").cumcount() + 1
    teams = teams.drop(columns="last_elo")
    save("teams", clean(teams), "League table, form and strength rating (Elo) for the current season.")

    hist = long[["Div", "Date", "team", "opp", "venue", "gf", "ga", "res", "elo"]].copy()
    hist["elo"] = hist.elo.round(0).astype(int)
    hist["Date"] = hist.Date.dt.strftime("%Y-%m-%d")
    hist["league"] = hist.Div.map(P.LEAGUES)
    save("results", clean(hist), "Every played match this season, one row per team, with its pre-match Elo rating.")

    pred = pd.read_csv(P.HERE / "predictions_latest.csv")
    pred["pick_label"] = pred.pick.map(NAMES)
    pred["confidence"] = [r[f"p{r.pick}"] for _, r in pred.iterrows()]  # chance of the pick (may not be the max)
    pred["match"] = pred.HomeTeam + " v " + pred.AwayTeam
    for c, p in (("home_pct", "pH"), ("draw_pct", "pD"), ("away_pct", "pA"), ("conf_pct", "confidence")):
        pred[c] = (pred[p] * 100).round().astype(int)
    save("predictions", clean(pred), "Model probabilities for upcoming fixtures (blend of logistic regression and XGBoost).")

    log = pd.read_csv(P.HERE / "predictions_log.csv", parse_dates=["Date"])
    res = P.load()[["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].dropna()
    m = log.merge(res, on=["Div", "Date", "HomeTeam", "AwayTeam"])
    m["correct"] = (m.pick == m.FTR).astype(int)
    m["prob_of_result"] = [r[f"p{r.FTR}"] for _, r in m.iterrows()] if len(m) else []
    m["Date"] = m.Date.dt.strftime("%Y-%m-%d")
    m["match"] = m.HomeTeam + " v " + m.AwayTeam
    m["score"] = m.FTHG.astype("Int64").astype(str) + "-" + m.FTAG.astype("Int64").astype(str)
    m["pick_label"], m["result_label"] = m.pick.map(NAMES), m.FTR.map(NAMES)
    save("tracking", clean(m.sort_values("Date")), "Each logged prediction (last one before kickoff) scored against the real result.")

    bt = pd.read_csv(P.HERE / "backtest.csv")
    bt["acc_pct"] = (bt.accuracy * 100).round(1)
    bt["season_label"] = bt.season.astype(str).map(lambda s: f"20{s[:2]}-{s[2:]}")
    save("backtest", clean(bt), "Held-out test seasons: model trained only on earlier seasons.")


if __name__ == "__main__":
    main()
