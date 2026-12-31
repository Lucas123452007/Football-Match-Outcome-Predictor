"""Win/draw/loss predictor for Premier League, La Liga and Serie A.

    python predictor.py update     # latest results + fixtures (football-data.co.uk), possession + lineups (ESPN)
    python predictor.py backtest   # train on older seasons, test on the last two finished seasons
    python predictor.py predict    # probabilities for upcoming fixtures, logged to predictions_log.csv
    python predictor.py matchday   # on days with games: fetch current odds and redo the picks
    python predictor.py track      # score logged predictions against results so far
    python predictor.py review     # explain the wrong picks in the log; `review season` = this season, month by month
"""
import sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
from xgboost import XGBClassifier

HERE = Path(__file__).parent
DATA = HERE / "data"
LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A"}
SEASONS = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2013, 2027)]  # 1314 .. 2627
CURRENT = SEASONS[-1]
LABELS = ["H", "D", "A"]  # class order everywhere: home win, draw, away win
WINDOWS = (5, 10)
STATS = ["gf", "ga", "sf", "sa", "stf", "sta", "pts", "poss"]


def download(seasons):
    DATA.mkdir(exist_ok=True)
    urls = {f"{lg}_{s}.csv": f"https://www.football-data.co.uk/mmz4281/{s}/{lg}.csv" for s in seasons for lg in LEAGUES}
    urls["fixtures.csv"] = "https://www.football-data.co.uk/fixtures.csv"
    for name, url in urls.items():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        (DATA / name).write_bytes(urllib.request.urlopen(req, timeout=60).read())
    print(f"downloaded {len(urls)} files to {DATA}")


def load():
    cols = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST", "HxG", "AxG",
            "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "AHh", "B365>2.5", "B365<2.5", "kickoff"]
    frames = []
    for f in sorted(f for lg in LEAGUES for f in DATA.glob(f"{lg}_*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="ignore", on_bad_lines="skip")
        d["Season"] = f.stem.split("_")[1]
        frames.append(d.reindex(columns=cols + ["Season"]))
    played = pd.concat(frames).dropna(subset=["HomeTeam", "FTR"])
    fx = pd.read_csv(DATA / "fixtures.csv", encoding="utf-8-sig", encoding_errors="ignore")
    fx = fx[fx.Div.isin(LEAGUES)].reindex(columns=cols).assign(Season=CURRENT)
    df = pd.concat([played, fx], ignore_index=True)
    df["Date"] = pd.to_datetime(df.Date, dayfirst=True, format="mixed")
    # a fixture that has since been played appears twice; keep the played row
    df = df.sort_values(["Date", "FTR"], na_position="last").drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"])
    gap = DATA / "espn_recent.csv"
    if gap.exists():  # football-data posts results days late: ESPN fills its gap (results, fixtures, odds)
        key = ["Div", "Date", "HomeTeam", "AwayTeam"]
        es = pd.read_csv(gap, parse_dates=["Date"])
        name = espn_names(df)
        es["HomeTeam"], es["AwayTeam"] = es.espn_home.map(name), es.espn_away.map(name)
        es = es.dropna(subset=["HomeTeam", "AwayTeam"]).drop(columns=["espn_home", "espn_away"]).assign(Season=CURRENT)
        df, es = df.set_index(key), es.drop_duplicates(key).set_index(key)
        df = fresh_odds(df.combine_first(es), es).reset_index()[cols + ["Season"]]
    return df.sort_values("Date", kind="stable").reset_index(drop=True)


def fresh_odds(df, es):
    """Games still to play use ESPN's current odds, not the older ones in fixtures.csv.
    The handicap stays football-data's when it has one: ESPN's line is only ever a coarse half goal."""
    new = es.index[es.FTR.isna() & es[["B365H", "B365D", "B365A"]].notna().all(axis=1)]
    new = new.intersection(df.index[df.FTR.isna()])
    for group in (["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA"], ["B365>2.5", "B365<2.5"]):
        rows = es.loc[new, group].dropna()
        df.loc[rows.index, group] = rows
    return df


def espn_names(df):
    """ESPN team name -> football-data name: the true pair is the one that shares the most match days."""
    em = pd.read_csv(DATA / "espn_matches.csv", parse_dates=["Date"])
    both = pd.concat([df[["Div", "Date", "HomeTeam"]].rename(columns={"HomeTeam": "fd"}),
                      df[["Div", "Date", "AwayTeam"]].rename(columns={"AwayTeam": "fd"})]).merge(
        pd.concat([em[["Div", "Date", "espn_home"]].rename(columns={"espn_home": "espn"}),
                   em[["Div", "Date", "espn_away"]].rename(columns={"espn_away": "espn"})]), on=["Div", "Date"])
    pairs = both.groupby(["fd", "espn"]).size().sort_values(ascending=False).reset_index()
    return pairs.drop_duplicates("espn").drop_duplicates("fd").set_index("espn").fd


def add_espn(df):
    """Join ESPN possession and a lineup-based absence count (see espn.py)."""
    em = pd.read_csv(DATA / "espn_matches.csv", parse_dates=["Date"], dtype={"event": str})
    name = espn_names(df)
    em["HomeTeam"], em["AwayTeam"] = em.espn_home.map(name), em.espn_away.map(name)
    df = df.merge(em[["Div", "Date", "HomeTeam", "AwayTeam", "event", "poss_h", "poss_a"]],
                  on=["Div", "Date", "HomeTeam", "AwayTeam"], how="left")

    # absences: of a team's 11 most-used starters over its previous 10 games, how many missed its last game.
    # ponytail: ESPN has no injury lists, so this proxies injuries/suspensions/rotation; swap in a real
    # injury feed (e.g. API-Football, needs a key) if one becomes available.
    lu = pd.read_csv(DATA / "espn_lineups.csv", dtype={"event": str, "player": str})
    lu["team"] = lu.team.map(name)
    xi = lu.groupby(["event", "team"]).player.agg(frozenset).to_dict()
    long = pd.concat([df[["Date", f"{s}Team", "event"]].rename(columns={f"{s}Team": "team"}).assign(side=s[0].lower())
                      for s in ("Home", "Away")]).reset_index()
    long = long.sort_values(["Date", "index"], kind="stable")
    out = {}
    for team, g in long.groupby("team", sort=False):
        history = []  # starting XIs of played games, oldest first
        for r in g.itertuples():
            if len(history) >= 3:
                counts = pd.Series([p for s in history[-10:] for p in s]).value_counts()
                out[(r.index, r.side)] = len(set(counts.index[:11]) - history[-1])
            lineup = xi.get((r.event, team))
            if lineup:
                history.append(lineup)
    df["h_missing"] = [out.get((i, "h"), np.nan) for i in df.index]
    df["a_missing"] = [out.get((i, "a"), np.nan) for i in df.index]
    return df


def add_elo(df, k=20, home_adv=60, carry=0.75):
    """Pre-match Elo per team, updated with goal-difference weight; regressed to 1500 between seasons."""
    elo, season_of = {}, {}
    he, ae = np.empty(len(df)), np.empty(len(df))
    for i, r in enumerate(df.itertuples()):
        for t in (r.HomeTeam, r.AwayTeam):
            if t not in elo:
                elo[t] = 1420.0  # unseen team = usually promoted, start below average
            elif season_of[t] != r.Season:
                elo[t] = 1500 + carry * (elo[t] - 1500)
            season_of[t] = r.Season
        h, a = elo[r.HomeTeam], elo[r.AwayTeam]
        he[i], ae[i] = h, a
        if pd.isna(r.FTR):
            continue
        exp_h = 1 / (1 + 10 ** ((a - h - home_adv) / 400))
        score = {"H": 1, "D": 0.5, "A": 0}[r.FTR]
        delta = k * np.log1p(abs(r.FTHG - r.FTAG) or 1) * (score - exp_h)
        elo[r.HomeTeam], elo[r.AwayTeam] = h + delta, a - delta
    df["elo_h"], df["elo_a"] = he, ae
    df["elo_diff"] = he - ae
    return df


def add_form(df):
    """Rolling pre-match averages per team (all games, and home-only / away-only)."""
    pts = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}
    home = pd.DataFrame({"m": df.index, "team": df.HomeTeam, "venue": "h", "Date": df.Date,
                         "gf": df.FTHG, "ga": df.FTAG, "sf": df.HS, "sa": df.AS, "stf": df.HST, "sta": df.AST,
                         "pts": df.FTR.map(lambda r: pts[r][0] if r in pts else np.nan), "poss": df.poss_h})
    away = pd.DataFrame({"m": df.index, "team": df.AwayTeam, "venue": "a", "Date": df.Date,
                         "gf": df.FTAG, "ga": df.FTHG, "sf": df.AS, "sa": df.HS, "stf": df.AST, "sta": df.HST,
                         "pts": df.FTR.map(lambda r: pts[r][1] if r in pts else np.nan), "poss": df.poss_a})
    long = pd.concat([home, away]).sort_values(["Date", "m"], kind="stable")
    g = long.groupby("team")
    for w in WINDOWS:
        roll = g[STATS].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        long[[f"{c}{w}" for c in STATS]] = roll.values
    venue = long.groupby(["team", "venue"])
    long[["vpts", "vgf", "vga"]] = venue[["pts", "gf", "ga"]].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()).values
    long["rest"] = g.Date.diff().dt.days.clip(upper=14)
    feat = [c for c in long.columns if c[-1].isdigit() or c in ("vpts", "vgf", "vga", "rest")]
    h = long[long.venue == "h"].set_index("m")[feat].add_prefix("h_")
    a = long[long.venue == "a"].set_index("m")[feat].add_prefix("a_")
    return df.join(h).join(a)


def build():
    df = add_form(add_elo(add_espn(load())))
    df["d_missing"] = df.h_missing - df.a_missing
    for c in [c[2:] for c in df.columns if c.startswith("h_")]:
        df[f"d_{c}"] = df[f"h_{c}"] - df[f"a_{c}"]
    for lg in LEAGUES:
        df[f"lg_{lg}"] = (df.Div == lg).astype(int)
    # market inputs: average bookmaker 1X2 chances (Bet365 where no average), Asian handicap line, over 2.5 goals.
    # Dec 2026 strategy test: +0.6pp accuracy vs the bookmaker favourite over 2,742 games (experiments/).
    avg = 1 / df[["AvgH", "AvgD", "AvgA"]].to_numpy(dtype=float)
    df[["mH", "mD", "mA"]] = np.where(np.isnan(avg).any(1, keepdims=True), bookmaker_probs(df), avg / avg.sum(1, keepdims=True))
    df["m_logit"] = np.log(df.mH / df.mA)
    ou = 1 / df[["B365>2.5", "B365<2.5"]].to_numpy(dtype=float)
    df["m_over"] = ou[:, 0] / ou.sum(1)
    feats = ["elo_h", "elo_a", "elo_diff"] + [c for c in df.columns if c[:2] in ("h_", "a_", "d_", "lg")]
    return df, feats + ["mH", "mD", "mA", "m_logit", "AHh", "m_over"]


EDGE = 0.03  # go against the bookmaker's favourite only when the model's chance beats the market's by this much


def pick_rule(p, market):
    """Follow the market favourite unless the model's favourite has an edge > EDGE over the market's chance."""
    alt = p.argmax(1)
    if market is None:
        return alt
    m = np.asarray(market, dtype=float)
    fav = np.nan_to_num(m, nan=-1).argmax(1)
    edge = p[np.arange(len(p)), alt] - m[np.arange(len(p)), alt]
    return np.where(np.isnan(m).any(1) | ((alt != fav) & (edge > EDGE)), alt, fav)


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.7, min_child_weight=10, eval_metric="mlogloss"),
    }


def fit(model, X, y):
    # first ~6 rounds of each team's history have thin form data; median-fill keeps logistic happy
    return model.fit(X.fillna(X.median()), y.map(LABELS.index))


def proba(model, X, ref):
    return model.predict_proba(X.fillna(ref.median()))


def bookmaker_probs(df):
    inv = 1 / df[["B365H", "B365D", "B365A"]].to_numpy(dtype=float)
    return inv / inv.sum(1, keepdims=True)  # strip the margin


def score(y, p):
    yi = y.map(LABELS.index).to_numpy()
    onehot = np.eye(3)[yi]
    return {"n": len(y), "accuracy": accuracy_score(yi, p.argmax(1)),
            "log_loss": log_loss(yi, p, labels=[0, 1, 2]), "brier": ((p - onehot) ** 2).sum(1).mean()}


def backtest():
    df, feats = build()
    df = df[df.FTR.notna() & (df.Season >= "1415")]  # 1314 is warm-up for Elo/form
    rows = []
    for test_season in SEASONS[-3:-1]:  # last two finished seasons
        train, test = df[df.Season < test_season], df[df.Season == test_season]
        res = {"home always": np.tile([1, 0, 0], (len(test), 1)) * 0.98 + 0.01}
        for name, m in models().items():
            res[name] = proba(fit(m, train[feats], train.FTR), test[feats], train[feats])
        ok = test[["B365H", "B365D", "B365A"]].notna().all(1)
        res["blend"] = (res["logistic"] + res["xgboost"]) / 2
        for name, p in res.items():
            rows.append({"season": test_season, "model": name, **score(test.FTR, p)})
        live = pick_rule(res["blend"], test[["mH", "mD", "mA"]])  # what predict() actually picks
        rows.append({"season": test_season, "model": "blend + 3% odds rule (live picks)", "n": len(test),
                     "accuracy": (live == test.FTR.map(LABELS.index).to_numpy()).mean()})
        rows.append({"season": test_season, "model": "bookmaker (B365)",
                     **score(test.FTR[ok], bookmaker_probs(test[ok]))})
        # does accuracy improve as the season goes on? walk forward month by month, retraining each month
        if test_season == SEASONS[-2]:
            months = []
            for month, chunk in test.groupby(test.Date.dt.to_period("M")):
                tr = df[df.Date < chunk.Date.min()]
                p = proba(fit(models()["xgboost"], tr[feats], tr.FTR), chunk[feats], tr[feats])
                months.append({"month": str(month), **score(chunk.FTR, p)})
            print("\nWalk-forward by month, season", test_season, "(xgboost retrained before each month)")
            print(pd.DataFrame(months).round(3).to_string(index=False))
    out = pd.DataFrame(rows).round(3)
    print("\nHeld-out seasons\n" + out.to_string(index=False))
    out.to_csv(HERE / "backtest.csv", index=False)


def not_started(df, now=None):
    """Unplayed games that have not kicked off. Kickoff time unknown: only games after today count."""
    now = now or pd.Timestamp.now(tz="UTC")
    ko = pd.to_datetime(df.kickoff, utc=True)
    return df.FTR.isna() & np.where(ko.notna(), ko > now, df.Date > now.tz_localize(None).normalize())


def merge_log(old, new):
    """The latest pick wins. `new` must hold only games that have not started, so later picks never enter."""
    out = pd.concat([old, new]).drop_duplicates(["Div", "Date", "HomeTeam", "AwayTeam"], keep="last")
    return out.sort_values("Date", kind="stable")


def predict():
    df, feats = build()
    train = df[df.FTR.notna() & (df.Season >= "1415")]
    upcoming = df[not_started(df)]
    if upcoming.empty:
        sys.exit("no upcoming fixtures in data/fixtures.csv: run `update` first")
    lr, xgb = (fit(m, train[feats], train.FTR) for m in models().values())
    p = (proba(lr, upcoming[feats], train[feats]) + proba(xgb, upcoming[feats], train[feats])) / 2  # simple blend
    out = upcoming[["Div", "Date", "HomeTeam", "AwayTeam"]].copy()
    out["League"] = out.Div.map(LEAGUES)
    out[["pH", "pD", "pA"]] = p.round(3)
    out["pick"] = [LABELS[i] for i in pick_rule(p, upcoming[["mH", "mD", "mA"]])]
    # the bookmaker's view at prediction time, so the season scoreboard compares like with like
    out[["book_pH", "book_pD", "book_pA"]] = bookmaker_probs(upcoming).round(3)
    out["book_pick"] = [LABELS[i] if not np.isnan(r).any() else "" for i, r in
                        zip(np.nan_to_num(bookmaker_probs(upcoming), nan=-1).argmax(1), bookmaker_probs(upcoming))]
    out["Date"] = out.Date.dt.date
    out["predicted_on"] = pd.Timestamp.now().date()
    print(out.drop(columns="Div").to_string(index=False))
    out.to_csv(HERE / "predictions_latest.csv", index=False)
    log = HERE / "predictions_log.csv"
    if log.exists():  # the last prediction before kickoff is the one that gets scored
        old = pd.read_csv(log, parse_dates=["Date"])
        old["Date"] = old.Date.dt.date
        out = merge_log(old, out)
    out.to_csv(log, index=False)


def matchday():
    """Morning run on days with games: fetch current odds and redo the picks. Does nothing on other days."""
    __import__("espn").main()
    df = load()
    n = (not_started(df) & (df.Date == pd.Timestamp.now().normalize())).sum()
    if not n:
        print("NO GAMES TODAY: picks left as they are")
        return
    print(f"{n} games still to start today")
    predict()


def same_time_book(m):
    """The bookmaker's chances logged with each pick, so both sides had the same odds. Picks logged
    without odds are compared with the odds in the results file."""
    logged = m[["book_pH", "book_pD", "book_pA"]].to_numpy(dtype=float)
    return np.where(np.isnan(logged).any(1, keepdims=True), bookmaker_probs(m), logged / logged.sum(1, keepdims=True))


def track():
    log = pd.read_csv(HERE / "predictions_log.csv", parse_dates=["Date"])
    res = load()[["Div", "Date", "HomeTeam", "AwayTeam", "FTR", "B365H", "B365D", "B365A"]].dropna()
    m = log.merge(res, on=["Div", "Date", "HomeTeam", "AwayTeam"])
    if m.empty:
        sys.exit("no logged predictions have results yet")
    # season goal: beat the bookmakers' favourite on share of correct picks (same matches for both)
    m["model_ok"] = m.pick == m.FTR
    book = same_time_book(m)
    m["book_ok"] = book.argmax(1) == m.FTR.map(LABELS.index)
    p = m[["pH", "pD", "pA"]].to_numpy()
    print("Model:", {k: round(v, 3) for k, v in {**score(m.FTR, p), "accuracy": m.model_ok.mean()}.items()})
    print("Bookmaker:", {k: round(v, 3) for k, v in score(m.FTR, book).items()})
    print(f"Model {m.model_ok.sum()} correct vs bookmaker {m.book_ok.sum()} of {len(m)}; "
          f"model right & bookmaker wrong {(m.model_ok & ~m.book_ok).sum()}, the reverse {(~m.model_ok & m.book_ok).sum()}")
    weekly = [{"week": str(w), **score(g.FTR, g[["pH", "pD", "pA"]].to_numpy()), "accuracy": g.model_ok.mean(),
               "book_accuracy": g.book_ok.mean()}
              for w, g in m.groupby(m.Date.dt.to_period("W"))]
    t = pd.DataFrame(weekly)
    t["cum_accuracy"] = (t.accuracy * t.n).cumsum() / t.n.cumsum()
    t["cum_book_accuracy"] = (t.book_accuracy * t.n).cumsum() / t.n.cumsum()
    print(t.round(3).to_string(index=False))
    t.to_csv(HERE / "tracking.csv", index=False)


def nice(f):
    """elo_diff -> 'strength gap', h_sa10 -> 'home shots conceded (last 10)'."""
    names = {"gf": "goals scored", "ga": "goals conceded", "sf": "shots", "sa": "shots conceded",
             "stf": "shots on target", "sta": "shots on target conceded", "pts": "points", "poss": "possession",
             "vpts": "venue points", "vgf": "venue goals scored", "vga": "venue goals conceded",
             "rest": "rest days", "missing": "regulars missing"}
    fixed = {"elo_diff": "strength gap", "elo_h": "home team strength", "elo_a": "away team strength",
             "mH": "bookmakers' home chance", "mD": "bookmakers' draw chance", "mA": "bookmakers' away chance",
             "m_logit": "bookmakers' home-vs-away lean", "AHh": "Asian handicap line", "m_over": "bookmakers' over 2.5 goals chance"}
    if f in fixed:
        return fixed[f]
    if f.startswith("lg_"):
        return LEAGUES[f[3:]]
    side, stat = {"h": "home", "a": "away", "d": "gap in"}[f[0]], f[2:]
    n = stat.rstrip("0123456789")
    return f"{side} {names.get(n, n)}" + (f" (last {stat[len(n):]})" if stat != n else "")


def drivers(lr, X, ref, pick, actual, feats, n=3):
    """Features that pushed the logistic model toward its pick and away from what happened."""
    z = lr[0].transform(X.fillna(ref.median()))
    coef = lr[-1].coef_
    out = []
    for zi, p, a in zip(z, pick, actual):
        c = zi * (coef[p] - coef[a])
        out.append(", ".join(nice(feats[j]) for j in np.argsort(c)[::-1][:n] if c[j] > 0))
    return out


def review(mode="log"):
    df, feats = build()
    played = df[df.FTR.notna() & (df.Season >= "1415")]
    if mode == "season":  # walk forward through this season: train before each month, predict that month
        cur = played[played.Season == CURRENT]
        groups = [(c.Date.min(), c) for _, c in cur.groupby(cur.Date.dt.to_period("M"))]
    else:
        log = pd.read_csv(HERE / "predictions_log.csv", parse_dates=["Date", "predicted_on"])
        m = played.reset_index().merge(log[["Div", "Date", "HomeTeam", "AwayTeam", "predicted_on", "pH", "pD", "pA"]].rename(columns=lambda c: "log_" + c if c[0] == "p" and c != "predicted_on" else c),
                                       on=["Div", "Date", "HomeTeam", "AwayTeam"]).set_index("index")
        groups = [(d, g) for d, g in m.groupby("predicted_on")]
    if not groups:
        sys.exit("nothing to review yet")
    parts = []
    for cutoff, rows in groups:
        tr = played[played.Date < cutoff]
        lr, xgb = (fit(m, tr[feats], tr.FTR) for m in models().values())
        p = (proba(lr, rows[feats], tr[feats]) + proba(xgb, rows[feats], tr[feats])) / 2
        if mode != "season":  # score the logged (honest) probabilities; the refit model only explains them
            p = rows[["log_pH", "log_pD", "log_pA"]].to_numpy()
        r = rows.copy()
        r[["pH", "pD", "pA"]] = p
        r["pick_i"], r["act_i"] = pick_rule(p, rows[["mH", "mD", "mA"]]), r.FTR.map(LABELS.index)
        r["why"] = drivers(lr, rows[feats], tr[feats], r.pick_i, r.act_i, feats)
        parts.append(r)
    r = pd.concat(parts)
    r["pick"] = [LABELS[i] for i in r.pick_i]
    r["p_pick"] = r[["pH", "pD", "pA"]].to_numpy()[np.arange(len(r)), r.pick_i]
    r["p_actual"] = r[["pH", "pD", "pA"]].to_numpy()[np.arange(len(r)), r.act_i]
    # run of play: xG where we have it, shots on target otherwise
    gap = (r.HxG - r.AxG).fillna((r.HST - r.AST) / 3)
    play = np.where(gap.isna(), "?", np.where(gap > 0.5, "H", np.where(gap < -0.5, "A", "D")))  # ?: ESPN-filled, no stats yet
    miss = r[r.pick != r.FTR].copy()
    mp = play[r.pick != r.FTR]
    miss["verdict"] = np.where(mp == "?", "no match stats yet", np.where(mp == miss.FTR, "deserved: model misjudged", "against run of play: variance"))
    lines = [f"# Review of {len(r)} predictions ({mode})", "",
             f"Correct: {(r.pick == r.FTR).mean():.1%}. Wrong: {len(miss)}, of which "
             f"{miss.verdict[miss.verdict != 'no match stats yet'].str.startswith('against').mean():.0%} (of those with match stats) went against the run of play (xG / shots on target).", "",
             "## Patterns", "",
             f"- Draws: {(r.FTR == 'D').mean():.0%} of games, model picked a draw {(r.pick == 'D').mean():.0%} of the time, average draw probability {r.pD.mean():.0%}.",
             f"- Home wins: {(r.FTR == 'H').mean():.0%} of games, average home probability {r.pH.mean():.0%}."]
    for lg, g in r.groupby("Div"):
        lines.append(f"- {LEAGUES[lg]}: {(g.pick == g.FTR).mean():.1%} correct over {len(g)} games.")
    lines += ["", "Calibration (does a 60% pick win 60% of the time?):", "",
              "| confidence | games | predicted | actual |", "|---|---|---|---|"]
    for b, g in r.groupby(pd.cut(r.p_pick, [0, .4, .5, .6, .7, 1]), observed=True):
        lines.append(f"| {b} | {len(g)} | {g.p_pick.mean():.0%} | {(g.pick == g.FTR).mean():.0%} |")
    judged = miss[miss.verdict.str.startswith("deserved")]
    common = pd.Series([f for w in judged.why for f in w.split(", ") if f]).value_counts().head(8)
    lines += ["", "Factors most often behind deserved misses (model trusted them, result disagreed):", ""]
    lines += [f"- {f}: {n}" for f, n in common.items()]
    lines += ["", "## Biggest misses", "", "| date | match | pick | result | xG | why the model leaned that way | verdict |",
              "|---|---|---|---|---|---|---|"]
    for x in miss.sort_values("p_actual").head(15).itertuples():
        xg = f"{x.HxG:.1f}-{x.AxG:.1f}" if pd.notna(x.HxG) else f"SOT {x.HST:.0f}-{x.AST:.0f}" if pd.notna(x.HST) else "pending"
        lines.append(f"| {x.Date:%b %d} | {x.HomeTeam} {x.FTHG:.0f}-{x.FTAG:.0f} {x.AwayTeam} | {x.pick} {x.p_pick:.0%} | "
                     f"{x.FTR} | {xg} | {x.why} | {x.verdict} |")
    text = "\n".join(lines)
    print(text)
    (HERE / "review_latest.md").write_text(text + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    {"update": lambda: (download([CURRENT]), __import__("espn").main()), "download-all": lambda: download(SEASONS),
     "backtest": backtest, "predict": predict, "matchday": matchday, "track": track,
     "review": lambda: review(*sys.argv[2:3])}[cmd]()
