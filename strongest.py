"""How often the model's picks were right in past seasons, by how sure it was: python strongest.py

Also what the same bet on each pick would have returned at Bet365's early odds, before kickoff.
Each season is called by models trained only on earlier seasons, with the live pick rule.
Writes site/strongest.json for the dashboard's Strongest picks tab. Finished seasons do not change,
so rerun it (and re-upload the file) only when the model changes.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
import predictor as P

TEST = P.SEASONS[-5:-1]  # last four finished seasons
LEVELS = [("All picks", 0), ("60% or higher", .6), ("70% or higher", .7)]


def season(s):
    df, feats = P.build()
    df = df[df.FTR.notna() & (df.Season >= "1415")]
    tr, te = df[df.Season < s], df[df.Season == s]
    p = sum(P.proba(P.fit(m, tr[feats], tr.FTR), te[feats], tr[feats]) for m in P.models().values()) / 2
    pick, y = P.pick_rule(p, te[["mH", "mD", "mA"]]), te.FTR.map(P.LABELS.index).to_numpy()
    book = np.nan_to_num(P.bookmaker_probs(te), nan=-1).argmax(1)
    odds, n = te[["B365H", "B365D", "B365A"]].to_numpy(dtype=float), np.arange(len(te))
    gain = lambda who: np.where(who == y, odds[n, who] - 1, -1)  # profit per $1 bet
    return pd.DataFrame({"season": s, "gain": gain(pick), "fav_gain": gain(book), "conf": p[np.arange(len(te)), pick], "ok": pick == y,
                         "same": pick == book, "book_ok": book == y})


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        o = pd.concat(pool.map(season, TEST))
    rows = []
    for name, lo in LEVELS:
        g = o[o.conf >= lo]
        rows.append({"level": name, "n": len(g), "correct": int(g.ok.sum()), "acc_pct": round(100 * g.ok.mean(), 1),
                     "avg_chance_pct": round(100 * g.conf.mean(), 1), "share_pct": round(100 * len(g) / len(o), 1),
                     "same_as_bookie_pct": round(100 * g["same"].mean(), 1), "bookie_acc_pct": round(100 * g.book_ok.mean(), 1),
                     "roi_pct": round(100 * g.gain.mean(), 1), "bookie_roi_pct": round(100 * g.fav_gain.mean(), 1),
                     "roi_margin_pts": round(196 * g.gain.std() / len(g) ** .5, 1)})  # 95% margin
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.concat([o[o.conf >= lo].groupby("season").ok.agg(["size", "mean"]).assign(level=n) for n, lo in LEVELS]))
    meta = [{"label": "strongest.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Seasons", "value": ", ".join(f"20{s[:2]}-{s[2:]}" for s in TEST)},
            {"label": "Built at", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    (P.HERE / "site" / "strongest.json").write_text(json.dumps({"rows": rows, "meta": meta}))
