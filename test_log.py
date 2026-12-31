"""python test_log.py: the last pick before kickoff is kept; started and played games never change."""
import pandas as pd
from predictor import fresh_odds, merge_log, not_started, same_time_book

now = pd.Timestamp("2026-12-29 20:00", tz="UTC")
g = pd.DataFrame({"Div": "E0", "Date": pd.to_datetime(["2026-12-29"] * 4 + ["2026-12-30", "2026-12-28"]),
                  "HomeTeam": ["later", "started", "no time", "played", "tomorrow", "yesterday"], "AwayTeam": "x",
                  "kickoff": ["2026-12-29T20:15Z", "2026-12-29T19:30Z", None, "2026-12-29T12:30Z", None, None],
                  "FTR": [None, None, None, "H", None, None]})
assert list(g[not_started(g, now)].HomeTeam) == ["later", "tomorrow"]
out = merge_log(g.assign(pick="H"), g[not_started(g, now)].assign(pick="A")).set_index("HomeTeam").pick
assert len(out) == len(g) and list(out[out == "A"].index) == ["later", "tomorrow"]

# current ESPN odds replace older ones only for games still to play; each pick meets the odds logged with it
odds = ["B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA", "B365>2.5", "B365<2.5"]
old = pd.DataFrame(2.0, index=["open", "played", "no espn odds"], columns=odds).assign(FTR=[None, "H", None], AHh=-0.25)
es = pd.DataFrame(3.0, index=old.index, columns=odds).assign(FTR=None, AHh=-0.5)
es.loc["no espn odds", odds] = None
es.loc["open", "B365>2.5"] = None
new = fresh_odds(old.copy(), es)
assert list(new.AvgH) == [3, 2, 2] and list(new["B365>2.5"]) == [2, 2, 2] and (new.AHh == -0.25).all()
m = pd.DataFrame({"book_pH": [.2, None], "book_pD": [.2, None], "book_pA": [.6, None], "B365H": 1.5, "B365D": 4., "B365A": 6.})
assert list(same_time_book(m).argmax(1)) == [2, 0]
print("ok")
