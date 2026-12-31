# Football Match Outcome Predictor

Win, draw and loss probabilities for matches in the Premier League, La Liga and Serie A. The model blends logistic regression and XGBoost, and every pick is logged before kickoff and scored against the bookmakers' favourite.

## Results

Each test season was predicted by a model trained only on earlier seasons (1,140 games per season).

| Share of correct picks | 2024-25 | 2025-26 |
|---|---|---|
| Always pick the home team | 41.7% | 43.5% |
| This model, with its pick rule | 54.6% | 52.6% |
| Bet365 favourite | 53.8% | 52.6% |

**The model is about level with the bookmakers. It has no proven edge.** Over a longer test of 7,329 games (2020-21 to December 2026) it was 0.1 percentage points ahead, with a 95% interval of -0.3 to +0.5. Its probabilities were slightly less accurate than the bookmakers' own (log loss 0.970 against 0.967).

Live picks are in `predictions_log.csv` and weekly scores in `tracking.csv`. Both are updated every Monday and Friday during the season.

## How it works

1. **Data:** results, shots and odds since 2013-14 from football-data.co.uk; possession, starting line-ups and recent scores from ESPN.
2. **Features:** Elo strength rating, form over the last 5 and 10 games (goals, shots, points, possession), home and away form, rest days, regular starters missing from the last line-up, and bookmaker odds. All use only information from before the match.
3. **Model:** the average of a logistic regression and an XGBoost classifier.
4. **Pick rule:** follow the bookmakers' favourite unless the model gives another result at least 3 percentage points more chance than the market does.

## Run it

```
pip install -r requirements.txt
python predictor.py download-all   # match history
python predictor.py update         # latest results, fixtures, possession, line-ups
python predictor.py backtest       # test on the last two finished seasons
python predictor.py predict        # probabilities for upcoming games
python predictor.py track          # score logged picks against results
python predictor.py review         # explain the wrong picks
python test_log.py                 # check the logging rules
```

The first `update` fetches every match since 2014-15 from ESPN, so it is slow. Later runs fetch only new games.

Match data is not included because it belongs to its providers. Check their terms before you use it: football-data.co.uk offers its files for private use only.

## Files

| File | What it does |
|---|---|
| `predictor.py` | Features, model, backtest, predictions and tracking |
| `espn.py` | Possession, line-ups, recent results and odds from ESPN |
| `live_results.py`, `site_data.py`, `strongest.py` | Build the data files for a dashboard |
| `experiments/` | Ideas tested in December 2026, with results |

## Ideas that did not help

Tested on past seasons and left out: expected goals (xG), injuries, player ratings, squad value, confirmed line-ups, referees, cup fatigue, extra leagues, odds movement and Betfair Exchange odds. The scripts in `experiments/` are kept as a record; some need extra downloads and changed paths.

This is a learning project, not betting advice.
