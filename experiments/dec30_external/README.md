# External data test, Dec 30 2026

7,339 games, 2020-21 to Dec 2026, trained only on earlier games, 3 repeats averaged, 95% intervals by week.
"Early" = odds a few days before. "Closing" = odds near kickoff, close to what the matchday refresh sees.
Bookmaker (Bet365) favourite: 54.27% early, 54.56% closing. Current model: 54.44% early, 54.65% closing.

| Idea added to the model | Early odds: change in correct picks | Closing odds: change in correct picks |
|---|---|---|
| Expected goals form | -0.22pp | -0.30pp |
| Expected goals instead of shots | -0.48pp | -0.24pp |
| Opponent-adjusted xG rating | -0.06pp | -0.13pp |
| Big chances, box touches, shot quality | -0.15pp | -0.12pp |
| Player impact ratings | -0.23pp | -0.35pp |
| Injuries, all features | -0.01pp | +0.01pp |
| Injuries, value of players out only | -0.05pp | -0.06pp |
| Squad market value | -0.23pp | -0.11pp |
| Confirmed starting XI, rated by player | -0.13pp | -0.17pp |
| Referee tendency | -0.21pp | -0.20pp |
| Everything together | -0.21pp | -0.46pp |
| Repaired Serie A shot counts | -0.28pp | -0.12pp |

Injuries are the only source that improved the probabilities: log loss -0.0011 on early odds (interval -0.0018 to -0.0004,
better in 6 of 7 seasons). On closing odds the gain halves and the interval includes zero. About 20 ideas were scored, so treat it as a lead.

## Sources and checks
| Source | What | History | Live? | Check |
|---|---|---|---|---|
| github.com/peteowen1/pannadata (releases, opta-latest) | Opta player stats, line-ups, xG | 2013 on | daily | 15,231 games matched, scores agree 99.99% (2 differences are awarded games); xG r=0.94 with football-data's. Player detail empty before 2015-16 for PL/La Liga, 2014-15 for Serie A. No licence stated |
| github.com/fm-devlab/11footy-dataset (releases) | shots with own xG, line-ups, referees | 2001 on (xG 2014) | last build Nov 10 2026 | 15,148 matched, scores 100%; xG r=0.90 with Opta-based. CC BY-NC |
| github.com/ddzyx/xgmind-football-xg-dataset | match xG | late 2022 on | 30 days late | 4,407 matched, scores 100%, shots r=0.997 |
| github.com/salimt/football-datasets | Transfermarkt injuries, market values | injuries to Sep 28 2026, values to Sep 2025 | no | 0.45% of appearances were by players listed injured; 92% of players another Transfermarkt set shows injured are in it; players linked for 87-91% of minutes since 2017 |
| github.com/withqwerty/availability-data | per-game injured/suspended | 2015 to Jun 2026 | stopped | used only as a cross-check |
| github.com/tonyelhabr/club-rankings | ClubElo, Opta power rankings | 2023/2024 to Jan 14 2026 | stopped | ClubElo r=0.985 with our own Elo |
| github.com/oladeeayo/open-matchday | 2026-27 stats and odds | this season only | daily | xG on 26 games of 502, too little to test |

Not tested: Sofascore/WhoScored/kicker/Fantacalcio ratings, EA FC ratings, weather (sites not reachable from here); Sportmonks and API-Football paid plans.

Known defect in our own data: football-data's Serie A shots for 2018-19 to 2020-21 follow a different definition (11.2 home shots a game vs 15.2 from Opta).

Rerun: download the release files, then slim.py, verify.py, link.py, feat.py, run2.py SEED, run3.py SEED, score2.py [r3]. Paths are set for /home/user/w.
Limits: market values are stale after Sep 2025; injury features blank after Sep 28 2026; referees end Nov 10 2026; the xG models were fitted by their authors on later games, which could only flatter xG.
