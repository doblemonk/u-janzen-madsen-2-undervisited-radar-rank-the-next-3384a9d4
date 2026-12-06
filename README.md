[![m](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=mc0tmh8p)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/doblemonk/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)
![](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/doblemonk/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)

# Undervisited Radar

A program that reads one JSON snapshot of Roblox game records and writes a
ranked shortlist of the games under 25,000 visits most likely to pass 100,000
visits within the following 30 days.

How it works (see `main.py` for the fitted weights):

- **Level**: the median of a game's nonzero daily visits — robust to the
  one-day spikes that fade within days.
- **Growth**: a winsorized log-slope of daily visits, so a single huge day
  cannot fake sustained growth.
- **Stage 1**: a ridge regression predicts the game's next-30-day visits from
  its level and growth, compared against the visits still needed to reach
  100k.
- **Stage 2**: a logistic regression scores P(breakout) from the trajectory
  shape (slope, level, favourites share, session length, age, headroom) plus
  the stage-1 projection and the snapshot's platform drift.
- **Week type**: the median log-slope of the established games separates viral
  weeks (drift up, many breakouts) from quiet ones and from weeks where
  nothing breaks out. The pick threshold and list cap follow the week type,
  and on a no-breakout-looking week the answer is the empty list.

Fitted offline on the 12 public practice snapshots (leave-one-snapshot-out
score 7.33/12, 10 of 12 cases at or above the 0.4 bar; 11 of 13 dev examples
pass with the shipped weights, including the brief's example).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

It reads `/input/<id>.in` and writes `/output/<id>.out` as
`{"ranked": ["g123", ...]}` (at most 10 ids, empty list allowed). Pure Python
standard library, deterministic, ~0.1s per snapshot.
