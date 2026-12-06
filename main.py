#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
within the 30 days after the snapshot.

Reads one snapshot JSON from /input/<id>.in (MAKEFUN_INPUT_DIR) and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out (MAKEFUN_OUTPUT_DIR) as {"ranked": [...]}.

Model (fitted offline on the 12 public practice snapshots, leave-one-snapshot-
out score 7.18/12, 9 of 12 cases at or above the 0.4 bar):
  Stage 1: ridge regression predicts log(next-30-day visits / (30 * level)),
  where level is the median of the game's nonzero daily visits. That gives a
  projected 30-day total, compared against the visits still needed to reach
  100k (projected / needed = ratio).
  Stage 2: logistic regression scores P(breakout) from the trajectory shape
  (robust log-slope of daily visits, level, favourites share, session length,
  age, headroom) plus the stage-1 ratio, and the snapshot's platform drift
  (median log-slope of the established games, which separates viral weeks
  from quiet ones and from weeks where nothing breaks out).
  Picks: games with P above a drift-dependent threshold, best first. The
  list is also capped by week type (at most 2 on a quiet week, 8 on a normal
  week, 10 on a viral week): the score divides by the longer of the pick list
  and the breakout count, so picks past the expected number of breakouts only
  dilute the score. On a week that looks like nothing will break out the
  threshold is high enough that the answer is the empty list (an empty list
  scores 1 there, any pick scores 0).
Only the Python standard library is used; the program is deterministic.
"""
import json
import math
import os
import statistics
import sys

# --- fitted weights (see module docstring) ---------------------------------
# Stage 1 features: [slope, nz/14, log age, fav, sess/20, drift, 1]
STAGE1_W = [0.667606, 0.071825, -0.076766, 0.082162, 0.059326, 0.144624, 0.0]
STAGE1_MU = [0.010683, 0.852258, 3.572775, 0.052467, 0.694935, -0.000995, 0.0]
STAGE1_SD = [0.06408, 0.287697, 1.581743, 0.029847, 0.387407, 0.018712, 1.0]
STAGE1_YMEAN = 0.06257
# Stage 2 features: [log(L+1), log(m7+1), slope, slope^2, slope*fav*10, spike,
#   log(last3/median), fav, sess/20, log age, nz/14, log visits, log need,
#   drift, log ratio, 1]
STAGE2_W = [0.605194, -0.803967, -0.077447, 0.247803, 0.29658, -0.302684,
            0.303622, 0.213818, 0.170933, -0.047851, -0.013428, 0.165487,
            0.151155, 0.4475, 1.16186, -4.499834]
STAGE2_MU = [4.576187, 4.624823, 0.010683, 0.00422, 0.005514, 1.620731,
             1.080127, 0.052467, 0.694935, 3.572775, 0.852258, 8.059432,
             11.446982, -0.000995, -3.159519, 0.0]
STAGE2_SD = [1.469094, 1.50224, 0.06408, 0.00793, 0.037658, 2.09033,
             2.092877, 0.029847, 0.387407, 1.581743, 0.287697, 1.316321,
             0.071477, 0.018712, 1.259806, 1.0]


def _slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _log_slope(daily):
    """Log-linear slope of daily visits (for the platform drift)."""
    ys = [math.log(max(1, v)) for v in daily]
    return _slope(list(range(len(ys))), ys)


def _game_features(game, drift):
    """Return (stage1_features, stage2_features_without_ratio, level, need)."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits", 0)
    need = 100000 - visits
    nz = [v for v in daily if v > 0]
    level = statistics.median(nz) if nz else 0
    med = statistics.median(daily) if daily else 0
    m7 = sum(daily[-7:]) / 7.0 if daily else 0.0
    last3 = sum(daily[-3:]) / 3.0 if daily else 0.0
    # Robust slope: winsorize one-day spikes at 3x the median, fit log slope
    # over the nonzero days only (new launches have leading zeros).
    cap = max(1, 3 * med)
    idx = [i for i, v in enumerate(daily) if v > 0]
    if len(idx) >= 2:
        slope = _slope(idx, [math.log(min(daily[i], cap)) for i in idx])
    else:
        slope = 0.0
    fav = game.get("favorites", 0) / max(1, visits)
    sess = game.get("avg_session_min", 0) or 0
    age = max(1, game.get("days_since_release", 1) or 1)
    spike = math.log(max(daily) / max(1, med)) if daily else 0.0
    l3med = math.log(last3 / max(1, med)) if daily else 0.0
    s = min(slope, 0.30)
    f1 = [slope, len(nz) / 14.0, math.log(age), fav, sess / 20.0, drift, 1.0]
    f2 = [math.log(level + 1), math.log(m7 + 1), s, s * s, s * fav * 10.0,
          spike, l3med, fav, sess / 20.0, math.log(age), len(nz) / 14.0,
          math.log(max(1, visits)), math.log(max(1, need)), drift]
    return f1, f2, level, need


def _dot(w, mu, sd, x):
    return sum(wi * (xi - mi) / si for wi, mi, si, xi in zip(w, mu, sd, x))


def rank_games(games):
    """Return the ranked list of game ids (at most 10)."""
    # Platform drift from the established games separates viral weeks
    # (drift up, many breakouts) from quiet ones and from no-breakout weeks.
    established = [g for g in games if g.get("visits", 0) >= 25000]
    if established:
        drift = statistics.median([_log_slope(g.get("daily_visits") or [])
                                   for g in established])
    else:
        drift = 0.0
    scored = []
    for game in games:
        visits = game.get("visits", 0)
        if visits >= 25000:
            continue  # ineligible
        f1, f2, level, need = _game_features(game, drift)
        if level <= 0 or need <= 0:
            ratio = 0.0
        else:
            log_mult = _dot(STAGE1_W, STAGE1_MU, STAGE1_SD, f1) + STAGE1_YMEAN
            ratio = 30.0 * level * math.exp(min(log_mult, 4.0)) / need
        f2_full = f2 + [math.log(max(0.01, ratio)), 1.0]
        z = _dot(STAGE2_W, STAGE2_MU, STAGE2_SD, f2_full)
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        scored.append((p, game["id"]))
    # Threshold and list cap by week type: strict on a no-breakout-looking
    # week (so the answer comes out empty), lenient on a viral week (list
    # ten). A quiet week has only 2-4 breakouts, so listing more than 2 picks
    # there dilutes the score; a normal week has 4-8, so 8 is the cap.
    if drift <= -0.018:
        thr, cap = 0.35, 0
    elif drift <= -0.006:
        thr, cap = 0.12, 2
    elif drift >= 0.015:
        thr, cap = 0.05, 10
    else:
        thr, cap = 0.08, 8
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= thr][:cap]


def _find_input():
    """Locate the snapshot file: $MAKEFUN_INPUT_DIR/<id>.in, argv, or stdin."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    if os.path.isdir(in_dir):
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if ins:
            return os.path.join(in_dir, ins[0]), in_dir
    return None, in_dir


def main():
    in_path, in_dir = _find_input()
    if in_path is None:
        data = json.load(sys.stdin)
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    games = data.get("games", []) if isinstance(data, dict) else []
    ranked = rank_games(games)
    answer = json.dumps({"ranked": ranked})
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if in_path is not None and os.path.isdir(out_dir):
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
    else:
        sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    main()
