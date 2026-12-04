"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of game records ({"snapshot_date": ..., "games": [...]})
per case from the input directory and writes a ranked shortlist of at most
10 game ids -- the eligible games (total visits under 25,000) judged most
likely to reach 100,000 total visits within the 30 days after the snapshot.

Method
------
Each eligible game is scored by a logistic model over features that mirror
how the snapshots behave:

* level and momentum of the recent daily visits (last-3-day mean, the
  log-linear growth slope of the active days, and the weaker of the two
  half-window slopes, which separates sustained growth from a late spike);
* short-horizon projections of the next 30 days (growth kept for only a
  few days, then flat -- long geometric extrapolations proved to overshoot
  badly), compared against the visits still needed to reach 100,000;
* staying-power signals: the favourites share (shrunk toward the typical
  share for small samples) and the average session length;
* age and history length, plus the platform-wide drift of the established
  games' daily visits, which reveals the kind of week it is.

The model weights were fitted offline on the twelve public practice
snapshots.  Picks are then chosen greedily to maximise the expected
contest score: the expected number of breakouts is the sum of the model
probabilities, spread over a Poisson distribution, and a candidate pick
is added only while it raises the expected score.  When the platform
drift is strongly negative -- the signature of a week in which nothing
breaks out -- the answer is an empty list, the only answer that scores
in such a week.

The program is deterministic, uses only the standard library, and runs
in a few milliseconds per snapshot.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted model constants (logistic regression on the practice snapshots).
# Features are standardised with MU/SD before the weights apply.
# ---------------------------------------------------------------------------

INTERCEPT = -4.552789257625705

MU = [4.712229, 0.122013, -0.285292, 0.093781, -3.398527, -3.205218,
      -3.362928, 0.787008, 0.779262, 1.158226, 2.882638, 1.071303,
      8.060291, 4.968955, 3.651685, -0.032274, 1.039731, -0.238414,
      -0.526233, 1.704516]

SD = [1.546112, 0.695525, 0.872081, 1.24365, 1.675797, 1.825355,
      1.620323, 0.447705, 0.362284, 0.645678, 2.564792, 0.423574,
      1.31499, 1.41451, 1.480906, 0.562489, 0.921888, 0.745327,
      0.363065, 0.575394]

WEIGHTS = [0.150817, 0.301069, 0.264818, -0.590405, 0.247468, 0.21383,
           0.112094, 0.211521, 0.209697, 0.20248, -0.060814, 0.28359,
           0.034688, 0.205058, -0.207076, 0.546004, -0.033363, 0.605177,
           0.291342, -0.10881]

# Rank weights of the contest score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1).  WC[k] is the sum of the first k + 1 weights.
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
WC = []
_acc = 0.0
for _w in RANK_W:
    _acc += _w
    WC.append(_acc)

ELIGIBLE_BELOW = 25000
TARGET = 100000
MAX_PICKS = 10
EMPTY_DRIFT = -0.016  # platform drift below this: a no-breakout week


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def log_slope(values):
    """Least-squares slope of log(values) against time; 0 for < 2 points."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v if v > 1 else 1.0) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    num = sum((x - mx) * (y - my) for x, y in enumerate(ys))
    return num / den


def project(last3, rate, grow_days):
    """Next-30-days visits if daily visits grow at `rate` for `grow_days`
    days and then hold the level they reached."""
    r = max(min(rate, 0.30), -0.05)
    total = 0.0
    v = last3
    for k in range(30):
        if k < grow_days:
            v *= 1.0 + r
        total += v
    return total


def game_features(g, drift):
    """The model's feature vector for one game (intercept handled apart)."""
    dv = g.get("daily_visits") or []
    dv = [float(v) for v in dv]
    if not dv:
        dv = [0.0]
    visits = float(g.get("visits") or 0)
    favorites = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    dsr = float(g.get("days_since_release") or 1)

    active = [v for v in dv if v > 0]
    n = len(active)
    last3 = sum(dv[-3:]) / 3.0
    last1 = dv[-1]

    if n >= 3:
        sl = log_slope(active)
    else:
        sl = 0.0
    if n >= 4:
        h = max(n // 2, 1)
        sl1 = log_slope(active[:h + 1])
        sl2 = log_slope(active[h:])
    else:
        sl1 = sl2 = sl
    slmin = min(sl1, sl2)

    fav = favorites / max(visits, 1.0)
    favs = (favorites + 25.0) / (visits + 500.0)
    total_dv = sum(dv)
    spike = (max(dv) / (total_dv / len(dv))) if total_dv > 0 else 0.0

    need = max(TARGET - visits, 1.0)
    ln_need = math.log(need)
    cov5 = math.log1p(project(last3, slmin, 5)) - ln_need
    cov8 = math.log1p(project(last3, sl, 8)) - ln_need
    cov_flat = math.log1p(last3 * 30.0) - ln_need

    return [
        math.log1p(last3),
        sl * 8.0,
        slmin * 8.0,
        sl2 * 8.0,
        cov5,
        cov8,
        cov_flat,
        fav * 15.0,
        favs * 15.0,
        sess / 12.0,
        spike,
        last1 / max(last3, 1.0),
        math.log1p(visits),
        math.log1p(favorites),
        math.log1p(dsr),
        drift * 30.0,
        favs * 15.0 * sess / 12.0,
        slmin * 8.0 * min(n, 10) / 10.0,
        cov5 * favs * 15.0 / 5.0,
        min(n, 14) / 7.0,
    ]


def breakout_probability(features):
    z = INTERCEPT
    for i, x in enumerate(features):
        z += WEIGHTS[i] * (x - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def platform_drift(games):
    """Median log-slope of the established games' active daily visits."""
    slopes = []
    for g in games:
        if float(g.get("visits") or 0) >= ELIGIBLE_BELOW:
            dv = [float(v) for v in (g.get("daily_visits") or [])]
            active = [v for v in dv if v > 0]
            slopes.append(log_slope(active) if len(active) >= 3 else 0.0)
    if not slopes:
        return 0.0
    slopes.sort()
    mid = len(slopes) // 2
    if len(slopes) % 2:
        return slopes[mid]
    return (slopes[mid - 1] + slopes[mid]) / 2.0


# ---------------------------------------------------------------------------
# Pick selection
# ---------------------------------------------------------------------------

def poisson_dist(lam, kmax=18):
    """Poisson probabilities for 0..kmax, normalised to sum to 1."""
    dist = [math.exp(-lam)]
    for k in range(1, kmax + 1):
        dist.append(dist[-1] * lam / k)
    s = sum(dist)
    return [p / s for p in dist]


def choose_picks(scored):
    """Greedily build the list that maximises the expected contest score.

    `scored` is a list of (probability, game_id) for the eligible games.
    The number of true breakouts is treated as Poisson with mean equal to
    the summed probabilities; a candidate is appended only while the
    expected score (averaged over that distribution) improves.
    """
    if not scored:
        return []
    lam = sum(p for p, _ in scored)
    dist = poisson_dist(lam)
    order = sorted(scored, key=lambda t: (-t[0], t[1]))
    chosen = []
    best = -1.0
    for prob, gid in order:
        if len(chosen) >= MAX_PICKS:
            break
        cand = chosen + [(prob, gid)]
        num = sum(RANK_W[j] * p for j, (p, _) in enumerate(cand))
        expected = 0.0
        for t in range(1, len(dist)):
            den = WC[max(len(cand), min(t, 10)) - 1]
            expected += dist[t] * num / den
        if expected > best:
            best = expected
            chosen = cand
        else:
            break
    return [gid for _, gid in chosen]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < EMPTY_DRIFT:
        # A week whose established games are sliding this fast is a week
        # in which nothing breaks out; only an empty list scores there.
        return []
    scored = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= ELIGIBLE_BELOW:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        p = breakout_probability(game_features(g, drift))
        scored.append((p, gid))
    return choose_picks(scored)


# ---------------------------------------------------------------------------
# Case discovery and the entry point
# ---------------------------------------------------------------------------

def find_cases(argv):
    """Return a list of (input_path, output_path) to process.

    The grader mounts one case at /input/<id>.in and expects the answer
    at /output/<id>.out; it names those mounts through the environment
    variables MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR (set to the mount
    paths themselves in a container, and to the host directories under a
    process driver).  RADAR_INPUT_DIR / RADAR_OUTPUT_DIR are accepted as
    local overrides, and a single input file (and optionally its output
    file) can be passed on the command line.
    """
    args = [a for a in argv if not a.startswith("-")]
    if args and os.path.isfile(args[0]):
        src = args[0]
        if len(args) > 1:
            dst = args[1]
        else:
            dst = os.path.splitext(src)[0] + ".out"
        return [(src, dst)]

    in_dir = (os.environ.get("MAKEFUN_INPUT_DIR")
              or os.environ.get("RADAR_INPUT_DIR") or "/input")
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("RADAR_OUTPUT_DIR") or "/output")
    if args and os.path.isdir(args[0]):
        in_dir = args[0]
        if len(args) > 1:
            out_dir = args[1]
    cases = []
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stem = name[:-3]
                cases.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, stem + ".out")))
    return cases


def main(argv):
    cases = find_cases(argv)
    for src, dst in cases:
        with open(src, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        parent = os.path.dirname(dst)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
