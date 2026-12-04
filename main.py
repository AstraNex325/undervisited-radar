"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON from INPUT_DIR/<id>.in (default /input) and writes
{"ranked": [...]} to OUTPUT_DIR/<id>.out (default /output).

Method (fitted offline on the 12 public practice snapshots, whose outcomes
are known): a logistic model scores every eligible game (visits < 25000)
with the probability it breaks out (visits + next-30-days visits >= 100000).
Features are robust summaries of the 14 daily counts (medians and log
slopes, so a single-day spike that fades cannot carry a game), the
favorites share and session length as staying-power signals, age, and the
platform-wide drift of established games, which identifies the kind of
week. In a week whose drift is below 0.89 the platform is too weak for any
breakout, so the answer is the empty list (an empty list is the only
passing answer on a no-breakout week). Otherwise the list length is chosen
to maximise the expected nDCG-like score: a short list when only one or
two games look likely, up to 10 on a viral week.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics

# Fitted on the 12 public practice snapshots (ridge-free logistic
# regression, 1500 gradient steps, L2 1.0; features standardised with MU/SD
# below). Feature order:
# log_last3 log_last7 log_last log_visits log_need slope slope7
# slope_first7 accel decline maxshare ratio fav sess log_age nz drift cv7
# grow3 ratio_last_last7 ratio_last3_last7 young young_loglast young_fav
# young_sess log_max7 spike decline2 slope_x_level log_med3
MU = [4.681772, 4.593294, 4.696691, 8.059432, 8.045785, 0.015252, 0.014552,
      0.006316, 0.008236, -0.421022, 0.205903, 3.251901, 0.052467, 13.89871,
      3.572775, 11.931613, 1.005453, 0.473953, 0.019067, 0.103397, 0.088478,
      0.127312, 0.738812, 0.006615, 1.700387, 5.102794, 2.882638, -0.56499,
      0.091682, 4.537804]
SD = [1.589163, 1.546228, 1.614792, 1.316321, 0.071477, 0.086941, 0.143073,
      0.077099, 0.1498, 0.454717, 0.183199, 3.553168, 0.029847, 7.748136,
      1.581743, 4.02776, 0.138133, 0.528077, 0.590347, 0.602565, 0.403347,
      0.333322, 1.969327, 0.020598, 5.228282, 1.710952, 2.564792, 0.972735,
      0.488541, 1.701409]
LOGW = [-5.980323, 0.366238, 0.283133, 0.648974, 0.347249, 0.064008, 0.058788,
        -0.433706, 0.182609, -0.508216, 0.702512, -0.17496, -0.295115,
        0.513496, 0.277754, -0.255369, 0.088998, 0.777793, -0.486882,
        -0.442661, 1.012621, 0.357568, 0.124763, -0.022327, -0.073914,
        0.28501, 0.153463, -0.17496, -0.513681, 1.084815, -0.139359]

DRIFT_EMPTY = 0.89
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]


def _logslope(d, lo, hi):
    xs = []
    ys = []
    for i in range(lo, hi):
        if d[i] > 0:
            xs.append(i)
            ys.append(math.log(d[i]))
    if len(xs) < 3:
        return 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _drift(games):
    # Median second-half / first-half daily-visits ratio of the established
    # (ineligible) games: < ~0.89 means a no-breakout week, ~0.92-0.97 a
    # quiet week, ~1.0 a normal week, > ~1.2 a viral week.
    for pool in (False, True):
        rs = []
        for g in games:
            if (g["visits"] >= 25000) == (not pool):
                d = g["daily_visits"]
                n = len(d)
                h = n // 2
                if h == 0:
                    continue
                a = sum(d[:h]) / h
                b = sum(d[h:]) / (n - h)
                if a > 0:
                    rs.append(b / a)
        if rs:
            return statistics.median(rs)
    return 1.0


def _features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    first7 = sum(d[:7]) / 7
    med3 = statistics.median(d[-3:])
    mx7 = max(d[-7:])
    mx = max(d)
    visits = g["visits"]
    fav = g["favorites"] / max(visits, 1)
    sess = g["avg_session_min"]
    ll = math.log(max(d[-1], 1))
    ll7 = math.log(max(last7, 1))
    ll3 = math.log(max(last3, 1))
    slope = _logslope(d, 0, n)
    slope7 = _logslope(d, max(0, n - 7), n)
    slope_first7 = _logslope(d, 0, 7)
    young = 1.0 if nz <= 4 else 0.0
    return [
        ll3,
        ll7,
        ll,
        math.log(max(visits, 1)),
        math.log(max((100000 - visits) / 30, 1)),
        slope,
        slope7,
        slope_first7,
        slope7 - slope_first7,
        math.log(max(last3, 1) / max(mx7, 1)),
        mx / max(sum(d), 1),
        min(last7 / max(first7, 1), 10.0),
        fav,
        sess,
        math.log(max(g["days_since_release"], 1)),
        float(nz),
        drift,
        (statistics.pstdev(d[-7:]) / max(last7, 1)) if last7 > 0 else 0.0,
        math.log(max(d[-1], 1) / max(d[-3], 1)) if d[-3] > 0 else 0.0,
        ll - ll7,
        ll3 - ll7,
        young,
        young * ll,
        young * fav,
        young * sess,
        math.log(max(mx7, 1)),
        mx / max(sum(d) / n, 1),
        math.log(max(med3, 1) / max(mx7, 1)),
        slope * ll7,
        math.log(max(med3, 1)),
    ]


def _prob(feats):
    z = LOGW[0]
    for i, x in enumerate(feats):
        z += LOGW[i + 1] * (x - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank(snap):
    games = snap.get("games", [])
    drift = _drift(games)
    scored = []
    for g in games:
        try:
            visits = g["visits"]
            if visits >= 25000:
                continue
            feats = _features(g, drift)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        scored.append((_prob(feats), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift < DRIFT_EMPTY or not scored:
        return []
    total = sum(p for p, _ in scored)
    n_break = max(1, min(int(round(total)), 10))
    best_k = 1
    best_es = -1.0
    cum = 0.0
    for k in range(1, min(10, len(scored)) + 1):
        cum += W[k - 1] * scored[k - 1][0]
        den = sum(W[:max(k, n_break)])
        es = cum / den
        if es > best_es:
            best_es = es
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank(snap)
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
