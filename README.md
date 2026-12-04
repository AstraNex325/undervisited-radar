# Undervisited Radar: Rank the Next Roblox Breakout

`main.py` reads one snapshot JSON from `/input/<id>.in` and writes
`{"ranked": [...]}` (at most 10 eligible game ids, likeliest first) to
`/output/<id>.out`. Pure Python 3 standard library, deterministic, no
network, no randomness, well under the 2 s cap.

## Method

A logistic model scores every eligible game (visits < 25000) with the
probability it breaks out (visits + next-30-days visits >= 100000). The
model was fitted offline on the 12 public practice snapshots, whose
outcomes are known.

Features per game (30 total):

- Robust level and trend of the daily visits: medians and log-slopes of
  the 14 daily counts, so a single-day spike that fades within days cannot
  carry a game, while a steady grower scores high.
- Staying power: favorites share and average session length.
- Age (`days_since_release`) and how many of the 14 days are non-zero,
  with extra terms for very young launches (<= 4 non-zero days).
- The gap to the 100k threshold, as `log((100000 - visits) / 30)`.
- Platform-wide drift: the median second-half / first-half daily-visits
  ratio of the established (>= 25000 visits) games. Drift separates the
  week kinds: ~0.84-0.87 no-breakout, ~0.92-0.97 quiet, ~1.0 normal,
  ~1.2+ viral.

Decision rule:

- Drift below 0.89: the platform is too weak for any breakout, so the
  answer is the empty list (the only passing answer on a no-breakout
  week).
- Otherwise the list length is chosen to maximise the expected nDCG-like
  score: the expected number of breakouts is the sum of the probabilities,
  and the prefix length k (1..10) with the highest expected score wins.
  Quiet weeks therefore get a short, confident list; viral weeks get 10.

## Validation (leave-one-case-out on the 12 practice snapshots)

11 of 12 pass at the 0.4 bar; the three no-breakout weeks all score 1.0
(empty list). The one miss is a quiet week with only 2 breakouts, one of
which is a young game whose last days were declining. Per-case scores
with the final fitted model are recorded in `../work/NOTES.md` (build
notes, not part of the entry).
