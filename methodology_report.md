# Identifying the Most Reliable Players Under Pressure
### SupeRR Selector Season 2 — Round 1 Methodology Report

---

## 1. Overview

This report builds a data-driven system that measures how batters and bowlers perform in
high-pressure match situations relative to their own usual performance, using the supplied
ball-by-ball IPL (2022–2026) and T20I (2022–2026) data. It produces two independently ranked
top-10 lists — batters and bowlers — and documents every modelling choice so the approach is
reproducible from the raw data pack.

**Scope decisions, stated up front:**
- Two supplied competitions — *Mens T20 Emerging Teams Asia Cup 2024* and *Asia Cup Rising
  Stars 2025* — are excluded. They are neither IPL nor full international T20I, draw from a
  different (development-level) player pool, and mixing them in would make the "reliable
  under pressure" comparison less apples-to-apples. The brief itself scopes the dataset to
  "IPL and T20I data," which supports this exclusion.
- 41 matches with no usable result (abandoned, no result, or an unresolved tie) are dropped —
  a win-probability-based pressure measure is undefined without a final outcome.
- Super Over innings are excluded — a 6-ball shootout is a different format from a 120-ball
  innings and would distort the match-state model.
- After these exclusions: **192,013 deliveries across 812 matches** (362 IPL, 450 T20I).

---

## 2. Pressure definition

### 2.1 What "pressure" means here

The brief leaves "pressure" open but names the ingredients: required run rate, wickets in
hand, balls remaining, stage of the innings, and how close the contest is. Rather than hand-pick
weights for a formula combining these (an arbitrary choice that's hard to defend), this system
estimates **win probability (WP) directly from the data**, then converts WP into a pressure
score using the standard **leverage index** from sports win-probability analytics (the same
idea behind baseball's Leverage Index and cricket's own WASP-style models):

```
Pressure = 4 x WP x (1 - WP)
```

This is 0 when the match is already effectively decided (WP near 0 or 1) and peaks at 1 exactly
when the win probability is 50/50 — i.e. when the situation is genuinely in the balance. Because
WP is itself a function of required rate, wickets, balls remaining and stage, this single number
folds in every signal the brief names, without a hand-tuned weighted sum.

### 2.2 Two win-probability models, not one

A chasing team's win probability is naturally a function of *target* — but in the first innings
there is no target yet. Rather than inventing an artificial "virtual target," two separate
logistic regression models are fit directly from the data, using actual match outcomes as
labels:

- **Chasing innings (2nd):** features = required run rate (capped to [-20, 60] to limit the
  influence of garbage-time extremes), wickets in hand, overs remaining, and two interaction
  terms (required-rate x wickets, required-rate / overs-remaining-plus-one).
- **Batting-first innings (1st):** features = current score, wickets in hand, overs remaining,
  current run rate, and current-run-rate x wickets.

Both are fit with scikit-learn `LogisticRegression`, evaluated **out-of-fold** with 5-fold
`GroupKFold` grouped by `match_id` (so no ball from a given match ever leaks into the fold that
scores it). Calibration is good for both models — predicted and actual win rates track closely
across probability deciles:

| Predicted WP decile (chasing) | n | Predicted WP | Actual win rate |
|---|---|---|---|
| 0.00–0.02 | 9,181 | 0.006 | 0.005 |
| 0.19–0.32 | 9,180 | 0.255 | 0.265 |
| 0.47–0.61 | 9,180 | 0.539 | 0.527 |
| 0.75–0.87 | 9,180 | 0.808 | 0.803 |
| 0.96–1.00 | 9,181 | 0.982 | 0.977 |

(Full 10-decile tables for both models are reproducible by running `stage2_pressure.py`.)

### 2.3 An honest asymmetry, and how it's handled

The first-innings model discriminates only weakly in the early overs and progressively more as
the innings matures (WP standard deviation rises from 0.05 at over 1 to 0.23 by over 20). This
is not a modelling flaw — it reflects a real fact about T20 cricket: until the chase actually
happens, nobody has technically lost, so outcome uncertainty is intrinsically higher throughout
the first innings than it is during a chase. The practical effect: average leverage is much
higher and flatter across the first innings (mean 0.889) than during a chase (mean 0.525, std
0.34), so a single global pressure threshold would flag almost every first-innings ball as "high
pressure" and relatively few chase balls.

**Fix:** the high-pressure threshold is set as the **top third (tercile) of the pressure
distribution, computed separately within each innings type.** This puts "relatively high-stakes
for a first-innings ball" and "relatively high-stakes for a chase ball" on a comparable footing,
instead of comparing them on two different scales.

---

## 3. Performance measurement

Every delivery is split into "pressure" (top tercile, as above) and "baseline" (everything else)
for the two players directly involved — the striker and the bowler. For each eligible player,
four pressure-performance signals are computed and combined into one composite rating via equal-
weight z-scores (transparent, no hidden weighting):

**Batting**
1. `pressure_SR_above_expected` — strike rate in pressure balls, minus a **format-mix-adjusted
   expected strike rate** (see §4.2) — *are they good in pressure, in absolute terms, relative to
   a fair baseline?*
2. `pressure_avg` — runs per dismissal in pressure balls, Bayesian-shrunk toward the league
   pressure-dismissal rate (shrinkage strength k=3) so that a player who has faced few pressure
   dismissals isn't thrown to an extreme average by a tiny sample.
3. `delta_SR` — pressure strike rate minus the *same player's own* baseline strike rate —
   *do they step up or fold, relative to their own normal game?*
4. `delta_avg` — the same idea for batting average.

**Bowling** (mirror-image, lower economy is better)
1. `pressure_econ_below_expected` — economy rate in pressure balls, subtracted from a format-
   mix-adjusted expected economy.
2. `pressure_wkt_rate` — wickets per ball bowled under pressure, Bayesian-shrunk the same way.
3. `delta_econ` — baseline economy minus pressure economy (positive = tighter under pressure).
4. `delta_wkt_rate` — pressure wicket rate minus baseline wicket rate.

Byes and leg-byes are excluded from runs charged to the bowler (standard scoring convention) —
`bowler_runs_this_ball` is bat runs plus wide/no-ball extras only.

The word **"reliable"** in the brief is taken literally: a player who is merely good in general
but shows no change under pressure scores reasonably on (1)/(1'), but a player who actively lifts
their game scores additionally on (3)/(4) — the composite rewards both being good under pressure
and being *more* reliable than their own normal level, rather than just reusing a player's
overall season stats.

---

## 4. Fair comparisons

### 4.1 Minimum sample size

A player qualifies only with **≥60 deliveries faced/bowled under pressure** (roughly 10 overs of
genuine pressure exposure) **and ≥150 total deliveries** in the dataset, so the baseline
comparison is also statistically meaningful. This leaves 206 of 824 batters and 222 of 596
bowlers eligible — a deliberate trade-off that excludes small-sample "lucky single innings"
performances in favour of a repeatable signal.

### 4.2 IPL vs. T20I are not the same competition

IPL (T20) scoring is materially higher than T20I scoring on this data — strike rate 141.0 vs.
129.3, economy 9.18 vs. 8.39 runs/over. A player who happens to play mostly bilateral T20I
cricket (often against a wider range of opposition strength, including weaker associate sides)
would look artificially worse on raw pressure-SR/economy purely from format mix, not skill. The
absolute-performance component of the rating is therefore computed **against a format-mix-
weighted expectation per player** — i.e. each player is compared to what a league-average player
would have scored/conceded given the *same* IPL/T20I split of pressure balls they actually faced,
not a single flat global average. Re-running the ranking with vs. without this adjustment produced
the same top-10 names in both lists (reordered slightly) — reassuring, but the adjustment is kept
because it is the methodologically correct thing to do regardless.

### 4.3 Season/opposition strength

No venue, opposition-quality, or season-trend adjustment is applied beyond the WP model's own
situational features and the format-mix correction above. This is disclosed as a limitation in
§6, not hidden.

---

## 5. Evidence for the top 10

### Top 10 batters under pressure

| Rank | Player | Pressure balls | Pressure SR | SR above format-adj. expectation | Pressure avg | Δ SR vs. own baseline | Δ avg vs. own baseline | Pressure matches |
|---|---|---|---|---|---|---|---|---|
| 1 | Mohammad Nawaz | 162 | 156.2 | +25.5 | 47.5 | +20.4 | +31.2 | 25 |
| 2 | Ayush Mhatre | 107 | 204.7 | +64.1 | 37.4 | +36.5 | +7.9 | 10 |
| 3 | Vaibhav Sooryavanshi | 220 | 219.1 | +80.5 | 43.2 | -2.3 | +7.4 | 26 |
| 4 | Mohammad Rizwan | 582 | 122.7 | -8.0 | 66.2 | -10.8 | +28.6 | 32 |
| 5 | Nehal Wadhera | 146 | 155.5 | +14.9 | 43.8 | +20.3 | +23.5 | 16 |
| 6 | Sai Sudharsan | 598 | 141.6 | +1.0 | 61.8 | -13.4 | +20.3 | 47 |
| 7 | Reeza Hendricks | 371 | 145.8 | +15.1 | 47.8 | -1.7 | +20.8 | 28 |
| 8 | Muhammad Waseem | 322 | 146.6 | +15.9 | 42.4 | +2.8 | +17.9 | 19 |
| 9 | Alishan Sharafu | 124 | 131.5 | +0.8 | 40.5 | +8.5 | +20.9 | 8 |
| 10 | George Dockrell | 107 | 149.5 | +18.9 | 34.3 | +16.4 | +12.4 | 16 |

Note: Rizwan and Sudharsan both rank highly despite *negative* strike-rate deltas — they slow
down slightly under pressure but convert that into a much higher pressure average (fewer
dismissals), which the composite correctly rewards as a different, equally valid form of
reliability (the "anchor" profile vs. the "accelerator" profile).

### Top 10 bowlers under pressure

| Rank | Player | Pressure balls | Pressure econ | Econ below format-adj. expectation | Pressure wkt rate | Δ econ vs. own baseline | Δ wkt rate vs. own baseline | Pressure matches |
|---|---|---|---|---|---|---|---|---|
| 1 | Dunith Wellalage | 85 | 6.14 | +2.00 | 0.07 | +3.56 | +0.02 | 9 |
| 2 | Tendai Chatara | 67 | 5.46 | +2.68 | 0.07 | +2.38 | +0.03 | 6 |
| 3 | Anukul Roy | 99 | 8.61 | +0.15 | 0.10 | +0.62 | +0.07 | 15 |
| 4 | William Jacks | 102 | 6.76 | +1.62 | 0.08 | +2.42 | +0.02 | 15 |
| 5 | George Dockrell | 69 | 5.83 | +2.31 | 0.07 | +0.74 | +0.05 | 8 |
| 6 | George Linde | 94 | 7.21 | +0.93 | 0.08 | +1.14 | +0.05 | 9 |
| 7 | Lockie Ferguson | 269 | 7.96 | +0.50 | 0.09 | +1.23 | +0.03 | 34 |
| 8 | Dasun Shanaka | 121 | 7.88 | +0.29 | 0.08 | +1.23 | +0.04 | 19 |
| 9 | Patrick Cummins | 309 | 7.36 | +1.22 | 0.06 | +2.73 | +0.02 | 33 |
| 10 | Sufiyan Muqeem | 111 | 5.03 | +3.11 | 0.06 | +2.16 | -0.01 | 10 |

(Full eligible-player tables with every intermediate number are in `all_eligible_batters.csv`
and `all_eligible_bowlers.csv`, alongside the scripts that produced them.)

---

## 6. Reliability and limitations

### 6.1 Split-half reliability — the headline validity check

For every eligible player, pressure deliveries were sorted chronologically and split into two
halves; the pressure metric (strike rate / economy) was computed independently on each half and
correlated across the player pool:

- **Batting:** r = 0.269, p < 0.0001 (n = 224 players)
- **Bowling:** r = 0.218, p = 0.0007 (n = 237 players)

Both are positive and statistically significant — pressure performance is measuring a real,
repeatable tendency, not pure noise. Both correlations are modest in absolute size, which is
consistent with the wider sports-analytics literature on "clutch" performance (a real but weak
signal): this system is **not** claiming pressure performance is as stable as, say, career
batting average.

### 6.2 Threshold sensitivity — disclosed honestly

Re-running the ranking under alternative, equally defensible choices:

| Alternative | Batter top-10 overlap with reported list | Bowler top-10 overlap |
|---|---|---|
| Wider pressure band (top 50% instead of top 33%) | 7/10 | 4/10 |
| Narrower pressure band (top 20%) | 4/10 | 3/10 |
| Stricter sample minimum (90 pressure balls) | 10/10 | 7/10 |
| Looser sample minimum (40 pressure balls) | 8/10 | 6/10 |

The ranking is **fairly robust to the minimum-sample threshold** but **meaningfully sensitive to
exactly how "high pressure" is defined** — more so for bowlers than batters. This is reported
plainly rather than hidden: it means the top-10 lists above should be read as "the players who
rank highest under one principled, pre-registered definition of pressure (top-tercile leverage,
chosen before any ranking was run, not tuned to produce a nicer-looking list)" rather than as an
unambiguous, threshold-free ground truth. A narrower or wider definition of "pressure" would
promote some names currently just outside the top 10.

### 6.3 Other known limitations
- No venue, pitch, or opposition-bowling/batting-quality adjustment beyond the WP model's own
  situational features and the IPL/T20I format-mix correction.
- The in-sample logistic regression WP models are evaluated out-of-fold for calibration, but are
  still relatively simple (5-6 features, no venue/team effects) — they capture the leverage of a
  situation well on average but will be less precise for unusual match contexts (e.g. a very high-
  or low-scoring venue).
- Bayesian shrinkage strength (k=3) for averages/wicket-rates is a reasonable, standard choice,
  not independently tuned against a held-out target.
- A handful of extras-type edge cases (`other`, `Penalty`, 265 and 1 deliveries respectively out
  of 192,013) are treated as legal deliveries by default; their impact on any player's numbers is
  negligible given the sample sizes involved.

---

## 7. Reproducibility

All five stages (`stage1_enrich_balls.py` through `stage5_sensitivity.py`) run directly against
the unmodified data pack files (`ball_by_ball.csv`, `matches.csv`, `competitions.csv`) and
reproduce every number in this report deterministically (the only randomness, 5-fold
`GroupKFold`, is seeded by data order, not an RNG seed — results are identical across reruns).
