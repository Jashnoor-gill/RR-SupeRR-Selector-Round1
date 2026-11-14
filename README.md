# SupeRR Selector Season 2 — Round 1: Who Delivers When It Matters

Pressure-performance analytics for Rajasthan Royals' SupeRR Selector Season 2, Round 1: identifying
the top 10 most reliable batters and bowlers under pressure from IPL + T20I ball-by-ball data
(2022–2026).

**[Open the interactive dashboard](./index.html)** · **[Full methodology report](./methodology_report.md)**

## What this does

Builds a win-probability-based leverage index from match outcomes (not a hand-picked weighted
formula), splits every delivery into "pressure" vs. "baseline" for the player involved, and ranks
players on absolute pressure performance (adjusted for the real IPL/T20I scoring-rate gap) plus
resilience versus their own normal game. Validated with out-of-fold win-probability calibration,
split-half reliability, and a threshold-sensitivity check — all reported honestly, including where
the ranking is less stable (see the methodology report §6).

## Results

**Top 10 batters:** Mohammad Nawaz, Ayush Mhatre, Vaibhav Sooryavanshi, Mohammad Rizwan, Nehal
Wadhera, Sai Sudharsan, Reeza Hendricks, Muhammad Waseem, Alishan Sharafu, George Dockrell.

**Top 10 bowlers:** Dunith Wellalage, Tendai Chatara, Anukul Roy, William Jacks, George Dockrell,
George Linde, Lockie Ferguson, Dasun Shanaka, Patrick Cummins, Sufiyan Muqeem.

⚠️ Mohammad Nawaz and Mohammad Rizwan are currently ineligible for the IPL auction (Pakistani
nationals, under current BCCI policy) — flagged in the dashboard and report rather than silently
removed, since the ranking itself is data-driven, not reputation- or availability-filtered.

## Repository structure

```
index.html              # Interactive dashboard (open directly, no server needed)
dashboard_data.json     # Data embedded in the dashboard (same numbers as data/*.csv)
methodology_report.md   # Full write-up: pressure definition, fairness, evidence, limitations
code/
  stage1_enrich_balls.py      # Match-state reconstruction from raw ball-by-ball data
  stage2_pressure.py          # Win-probability models + leverage index
  stage3_rankings.py          # Per-player pressure vs. baseline ratings, eligibility filter
  stage4_reliability.py       # Split-half reliability check
  stage5_sensitivity.py       # Threshold-sensitivity robustness check
  stage6_phase_breakdown.py   # Powerplay/Middle/Death breakdown for the dashboard
data/
  top10_batters.csv            # Final ranked batter list with full stats
  top10_bowlers.csv            # Final ranked bowler list with full stats
  all_eligible_batters.csv     # Every eligible batter (206/824), for cross-checking
  all_eligible_bowlers.csv     # Every eligible bowler (222/596), for cross-checking
  phase_breakdown.json         # Phase splits for the top-10 players
```

## Reproducing

Run `code/stage1_enrich_balls.py` through `stage6_phase_breakdown.py` in order against the
original data pack (`ball_by_ball.csv`, `matches.csv`, `competitions.csv` — not included here,
per the competition's data-sharing restriction). Requires `pandas`, `numpy`, `scikit-learn`,
`scipy`. Every number in the dashboard and report is reproducible this way; no external data was
added beyond the supplied data pack.
