"""Stage 2: fit two win-probability models (innings 1 = batting first, innings 2 =
chasing) from match-state features, then derive a Pressure/Leverage Index per ball:

    Pressure = 4 * WP * (1 - WP)

This is the standard "leverage index" shape used in sports win-probability analytics
(e.g. baseball Leverage Index, cricket WASP): it is 0 when the match is already
effectively decided and peaks at 1 when the win probability is exactly 50/50, i.e.
the situation is genuinely in the balance. Because WP itself is a function of
required rate, wickets in hand, balls remaining and innings stage, this single
leverage number folds in every situational signal the problem statement names,
without an arbitrary hand-picked weighted formula.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"

bb = pd.read_pickle(f"{OUT}/balls_enriched.pkl")

# ---------- Innings 2 (chasing) WP model ----------
inn2 = bb[bb["innings"] == 2].copy()
inn2 = inn2[inn2["balls_remaining"] > 0]  # WP undefined with 0 balls left
overs_rem = inn2["balls_remaining"] / 6.0
req_rate = inn2["req_rate"].clip(-20, 60)  # cap pathological extremes, document as limitation
wkts_hand = inn2["wkts_in_hand_before"]
X2 = np.column_stack([
    req_rate, wkts_hand, overs_rem,
    req_rate * wkts_hand, req_rate / (overs_rem + 1),
])
y2 = inn2["batting_won"].values
groups2 = inn2["match_id"].values

scaler2 = StandardScaler().fit(X2)
X2s = scaler2.transform(X2)

gkf = GroupKFold(n_splits=5)
oof2 = np.zeros(len(y2))
for tr, te in gkf.split(X2s, y2, groups2):
    m = LogisticRegression(max_iter=1000, C=1.0)
    m.fit(X2s[tr], y2[tr])
    oof2[te] = m.predict_proba(X2s[te])[:, 1]

model2 = LogisticRegression(max_iter=1000, C=1.0).fit(X2s, y2)
inn2["wp"] = oof2  # out-of-fold WP, no same-match leakage into its own prediction
inn2["pressure"] = 4 * inn2["wp"] * (1 - inn2["wp"])

# calibration check
bins = pd.qcut(inn2["wp"], 10, duplicates="drop")
calib2 = inn2.groupby(bins, observed=True).agg(n=("batting_won", "size"), pred=("wp", "mean"), actual=("batting_won", "mean"))
print("=== Innings-2 (chasing) WP calibration (out-of-fold) ===")
print(calib2)
print(f"n={len(inn2)}, mean pressure={inn2['pressure'].mean():.3f}")

# ---------- Innings 1 (batting first) WP model ----------
inn1 = bb[bb["innings"] == 1].copy()
overs_rem1 = inn1["balls_remaining"] / 6.0
balls_bowled1 = inn1["legal_balls_before"]
score1 = inn1["runs_before"]
wkts_hand1 = 10 - inn1["wkts_before"]
run_rate1 = np.where(balls_bowled1 > 0, score1 / (balls_bowled1 / 6.0), 0)
X1 = np.column_stack([
    score1, wkts_hand1, overs_rem1, run_rate1, run_rate1 * wkts_hand1,
])
y1 = inn1["batting_won"].values
groups1 = inn1["match_id"].values

scaler1 = StandardScaler().fit(X1)
X1s = scaler1.transform(X1)

oof1 = np.zeros(len(y1))
for tr, te in gkf.split(X1s, y1, groups1):
    m = LogisticRegression(max_iter=1000, C=1.0)
    m.fit(X1s[tr], y1[tr])
    oof1[te] = m.predict_proba(X1s[te])[:, 1]

model1 = LogisticRegression(max_iter=1000, C=1.0).fit(X1s, y1)
inn1["wp"] = oof1
inn1["pressure"] = 4 * inn1["wp"] * (1 - inn1["wp"])

bins1 = pd.qcut(inn1["wp"], 10, duplicates="drop")
calib1 = inn1.groupby(bins1, observed=True).agg(n=("batting_won", "size"), pred=("wp", "mean"), actual=("batting_won", "mean"))
print("\n=== Innings-1 (batting first) WP calibration (out-of-fold) ===")
print(calib1)
print(f"n={len(inn1)}, mean pressure={inn1['pressure'].mean():.3f}")

balls_pressure = pd.concat([inn1, inn2], axis=0).sort_values(["match_id", "innings", "innings_ball_num"])
balls_pressure.to_pickle(f"{OUT}/balls_pressure.pkl")
print(f"\nWrote {OUT}/balls_pressure.pkl, {len(balls_pressure)} rows")

# Sanity check the whole leverage construction: pressure should be meaningfully
# higher, on average, in matches that ended up close (small margins / tight finishes)
# than in blowouts -- that's the central claim the leverage index rests on.
matches_margin = balls_pressure.groupby("match_id")["pressure"].mean().rename("mean_pressure")
print("\n=== Sanity check: mean pressure by match closeness (needs matches.csv result) ===")
print(matches_margin.describe())
