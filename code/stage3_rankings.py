"""Stage 3: per-player pressure vs. baseline performance, composite reliability
rating, eligibility filtering, and final top-10 batter / bowler rankings.
"""
import pandas as pd
import numpy as np

OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"
MIN_PRESSURE_BALLS = 60   # ~10 overs of pressure-ball exposure; fairness threshold
MIN_TOTAL_BALLS = 150     # enough deliveries overall for a stable baseline

bp = pd.read_pickle(f"{OUT}/balls_pressure.pkl")

# Pressure flag: top tercile of leverage WITHIN each innings type (1st-innings and
# chasing pressure have very different baseline distributions -- see stage2 output --
# so a single global cutoff would call almost every 1st-innings ball "pressure" and
# almost no late chase ball "pressure". A percentile cut taken separately per innings
# type puts both on a comparable "relatively high-stakes for this situation" footing.
bp["is_pressure"] = bp.groupby("innings")["pressure"].transform(lambda s: s >= s.quantile(2 / 3))

BAYES_K = 3  # shrinkage strength for average/strike-rate-style ratios on small samples

def shrink_ratio(num, den, league_rate, k=BAYES_K):
    return (num + k * league_rate) / (den + k)

# ---------------- BATTING ----------------
bat = bp.dropna(subset=["striker_id"]).copy()

# IPL (T20) scoring is materially higher than T20I (SR ~141 vs ~129 on this data) --
# a player who happens to play mostly T20I would otherwise look artificially worse
# on raw pressure_SR purely because of format mix, not skill. Build a format-mix-
# adjusted expectation per player instead of one flat global baseline.
fmt_pressure_sr = bat[bat.is_pressure].groupby("match_format").apply(lambda d: 100 * d["runs"].sum() / d["is_legal"].sum(), include_groups=False)

def bat_agg(g):
    p = g[g.is_pressure]
    b = g[~g.is_pressure]
    p_balls = p["is_legal"].sum(); b_balls = b["is_legal"].sum()
    p_runs = p["runs"].sum(); b_runs = b["runs"].sum()
    p_outs = p["is_wicket"].sum(); b_outs = b["is_wicket"].sum()
    fmt_mix = p.groupby("match_format")["is_legal"].sum()
    expected_sr = (fmt_mix * fmt_pressure_sr.reindex(fmt_mix.index)).sum() / fmt_mix.sum() if fmt_mix.sum() else np.nan
    return pd.Series({
        "name": g["striker_name"].mode().iat[0] if not g["striker_name"].mode().empty else g["striker_name"].iloc[0],
        "pressure_balls": p_balls, "pressure_runs": p_runs, "pressure_outs": p_outs,
        "baseline_balls": b_balls, "baseline_runs": b_runs, "baseline_outs": b_outs,
        "total_balls": g["is_legal"].sum(),
        "pressure_matches": p["match_id"].nunique(),
        "expected_pressure_SR": expected_sr,
    })

bstats = bat.groupby("striker_id").apply(bat_agg, include_groups=False)
bstats["pressure_SR"] = 100 * bstats["pressure_runs"] / bstats["pressure_balls"].replace(0, np.nan)
bstats["baseline_SR"] = 100 * bstats["baseline_runs"] / bstats["baseline_balls"].replace(0, np.nan)
bstats["pressure_avg"] = shrink_ratio(bstats["pressure_runs"], bstats["pressure_outs"], bstats["pressure_runs"].sum()/bstats["pressure_outs"].sum())
bstats["baseline_avg"] = shrink_ratio(bstats["baseline_runs"], bstats["baseline_outs"], bstats["baseline_runs"].sum()/bstats["baseline_outs"].sum())
bstats["pressure_SR_above_expected"] = bstats["pressure_SR"] - bstats["expected_pressure_SR"]
bstats["delta_SR"] = bstats["pressure_SR"] - bstats["baseline_SR"]
bstats["delta_avg"] = bstats["pressure_avg"] - bstats["baseline_avg"]

elig_b = bstats[(bstats.pressure_balls >= MIN_PRESSURE_BALLS) & (bstats.total_balls >= MIN_TOTAL_BALLS)].copy()
print(f"Eligible batters (>= {MIN_PRESSURE_BALLS} pressure balls, >= {MIN_TOTAL_BALLS} total balls): {len(elig_b)} / {len(bstats)}")

for col in ["pressure_SR_above_expected", "pressure_avg", "delta_SR", "delta_avg"]:
    elig_b[f"z_{col}"] = (elig_b[col] - elig_b[col].mean()) / elig_b[col].std()

elig_b["rating"] = elig_b[["z_pressure_SR_above_expected", "z_pressure_avg", "z_delta_SR", "z_delta_avg"]].mean(axis=1)
top_batters = elig_b.sort_values("rating", ascending=False).head(10)

print("\n=== TOP 10 BATTERS UNDER PRESSURE ===")
print(top_batters[["name", "pressure_balls", "pressure_runs", "pressure_SR", "expected_pressure_SR",
                    "pressure_SR_above_expected", "pressure_avg",
                    "baseline_SR", "baseline_avg", "delta_SR", "delta_avg", "pressure_matches", "rating"]]
      .to_string(float_format=lambda x: f"{x:.1f}"))

# ---------------- BOWLING ----------------
bowl = bp.dropna(subset=["bowler_id"]).copy()
fmt_pressure_econ = bowl[bowl.is_pressure].groupby("match_format").apply(lambda d: 6 * d["bowler_runs_this_ball"].sum() / d["is_legal"].sum(), include_groups=False)

def bowl_agg(g):
    p = g[g.is_pressure]
    b = g[~g.is_pressure]
    p_balls = p["is_legal"].sum(); b_balls = b["is_legal"].sum()
    p_runs = p["bowler_runs_this_ball"].sum(); b_runs = b["bowler_runs_this_ball"].sum()
    p_wkts = p["is_wicket"].sum(); b_wkts = b["is_wicket"].sum()
    fmt_mix = p.groupby("match_format")["is_legal"].sum()
    expected_econ = (fmt_mix * fmt_pressure_econ.reindex(fmt_mix.index)).sum() / fmt_mix.sum() if fmt_mix.sum() else np.nan
    return pd.Series({
        "name": g["bowler_name"].mode().iat[0] if not g["bowler_name"].mode().empty else g["bowler_name"].iloc[0],
        "pressure_balls": p_balls, "pressure_runs": p_runs, "pressure_wkts": p_wkts,
        "baseline_balls": b_balls, "baseline_runs": b_runs, "baseline_wkts": b_wkts,
        "total_balls": g["is_legal"].sum(),
        "pressure_matches": p["match_id"].nunique(),
        "expected_pressure_econ": expected_econ,
    })

wstats = bowl.groupby("bowler_id").apply(bowl_agg, include_groups=False)
wstats["pressure_econ"] = 6 * wstats["pressure_runs"] / wstats["pressure_balls"].replace(0, np.nan)
wstats["baseline_econ"] = 6 * wstats["baseline_runs"] / wstats["baseline_balls"].replace(0, np.nan)
wstats["pressure_wkt_rate"] = shrink_ratio(wstats["pressure_wkts"], wstats["pressure_balls"], wstats["pressure_wkts"].sum()/wstats["pressure_balls"].sum())
wstats["baseline_wkt_rate"] = shrink_ratio(wstats["baseline_wkts"], wstats["baseline_balls"], wstats["baseline_wkts"].sum()/wstats["baseline_balls"].sum())
wstats["pressure_econ_below_expected"] = wstats["expected_pressure_econ"] - wstats["pressure_econ"]  # positive = tighter than format-adjusted expectation
wstats["delta_econ"] = wstats["baseline_econ"] - wstats["pressure_econ"]        # positive = tighter under pressure
wstats["delta_wkt_rate"] = wstats["pressure_wkt_rate"] - wstats["baseline_wkt_rate"]  # positive = more wickets under pressure

elig_w = wstats[(wstats.pressure_balls >= MIN_PRESSURE_BALLS) & (wstats.total_balls >= MIN_TOTAL_BALLS)].copy()
print(f"\nEligible bowlers (>= {MIN_PRESSURE_BALLS} pressure balls, >= {MIN_TOTAL_BALLS} total balls): {len(elig_w)} / {len(wstats)}")

for col in ["pressure_econ_below_expected", "pressure_wkt_rate", "delta_econ", "delta_wkt_rate"]:
    elig_w[f"z_{col}"] = (elig_w[col] - elig_w[col].mean()) / elig_w[col].std()

elig_w["rating"] = elig_w[["z_pressure_econ_below_expected", "z_pressure_wkt_rate", "z_delta_econ", "z_delta_wkt_rate"]].mean(axis=1)
top_bowlers = elig_w.sort_values("rating", ascending=False).head(10)

print("\n=== TOP 10 BOWLERS UNDER PRESSURE ===")
print(top_bowlers[["name", "pressure_balls", "pressure_wkts", "pressure_econ", "expected_pressure_econ",
                    "pressure_econ_below_expected", "pressure_wkt_rate",
                    "baseline_econ", "delta_econ", "delta_wkt_rate", "pressure_matches", "rating"]]
      .to_string(float_format=lambda x: f"{x:.2f}"))

elig_b.sort_values("rating", ascending=False).to_csv(f"{OUT}/all_eligible_batters.csv")
elig_w.sort_values("rating", ascending=False).to_csv(f"{OUT}/all_eligible_bowlers.csv")
top_batters.to_csv(f"{OUT}/top10_batters.csv")
top_bowlers.to_csv(f"{OUT}/top10_bowlers.csv")
print(f"\nWrote ranking CSVs to {OUT}")
