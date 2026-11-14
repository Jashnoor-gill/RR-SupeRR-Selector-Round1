"""Stage 5: does the top-10 list change much under a different (still reasonable)
choice of pressure percentile cut or minimum-sample threshold? Robustness check for
the methodology report's Reliability & Limitations section.
"""
import pandas as pd
import numpy as np

OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"
BAYES_K = 3

def shrink_ratio(num, den, league_rate, k=BAYES_K):
    return (num + k * league_rate) / (den + k)

def run(bp, pctile, min_pressure_balls, min_total_balls):
    bp = bp.copy()
    bp["is_pressure"] = bp.groupby("innings")["pressure"].transform(lambda s: s >= s.quantile(pctile))

    bat = bp.dropna(subset=["striker_id"]).copy()

    def bat_agg(g):
        p = g[g.is_pressure]; b = g[~g.is_pressure]
        return pd.Series({
            "name": g["striker_name"].iloc[0],
            "pressure_balls": p["is_legal"].sum(), "pressure_runs": p["runs"].sum(), "pressure_outs": p["is_wicket"].sum(),
            "baseline_balls": b["is_legal"].sum(), "baseline_runs": b["runs"].sum(), "baseline_outs": b["is_wicket"].sum(),
            "total_balls": g["is_legal"].sum(),
        })
    bstats = bat.groupby("striker_id").apply(bat_agg, include_groups=False)
    bstats["pressure_SR"] = 100 * bstats["pressure_runs"] / bstats["pressure_balls"].replace(0, np.nan)
    bstats["baseline_SR"] = 100 * bstats["baseline_runs"] / bstats["baseline_balls"].replace(0, np.nan)
    bstats["pressure_avg"] = shrink_ratio(bstats["pressure_runs"], bstats["pressure_outs"], bstats["pressure_runs"].sum() / bstats["pressure_outs"].sum())
    bstats["baseline_avg"] = shrink_ratio(bstats["baseline_runs"], bstats["baseline_outs"], bstats["baseline_runs"].sum() / bstats["baseline_outs"].sum())
    bstats["delta_SR"] = bstats["pressure_SR"] - bstats["baseline_SR"]
    bstats["delta_avg"] = bstats["pressure_avg"] - bstats["baseline_avg"]
    elig_b = bstats[(bstats.pressure_balls >= min_pressure_balls) & (bstats.total_balls >= min_total_balls)].copy()
    for col in ["pressure_SR", "pressure_avg", "delta_SR", "delta_avg"]:
        elig_b[f"z_{col}"] = (elig_b[col] - elig_b[col].mean()) / elig_b[col].std()
    elig_b["rating"] = elig_b[["z_pressure_SR", "z_pressure_avg", "z_delta_SR", "z_delta_avg"]].mean(axis=1)
    top_b = set(elig_b.sort_values("rating", ascending=False).head(10).index)

    bowl = bp.dropna(subset=["bowler_id"]).copy()

    def bowl_agg(g):
        p = g[g.is_pressure]; b = g[~g.is_pressure]
        return pd.Series({
            "name": g["bowler_name"].iloc[0],
            "pressure_balls": p["is_legal"].sum(), "pressure_runs": p["bowler_runs_this_ball"].sum(), "pressure_wkts": p["is_wicket"].sum(),
            "baseline_balls": b["is_legal"].sum(), "baseline_runs": b["bowler_runs_this_ball"].sum(), "baseline_wkts": b["is_wicket"].sum(),
            "total_balls": g["is_legal"].sum(),
        })
    wstats = bowl.groupby("bowler_id").apply(bowl_agg, include_groups=False)
    wstats["pressure_econ"] = 6 * wstats["pressure_runs"] / wstats["pressure_balls"].replace(0, np.nan)
    wstats["baseline_econ"] = 6 * wstats["baseline_runs"] / wstats["baseline_balls"].replace(0, np.nan)
    wstats["pressure_wkt_rate"] = shrink_ratio(wstats["pressure_wkts"], wstats["pressure_balls"], wstats["pressure_wkts"].sum() / wstats["pressure_balls"].sum())
    wstats["baseline_wkt_rate"] = shrink_ratio(wstats["baseline_wkts"], wstats["baseline_balls"], wstats["baseline_wkts"].sum() / wstats["baseline_balls"].sum())
    wstats["delta_econ"] = wstats["baseline_econ"] - wstats["pressure_econ"]
    wstats["delta_wkt_rate"] = wstats["pressure_wkt_rate"] - wstats["baseline_wkt_rate"]
    elig_w = wstats[(wstats.pressure_balls >= min_pressure_balls) & (wstats.total_balls >= min_total_balls)].copy()
    for col in ["pressure_econ", "pressure_wkt_rate", "delta_econ", "delta_wkt_rate"]:
        elig_w[f"z_{col}"] = (elig_w[col] - elig_w[col].mean()) / elig_w[col].std()
    elig_w["z_pressure_econ"] *= -1
    elig_w["rating"] = elig_w[["z_pressure_econ", "z_pressure_wkt_rate", "z_delta_econ", "z_delta_wkt_rate"]].mean(axis=1)
    top_w = set(elig_w.sort_values("rating", ascending=False).head(10).index)
    return top_b, top_w


bp = pd.read_pickle(f"{OUT}/balls_pressure.pkl")

base_b, base_w = run(bp, 2/3, 60, 150)
configs = [
    ("wider pressure band (top 50%)", 1/2, 60, 150),
    ("narrower pressure band (top 20%)", 0.8, 60, 150),
    ("stricter sample min (90 pressure balls)", 2/3, 90, 150),
    ("looser sample min (40 pressure balls)", 2/3, 40, 150),
]
print(f"Baseline top-10 batters: {sorted(base_b)}")
print(f"Baseline top-10 bowlers: {sorted(base_w)}\n")
for label, pctile, minp, mint in configs:
    tb, tw = run(bp, pctile, minp, mint)
    print(f"{label}: batters overlap {len(tb & base_b)}/10, bowlers overlap {len(tw & base_w)}/10")
