"""Stage 6: phase breakdown (Powerplay/Middle/Death) for the final top-10 players,
for the dashboard. This is a supplementary visualization dimension, not part of the
core pressure-rating methodology (which uses the leverage index, not fixed phases).
"""
import json
import pandas as pd
import numpy as np

OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"

bp = pd.read_pickle(f"{OUT}/balls_pressure.pkl")
bp["is_pressure"] = bp.groupby("innings")["pressure"].transform(lambda s: s >= s.quantile(2 / 3))
bp["over"] = bp["legal_balls_before"] // 6 + 1
bp["phase"] = np.select(
    [bp["over"] <= 6, bp["over"] <= 15],
    ["Powerplay", "Middle"],
    default="Death",
)

top_b = pd.read_csv(f"{OUT}/top10_batters.csv").rename(columns={"striker_id": "id"})
top_w = pd.read_csv(f"{OUT}/top10_bowlers.csv").rename(columns={"bowler_id": "id"})

def batter_phase(pid):
    g = bp[bp.striker_id == pid]
    out = {}
    for ph in ["Powerplay", "Middle", "Death"]:
        d = g[g.phase == ph]
        balls = d["is_legal"].sum()
        runs = d["runs"].sum()
        out[ph] = round(100 * runs / balls, 1) if balls > 0 else None
    return out

def bowler_phase(pid):
    g = bp[bp.bowler_id == pid]
    out = {}
    for ph in ["Powerplay", "Middle", "Death"]:
        d = g[g.phase == ph]
        balls = d["is_legal"].sum()
        runs = d["bowler_runs_this_ball"].sum()
        out[ph] = round(6 * runs / balls, 2) if balls > 0 else None
    return out

batter_phases = {int(pid): batter_phase(pid) for pid in top_b["id"]}
bowler_phases = {int(pid): bowler_phase(pid) for pid in top_w["id"]}

with open(f"{OUT}/phase_breakdown.json", "w") as f:
    json.dump({"batters": batter_phases, "bowlers": bowler_phases}, f, indent=2)

print("Batter SR by phase (Powerplay / Middle / Death):")
for pid in top_b["id"]:
    name = top_b.loc[top_b.id == pid, "name"].iloc[0]
    print(f"  {name}: {batter_phases[int(pid)]}")
print("\nBowler econ by phase (Powerplay / Middle / Death):")
for pid in top_w["id"]:
    name = top_w.loc[top_w.id == pid, "name"].iloc[0]
    print(f"  {name}: {bowler_phases[int(pid)]}")
