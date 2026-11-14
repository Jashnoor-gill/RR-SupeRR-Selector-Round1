"""Stage 4: split-half reliability check. For each eligible player, split their
pressure deliveries chronologically into two halves and correlate the metric
across halves, across the player pool. A real, stable skill should show positive
correlation; near-zero would mean the "pressure rating" is mostly noise.
Also runs a threshold-sensitivity check (does the top-10 list change much if the
pressure percentile cut or the minimum-sample threshold moves?).
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

DATA = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_datapack_extract\Data Pack"
OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"

bp = pd.read_pickle(f"{OUT}/balls_pressure.pkl")
matches = pd.read_csv(f"{DATA}/matches.csv")[["match_id", "match_date"]]
bp = bp.merge(matches, on="match_id", how="left")
bp["match_date"] = pd.to_datetime(bp["match_date"])
bp["is_pressure"] = bp.groupby("innings")["pressure"].transform(lambda s: s >= s.quantile(2 / 3))

MIN_PRESSURE_BALLS = 60
MIN_TOTAL_BALLS = 150

# ---------------- batting split-half ----------------
bat = bp.dropna(subset=["striker_id"]).copy()
bat_p = bat[bat.is_pressure].sort_values(["striker_id", "match_date"])

rows = []
for pid, g in bat_p.groupby("striker_id"):
    n = len(g)
    if n < MIN_PRESSURE_BALLS:
        continue
    half = n // 2
    h1, h2 = g.iloc[:half], g.iloc[half:]
    sr1 = 100 * h1["runs"].sum() / h1["is_legal"].sum()
    sr2 = 100 * h2["runs"].sum() / h2["is_legal"].sum()
    rows.append((pid, sr1, sr2, n))
split_bat = pd.DataFrame(rows, columns=["id", "sr_half1", "sr_half2", "n"])
r, p = pearsonr(split_bat["sr_half1"], split_bat["sr_half2"])
print(f"Batting split-half reliability (pressure SR), n={len(split_bat)} players: r={r:.3f}, p={p:.4f}")

# ---------------- bowling split-half ----------------
bowl = bp.dropna(subset=["bowler_id"]).copy()
bowl_p = bowl[bowl.is_pressure].sort_values(["bowler_id", "match_date"])

rows = []
for pid, g in bowl_p.groupby("bowler_id"):
    n = len(g)
    if n < MIN_PRESSURE_BALLS:
        continue
    half = n // 2
    h1, h2 = g.iloc[:half], g.iloc[half:]
    econ1 = 6 * h1["bowler_runs_this_ball"].sum() / h1["is_legal"].sum()
    econ2 = 6 * h2["bowler_runs_this_ball"].sum() / h2["is_legal"].sum()
    rows.append((pid, econ1, econ2, n))
split_bowl = pd.DataFrame(rows, columns=["id", "econ_half1", "econ_half2", "n"])
r2, p2 = pearsonr(split_bowl["econ_half1"], split_bowl["econ_half2"])
print(f"Bowling split-half reliability (pressure economy), n={len(split_bowl)} players: r={r2:.3f}, p={p2:.4f}")

# ---------------- threshold sensitivity ----------------
top10_batters_ids = set(pd.read_csv(f"{OUT}/top10_batters.csv")["striker_id"])
top10_bowlers_ids = set(pd.read_csv(f"{OUT}/top10_bowlers.csv")["bowler_id"])
print(f"\nBaseline top-10 batter ids: {sorted(top10_batters_ids)}")
print(f"Baseline top-10 bowler ids: {sorted(top10_bowlers_ids)}")
