"""Stage 1: load the RR data pack and attach match-state (score, wickets, balls
remaining, target where applicable) to every legal/illegal delivery.
Writes balls_enriched.parquet for stage 2 to consume.
"""
import pandas as pd
import numpy as np

DATA = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_datapack_extract\Data Pack"
OUT = r"C:\Users\Jashnoor\AppData\Local\Temp\claude\3faff08a5adac771\105fbcc7-db2c-416b-a12e-7acdef5f7a63\scratchpad\rr_hackathon"

# Competitions explicitly out of scope: emerging-team / "Rising Stars" tournaments are
# neither IPL nor full T20I, and are a different (much weaker) player pool. The brief
# scopes the dataset to "IPL and T20I data from 2022 onwards" -- excluding these two
# keeps the rankings comparable across a consistent competitive standard.
EXCLUDE_COMPS = {2670, 3289}  # Mens T20 Emerging Teams Asia Cup 2024, Asia Cup Rising Stars 2025

comps = pd.read_csv(f"{DATA}/competitions.csv")
matches = pd.read_csv(f"{DATA}/matches.csv")
bb = pd.read_csv(f"{DATA}/ball_by_ball.csv")

comps_keep = comps[~comps["comp_id"].isin(EXCLUDE_COMPS)]
matches = matches.merge(
    comps_keep[["comp_id", "match_format", "season", "comp_name"]], on="comp_id", how="inner"
)

# Drop matches with no usable result (abandoned / no result / unresolved tie) --
# win probability / leverage is undefined without a final outcome.
bad = matches["win_team_id"].isna() | (matches["win_team_id"] == 0)
print(f"Dropping {bad.sum()} matches with no result (abandoned/no-result/unresolved tie)")
matches = matches[~bad].copy()

bb = bb.merge(
    matches[
        [
            "match_id", "match_format", "season", "comp_name", "knock_out", "win_team_id",
            "home_team_id", "away_team_id",
            "first_inn_revised_overs", "second_inn_revised_overs", "revised_target",
        ]
    ],
    on="match_id", how="inner",
)
print(f"Balls after competition/result filter: {len(bb)}")

# Keep only normal innings (1,2); Super Overs (innings 3,4) are a different,
# ultra-short format and are excluded from this analysis.
bb = bb[bb["innings"].isin([1, 2])].copy()
print(f"Balls after dropping Super Overs: {len(bb)}")

bb = bb.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)

bb["is_legal"] = ~bb["extras_type"].isin(["wide", "Overstep"])
bb["team_runs_this_ball"] = bb["runs"] + bb["extras1_runs"] + bb["extras_2_runs"]
# byes/leg-byes count toward the team total but are NOT charged to the bowler
# (standard cricket scoring convention) -- bat runs + wide/no-ball extras are.
bowler_charged = ~bb["extras_type"].isin(["byes", "legbyes"])
bb["bowler_runs_this_ball"] = bb["runs"] + np.where(
    bowler_charged, bb["extras1_runs"] + bb["extras_2_runs"], 0
)

grp = bb.groupby(["match_id", "innings"], sort=False)
bb["legal_balls_before"] = grp["is_legal"].cumsum() - bb["is_legal"].astype(int)
bb["runs_before"] = grp["team_runs_this_ball"].cumsum() - bb["team_runs_this_ball"]
bb["wkts_before"] = grp["is_wicket"].cumsum().astype(int) - bb["is_wicket"].astype(int)

# NOTE: first/second_inn_revised_overs are already expressed in legal BALLS
# (values like 48, 102, 114 -- all multiples of 6), not in overs. No *6 needed.
ov1 = bb["first_inn_revised_overs"].where(bb["innings"] == 1)
ov2 = bb["second_inn_revised_overs"].where(bb["innings"] == 2)
revised_balls = ov1.fillna(ov2)
bb["total_balls_innings"] = np.where(revised_balls.notna() & (revised_balls > 0), revised_balls, 120)

bb["balls_remaining"] = (bb["total_balls_innings"] - bb["legal_balls_before"]).clip(lower=0)

inn1_totals = (
    bb[bb["innings"] == 1].groupby("match_id")["team_runs_this_ball"].sum().rename("inn1_total")
)
bb = bb.merge(inn1_totals, on="match_id", how="left")

target = np.where(bb["revised_target"].notna() & (bb["revised_target"] > 0), bb["revised_target"], bb["inn1_total"] + 1)
bb["target"] = np.where(bb["innings"] == 2, target, np.nan)

bb["runs_needed"] = bb["target"] - bb["runs_before"]
with np.errstate(divide="ignore", invalid="ignore"):
    bb["req_rate"] = np.where(
        (bb["innings"] == 2) & (bb["balls_remaining"] > 0),
        bb["runs_needed"] / (bb["balls_remaining"] / 6.0),
        np.nan,
    )

bb["wkts_in_hand_before"] = 10 - bb["wkts_before"]

# did the team facing THIS ball ultimately win the match? (label for the WP model;
# used only in aggregate across many matches -- never leaks this match's own ball-level
# outcome beyond the single final win/loss fact every leverage-index model is built on)
bb["batting_won"] = (bb["batting_team_id"] == bb["win_team_id"]).astype(int)

keep_cols = [
    "match_id", "innings", "innings_ball_num", "match_format", "season", "comp_name", "knock_out",
    "batting_team_id", "bowling_team_id",
    "striker_id", "striker_name", "non_striker_id", "bowler_id", "bowler_name",
    "batting_order", "runs", "team_runs_this_ball", "bowler_runs_this_ball", "is_four", "is_six", "is_wicket",
    "dismissal_type", "dismissed_player_id", "extras_type", "is_legal",
    "legal_balls_before", "runs_before", "wkts_before", "total_balls_innings", "balls_remaining",
    "target", "runs_needed", "req_rate", "wkts_in_hand_before", "batting_won",
]
bb_out = bb[keep_cols].copy()
bb_out.to_pickle(f"{OUT}/balls_enriched.pkl")
print(f"Wrote {OUT}/balls_enriched.pkl, {len(bb_out)} rows")
print(bb_out[bb_out["innings"] == 2][["req_rate", "wkts_in_hand_before", "balls_remaining"]].describe())
