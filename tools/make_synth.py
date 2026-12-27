"""Writes a SYNTHETIC stand-in with the same file/column names as the BDB 2027 data (for debugging code only, never for results)."""
import numpy as np, pandas as pd, os, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True); r = np.random.default_rng(3)
N = 260
pos = r.choice(["DE", "DT", "NT", "OLB", "WR", "CB", "OT"], N, p=[.2, .2, .05, .15, .15, .15, .1])
ids = np.arange(1000, 1000 + N)
pl = pd.DataFrame({"nfl_id": ids, "display_name": "x", "draft_year": r.choice([2023, 2024, 2025], N), "nfl_position": pos, "birth_date": "2001-01-01", "college_name": "c", "college_conference": "c", "draft_round": r.integers(1, 8, N), "draft_pick_within_round": 1, "draft_overall_pick": r.integers(1, 250, N)})
speed = r.normal(0, 1, N)
cr = pd.DataFrame({"draft_year": pl.draft_year, "nfl_id": ids, "combine_position": pos, "combine_height": r.normal(75, 2, N), "combine_weight": np.where(np.isin(pos, ["DT", "NT", "OT"]), 300, 250) + r.normal(0, 12, N), "hand_size": 9.5, "arm_length": 33, "wing_span": 80,
    "ten_yd_split": 1.7 - 0.05 * speed + r.normal(0, .03, N), "forty": 4.7 - 0.12 * speed + r.normal(0, .05, N), "vertical": 33 + 2 * speed, "broad_jump": 115 + 5 * speed, "three_cone": 7.2, "short_shuttle": 4.4, "bench_reps": 20, "ngs_athleticism_score": 70, "ngs_college_production_score": 60, "ngs_final_score": 65})
rows = []
for k, pid in enumerate(ids):
    for att in (1, 2):
        v = 9.5 + 0.7 * speed[k] + r.normal(0, .2); tt = np.arange(0, 6.5, 0.1)
        sp = v * (1 - np.exp(-tt / (1.5 - 0.1 * speed[k]))) ; x = 10 + np.cumsum(sp * 0.1)
        for j in range(len(tt)):
            rows.append(("2023", "e", pid, "PLAYER", pd.Timestamp("2023-03-01") + pd.Timedelta(seconds=tt[j] + 100 * att), "FORTY_YARD_DASH", "FORTY_YARD_DASH", att, x[j], 26.0, sp[j], 0.0, sp[j] * .1, 90.0))
    if pos[k] in ("DE", "DT", "NT", "OLB"):
        for att in (1, 2):
            v = 6 + 0.5 * speed[k] + r.normal(0, .3); tt = np.arange(0, 4, 0.1); sp = v * (1 - np.exp(-tt / .8)); x = 20 + np.cumsum(sp * .1)
            for j in range(len(tt)):
                rows.append(("2023", "e", pid, "PLAYER", pd.Timestamp("2023-03-01") + pd.Timedelta(seconds=tt[j] + 300 * att), "SKILL_DRILLS_DL", "PASS_RUSH_DRILL", att, x[j], 26.0, sp[j], 0.0, sp[j] * .1, 90.0))
ct = pd.DataFrame(rows, columns=["draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s", "a", "dis", "dir"]); ct["time"] = ct.time.astype(str)
pp = []
for k, pid in enumerate(ids):
    if pos[k] in ("DE", "DT", "NT", "OLB"):
        n = r.integers(150, 600); go = np.clip(1.05 - 0.08 * speed[k] + r.normal(0, .25, n), .05, 2)
        pr = r.random(n) < (0.08 + 0.01 * speed[k])
        pp.append(pd.DataFrame({"game_id": r.integers(1, 100, n), "play_id": np.arange(n), "nfl_id": pid, "player_get_off": go, "time_to_pressure": np.where(pr, 3.0, np.nan), "sack": np.where(r.random(n) < .014, 1.0, 0.0), "tackle_for_loss": 0.0}))
pp = pd.concat(pp)
for n_, d_ in (("players.csv", pl), ("combine_results.csv", cr), ("combine_tracking.csv", ct), ("player_play.csv", pp)): d_.to_csv(os.path.join(out, n_), index=False)
print("synthetic written", out)
