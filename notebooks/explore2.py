# %% [markdown]
# # BDB 2027 exploration 2: combine tracking and player_play coverage

# %%
import os, glob
import numpy as np, pandas as pd
files = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
ct = rd("combine_tracking.csv")
print(ct.entity_type.value_counts().to_dict())
print(ct.groupby(["drill_type", "drill_name"]).agg(rows=("x", "size"), players=("nfl_id", "nunique"), attempts=("attempt", "max")).to_string())
print("players with tracking:", ct.nfl_id.nunique())
g = ct.sort_values("time").groupby(["nfl_id", "drill_name", "attempt"]).size()
print("frames per attempt (median, min, max):", g.median(), g.min(), g.max())
t = pd.to_datetime(ct.time.iloc[:50]); print("dt between frames (s):", t.diff().dt.total_seconds().median())

# %%
pp = rd("player_play.csv")
pl = rd("players.csv")
m = pp.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id", how="left")
print("player_play rows", len(pp), "players", pp.nfl_id.nunique())
nn = m.groupby("nfl_position").agg(lambda s: s.notna().mean()).round(2)
keep = [c for c in nn.columns if nn[c].between(0.01, 0.99).any() or nn[c].max() > 0.02]
print(m.nfl_position.value_counts().to_dict())
print(nn[[c for c in ["rec_yards", "target", "separation_at_pass_forward", "cushion", "pressure_allowed", "dropback_duration", "time_to_pressure", "tackle", "sack", "player_get_off", "coverage_assignment"] if c in nn.columns]].to_string())

# %%
pcs = rd("player_career_successes.csv")
print(pcs.describe().T.round(2).to_string())
