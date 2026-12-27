# %% [markdown]
# # BDB 2027 exploration 4: schema of in-game tracking, pilot on one week
# Hypothesis (written before any result): see analysis_v6. This script only checks data layout and units.

# %%
import os, glob
import numpy as np, pandas as pd
files = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
print([os.path.basename(p) + " %.0fMB" % (os.path.getsize(p) / 1e6) for p in files])
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
games = rd("games.csv"); print(games.columns.tolist()); print(games.head(3).to_string())
p = [p for p in files if "game_tracking_2023" in p][0]
g = pd.read_csv(p, nrows=300000); print(g.columns.tolist()); print(g.head(3).to_string())
print(g.dtypes.to_dict())
print("events:", g.event.value_counts().head(30).to_dict())
print("entity types:", g.entity_type.value_counts().to_dict() if "entity_type" in g else "no entity_type")
print("s quantiles", g.s.quantile([.5, .9, .99, .999, 1]).round(2).to_dict())

# %%
gm = rd("games.csv"); wk = [c for c in gm.columns if "week" in c.lower()]
print("week cols", wk)
pl = rd("players.csv")
cols = ["game_id", "play_id", "nfl_id", "frame_id", "x", "y", "s", "a", "event"]
cols = [c for c in cols if c in g.columns]
gt = pd.read_csv(p, usecols=cols)
print("rows 2023", len(gt), "games", gt.game_id.nunique(), "players", gt.nfl_id.nunique(), "rookies", gt.nfl_id.isin(pl.nfl_id).sum())
r = gt[gt.nfl_id.isin(pl.nfl_id)]
print("rookie rows", len(r), "plays", r.groupby(["game_id", "play_id"]).ngroups)
pk = r.groupby(["nfl_id", "game_id", "play_id"]).s.max().reset_index()
print("per-play peak speed quantiles", pk.s.quantile([.5, .9, .99, 1]).round(2).to_dict())
top = pk.merge(pl[["nfl_id", "display_name", "nfl_position"]], on="nfl_id").sort_values("s", ascending=False).head(10)
print(top.to_string())
