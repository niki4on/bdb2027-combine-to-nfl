# %% [markdown]
# # BDB 2027 exploration 5: which player_play columns exist for defensive backs (coverage outcome)
# %%
import os, glob
import numpy as np, pandas as pd
files = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
pl = rd("players.csv"); pp = rd("player_play.csv").merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")
db = pp[pp.nfl_position.isin(["CB", "SS", "FS"])]
print("DB rows", len(db), "players", db.nfl_id.nunique())
nn = db.notna().sum(); print({c: int(v) for c, v in nn.items() if v > 0})
for c in db.columns:
    if db[c].notna().sum() > 1000 and db[c].nunique() <= 12 and c not in ("nfl_id",): print(c, db[c].value_counts(dropna=True).head(8).to_dict())
print("numeric DB cols:", db.select_dtypes("number").describe().T[["count", "mean", "std", "min", "max"]].round(2).to_string())
