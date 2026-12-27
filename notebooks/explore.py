# %% [markdown]
# # BDB 2027 data exploration (schema, sizes, coverage)

# %%
import os, glob, collections
import pandas as pd
ROOT = "/kaggle/input"
files = sorted(glob.glob(ROOT + "/**/*.csv", recursive=True))
for p in files:
    n = sum(1 for _ in open(p, "rb")) - 1
    h = pd.read_csv(p, nrows=2)
    print(os.path.relpath(p, ROOT), "rows", n, "cols", len(h.columns), f"{os.path.getsize(p)/1e6:.0f}MB")

# %%
for p in files:
    h = pd.read_csv(p, nrows=3)
    print("\n##", os.path.basename(p)); print(h.iloc[:2].T.to_string(max_colwidth=28))

# %%
def rd(name, **kw):
    return pd.read_csv([p for p in files if os.path.basename(p) == name][0], **kw)
names = [os.path.basename(p) for p in files]
print(names)
pl = rd("players.csv"); cr = rd("combine_results.csv")
print(pl.nfl_position.value_counts().to_dict()); print(pl.draft_year.value_counts().to_dict())
print(cr.isna().sum().to_dict())
print(cr.groupby("combine_position").size().to_dict())
