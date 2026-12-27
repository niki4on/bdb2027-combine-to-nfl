# %% [markdown]
# # BDB 2027 exploration 3: 40-yard dash features from tracking, pass-rush outcomes

# %%
import os, glob, json
import numpy as np, pandas as pd
files = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
ct = rd("combine_tracking.csv"); pl = rd("players.csv"); cr = rd("combine_results.csv")
d = ct[(ct.drill_name == "FORTY_YARD_DASH") & (ct.entity_type == "PLAYER")].copy()
d["time"] = pd.to_datetime(d["time"]); d = d.sort_values(["nfl_id", "attempt", "time"])
print(d.groupby(["nfl_id", "attempt"]).size().describe().round(1).to_dict())
print(d.head(3)[["nfl_id", "attempt", "time", "x", "y", "s", "a", "dis"]].to_string())
print("x range", d.x.min(), d.x.max(), "s max", d.s.max())

# %%
def feats(g):
    t = (g.time - g.time.iloc[0]).dt.total_seconds().values
    s = g.s.values; dis = g.dis.values
    mov = np.where(s > 0.5)[0]
    if len(mov) < 10: return None
    i0 = mov[0]; t = t[i0:] - t[i0]; s = s[i0:]; cum = np.cumsum(g.dis.values[i0:])
    out = {}
    for yd in (5, 10, 20, 30, 40):
        k = np.where(cum >= yd)[0]
        out[f"t{yd}"] = t[k[0]] if len(k) else np.nan
    out["peak_s"] = s.max(); out["t_peak"] = t[s.argmax()]
    k10 = np.where(cum >= 10)[0]; out["s10"] = s[k10[0]] if len(k10) else np.nan
    out["acc_2s"] = (s[np.searchsorted(t, 2.0)] - s[0]) / 2.0 if t[-1] >= 2 else np.nan
    out["total_dist"] = cum[-1]
    return out
rows = []
for (pid, att), g in d.groupby(["nfl_id", "attempt"]):
    f = feats(g)
    if f: f.update(nfl_id=pid, attempt=att); rows.append(f)
F = pd.DataFrame(rows)
best = F.dropna(subset=["t40"]).sort_values("t40").groupby("nfl_id").head(1)
m = best.merge(cr[["nfl_id", "forty", "ten_yd_split", "combine_weight", "combine_position"]], on="nfl_id")
print("players with tracked 40:", len(best), "of", d.nfl_id.nunique())
print("corr tracked t40 vs official forty:", round(m.t40.corr(m.forty), 3), " mean diff", round((m.t40 - m.forty).mean(), 3))
print("corr tracked t10 vs official ten_yd_split:", round(m.t10.corr(m.ten_yd_split), 3), " mean diff", round((m.t10 - m.ten_yd_split).mean(), 3))
print(m[["t5", "t10", "t20", "t40", "peak_s", "t_peak", "s10", "acc_2s", "forty"]].describe().round(2).to_string())

# %%
pp = rd("player_play.csv")
pp = pp.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")
pr = pp[pp.player_get_off.notna()]
print("pass-rush rows", len(pr), "players", pr.nfl_id.nunique())
print(pr.groupby("nfl_position").agg(n=("nfl_id", "size"), players=("nfl_id", "nunique")).to_dict())
print(pr.player_get_off.describe().round(3).to_dict())
for c in ["time_to_pressure", "time_to_qb_hurry", "sack", "quick_pressure", "unblocked_pressure", "blitzing", "tackle_for_loss"]:
    print(c, "notna", round(pr[c].notna().mean(), 3), "mean", round(pr[c].astype(float).mean(), 4))
plays = rd("plays.csv") if "plays.csv" in [os.path.basename(p) for p in files] else None
print([os.path.basename(p) for p in files])
