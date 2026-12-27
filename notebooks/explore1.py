# %%
import os, glob
import numpy as np, pandas as pd
ROOT = "/kaggle/input"
files = sorted(glob.glob(ROOT + "/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
pl = rd("players.csv"); cr = rd("combine_results.csv"); pp = rd("player_play.csv"); ct = rd("combine_tracking.csv", usecols=["nfl_id","entity_type","drill_type","drill_name","attempt","event_id"])
print("players by position:", pl.nfl_position.value_counts().to_dict())
pt = ct[ct.entity_type == "PLAYER"]
print("drill_type players:", pt.groupby("drill_type").nfl_id.nunique().to_dict())
print("drill_name players:"); print(pt.groupby(["drill_type","drill_name"]).nfl_id.nunique().to_string())
pp = pp.merge(pl[["nfl_id","nfl_position"]], on="nfl_id")
print("pp rows", len(pp), "cols with non-null counts:")
print(pp.notna().sum().to_string())
# per position group: players with >= k relevant snaps
def cnt(mask, label, k=(30, 100)):
    c = pp[mask].groupby("nfl_id").size()
    print(label, "players>=%d:" % k[0], int((c >= k[0]).sum()), ">=%d:" % k[1], int((c >= k[1]).sum()))
for pos in sorted(pp.nfl_position.unique()):
    sub = pp.nfl_position == pos
    cnt(sub & pp.route_ran.notna(), pos + " route snaps")
    cnt(sub & pp.separation_at_pass_forward.notna(), pos + " separation snaps")
    cnt(sub & pp.pass_rushers_encountered.notna(), pos + " pass-block snaps")
    cnt(sub & pp.coverage_assignment.notna(), pos + " coverage snaps")
    cnt(sub & pp.player_get_off.notna(), pos + " get-off snaps")
print("event counts / first game_tracking rows")
g = pd.read_csv([p for p in files if "game_tracking_2023" in p][0], nrows=2000000)
print(g.event.value_counts().head(25).to_dict()); print(g.groupby(["game_id","play_id"]).ngroups, "plays in first 2M rows;", g.nfl_id.nunique(), "players")
