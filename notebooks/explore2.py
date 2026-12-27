# %%
import os, glob, traceback
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
ROOT = os.environ.get("BDB_ROOT", "/kaggle/input")
files = sorted(glob.glob(ROOT + "/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
pl = rd("players.csv"); cr = rd("combine_results.csv"); ct = rd("combine_tracking.csv"); pp = rd("player_play.csv")
_dt = pd.to_datetime(ct.time, format="mixed"); ct["ts"] = (_dt - _dt.min()).dt.total_seconds()

# %% route features
def route_feats(g):
    t = g.ts.values - g.ts.values[0]; s = g.s.values; x = g.x.values; y = g.y.values
    mov = np.where(s > 1.0)[0]
    if len(mov) < 15: return None
    i0 = mov[0]; t = t[i0:] - t[i0]; s = s[i0:]; x = x[i0:]; y = y[i0:]
    n = len(t)
    if n < 15: return None
    f = {"peak": s.max(), "dur": t[-1], "path": float(np.hypot(np.diff(x), np.diff(y)).sum())}
    k = 3
    hd = np.unwrap(np.arctan2(y[k:] - y[:-k], x[k:] - x[:-k]))
    w = 4
    if len(hd) > 2 * w + 2:
        turn = np.abs(hd[w:] - hd[:-w])
        j = int(np.argmax(turn)); f["turn_deg"] = float(np.degrees(turn[j]))
        jb = min(j + w // 2 + 1, n - 1)  # frame index of the break
        lo, hi = max(jb - 4, 0), min(jb + 4, n)
        f["brk_min_s"] = float(s[lo:hi].min()); f["brk_in_s"] = float(s[max(jb - 8, 0):jb].max()) if jb > 0 else np.nan
        a0, a1 = min(jb + 4, n - 1), min(jb + 14, n)
        f["brk_exit_s"] = float(s[a0:a1].max()) if a1 > a0 else np.nan
        f["brk_drop"] = f["brk_in_s"] - f["brk_min_s"]
        f["brk_regain"] = f["brk_exit_s"] - f["brk_min_s"]
        f["brk_t"] = float(t[jb])
    return f
def build(drill_types):
    sub = ct[(ct.entity_type == "PLAYER") & ct.drill_type.isin(drill_types)].sort_values(["nfl_id", "drill_name", "attempt", "ts"])
    rows = []
    for (pid, dn, att), g in sub.groupby(["nfl_id", "drill_name", "attempt"], sort=False):
        f = route_feats(g)
        if f: f.update(nfl_id=pid, drill=dn, attempt=att); rows.append(f)
    return pd.DataFrame(rows)
try:
    RT = build(["SKILL_DRILLS_WR"])
    print("route attempts", len(RT), "players", RT.nfl_id.nunique())
    print(RT.groupby("drill")[["peak", "turn_deg", "brk_min_s", "brk_exit_s", "brk_drop", "brk_t"]].median().round(2).to_string())
except Exception: traceback.print_exc()

# %% outcome: context-adjusted separation
try:
    r = pp.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")
    r = r[r.nfl_position.isin(["WR", "TE"]) & r.route_ran.notna() & r.separation_at_pass_forward.notna()].copy()
    print("WR/TE route rows with separation", len(r), "players", r.nfl_id.nunique())
    print("separation mean/sd", round(r.separation_at_pass_forward.mean(), 2), round(r.separation_at_pass_forward.std(), 2), "| by route:")
    print(r.groupby("route_ran").separation_at_pass_forward.agg(["size", "mean"]).round(2).T.to_string())
    print("by coverage:", r.groupby("team_coverage_man_zone").separation_at_pass_forward.agg(["size", "mean"]).round(2).to_dict())
    print("target rate", round(r.target.mean(), 3))
    ctx_cat = ["route_ran", "team_coverage_man_zone", "team_coverage_type", "offense_formation", "receiver_alignment"]
    ctx_num = ["cushion", "down", "yards_to_go", "yardline_number", "in_motion_at_ball_snap"]
    X = pd.get_dummies(r[ctx_cat].astype(str)); 
    for c in ctx_num: X[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
    X = X.fillna(X.median())
    y = r.separation_at_pass_forward.values
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 12)))
    from sklearn.model_selection import cross_val_predict, GroupKFold
    pred = cross_val_predict(m, X.values, y, cv=GroupKFold(5), groups=r.nfl_id.values)
    r["res"] = y - pred
    print("context R2 (grouped CV)", round(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 3))
    r["half"] = r.game_id % 2
    for lab, col in [("raw", "separation_at_pass_forward"), ("adjusted", "res")]:
        h = r.groupby(["nfl_id", "half"])[col].mean().unstack().dropna()
        cnt = r.groupby("nfl_id").size(); ok = h.index[cnt.loc[h.index] >= 50]
        rr = np.corrcoef(h.loc[ok][0], h.loc[ok][1])[0, 1]
        print(lab, "split-half reliability (>=50 snaps, n=%d):" % len(ok), round(2 * rr / (1 + rr), 3))
    Y = r.groupby("nfl_id").agg(n=("res", "size"), sep=("separation_at_pass_forward", "mean"), res=("res", "mean"), pos=("nfl_position", "first")).reset_index()
    print("players >=50 snaps:", int((Y.n >= 50).sum()), "WR", int(((Y.n >= 50) & (Y.pos == "WR")).sum()))
except Exception: traceback.print_exc()

# %% quick screen: composites vs adjusted separation
try:
    base_cols = ["forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle", "combine_weight", "combine_height", "arm_length"]
    D = Y[Y.n >= 50].merge(cr[["nfl_id"] + base_cols], on="nfl_id").merge(pl[["nfl_id", "draft_overall_pick"]], on="nfl_id")
    brk = RT[RT.drill.str.contains("ROUTE|SAIL|STRIKE|OUT|DAGGER", regex=True) & ~RT.drill.isin(["GO_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT", "OVER_SHOULDER_ADJUST"])]
    A = brk.groupby("nfl_id")[["peak", "turn_deg", "brk_min_s", "brk_exit_s", "brk_drop", "brk_regain", "brk_t"]].mean().add_prefix("brk_avg_").reset_index()
    vert = RT[RT.drill.isin(["GO_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT"])].groupby("nfl_id")[["peak"]].max().add_prefix("vert_").reset_index()
    D = D.merge(A, on="nfl_id", how="left").merge(vert, on="nfl_id", how="left")
    print("D players", len(D), "with break feats", int(D.brk_avg_peak.notna().sum()))
    rows = []
    for c in [c for c in D.columns if c not in ("nfl_id", "n", "sep", "res", "pos")]:
        ok = D[c].notna()
        if ok.sum() >= 40:
            rho = spearmanr(D.loc[ok, c], D.loc[ok, "res"])[0]; rows.append((c, int(ok.sum()), round(rho, 3)))
    print(pd.DataFrame(rows, columns=["feat", "n", "rho_adj_sep"]).sort_values("rho_adj_sep", key=abs, ascending=False).head(16).to_string(index=False))
except Exception: traceback.print_exc()
