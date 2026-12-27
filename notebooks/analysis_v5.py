# %% [markdown]
# # Does Combine movement tracking predict pass-rush get-off in the NFL?  (v5: pass rushers and receivers, context-adjusted, with a class hold-out)
# Pass rushers (DE, DT, NT, OLB) with at least 50 pass-rush snaps. Target: mean `player_get_off` (seconds, lower is faster). Question: do features from the Combine tracking data add information beyond the stopwatch numbers, size and draft slot?

# %%
import os, glob, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict
ROOT = os.environ.get("BDB_ROOT", "/kaggle/input")
files = sorted(glob.glob(ROOT + "/**/*.csv", recursive=True))
rd = lambda n, **kw: pd.read_csv([p for p in files if os.path.basename(p) == n][0], **kw)
pl = rd("players.csv"); cr = rd("combine_results.csv"); ct = rd("combine_tracking.csv"); pp = rd("player_play.csv")
SYNTHETIC = "/tmp/synth" in ROOT
print("SYNTHETIC:", SYNTHETIC, "| players", len(pl), "| tracking rows", len(ct))
RUSH = ["DE", "DT", "NT", "OLB"]

# %% [markdown]
# ## 1. Features from the tracking data
# For every drill attempt: start = first frame with speed above 1 yd/s. Features: speed at 1 s and 2 s, peak speed, distance covered after 2 s, and (for straight runs) time to 5/10/20/30/40 yards measured as straight-line distance from the start point. Per player and drill we keep the attempt with the highest peak speed (the fastest 40 by time for the dash).

# %%
_dt = pd.to_datetime(ct.time, format="mixed"); ct["ts"] = (_dt - _dt.min()).dt.total_seconds()
def seg_feats(g):
    t = g.ts.values - g.ts.values[0]
    s = g.s.values; x = g.x.values; y = g.y.values
    mov = np.where(s > 1.0)[0]
    if len(mov) < 8: return None
    i0 = mov[0]; t = t[i0:] - t[i0]; s = s[i0:]; x = x[i0:]; y = y[i0:]
    dist = np.hypot(x - x[0], y - y[0]); f = {}
    at = lambda tt, a: a[np.searchsorted(t, tt)] if np.searchsorted(t, tt) < len(t) else np.nan
    f["s1"] = at(1.0, s); f["s2"] = at(2.0, s); f["peak"] = s.max(); f["d2"] = at(2.0, dist)
    for yd in (5, 10, 20, 30, 40):
        k = np.where(dist >= yd)[0]; f[f"t{yd}"] = t[k[0]] if len(k) else np.nan
    return f
trk = ct[ct.entity_type == "PLAYER"].sort_values(["nfl_id", "drill_name", "attempt", "ts"])
rows = []
for (pid, dn, att), g in trk.groupby(["nfl_id", "drill_name", "attempt"], sort=False):
    f = seg_feats(g)
    if f: f.update(nfl_id=pid, drill=dn, attempt=att); rows.append(f)
A = pd.DataFrame(rows)
dash = A[A.drill == "FORTY_YARD_DASH"].dropna(subset=["t40"]).sort_values("t40").groupby("nfl_id").head(1)
others = A[A.drill != "FORTY_YARD_DASH"].sort_values("peak", ascending=False).groupby(["nfl_id", "drill"]).head(1)
print("dash features for", len(dash), "players; other drill rows", len(others))
v = dash.merge(cr[["nfl_id", "forty", "ten_yd_split"]], on="nfl_id")
print("tracked t40 vs stopwatch forty: r =", round(v.t40.corr(v.forty), 3), "mean diff", round((v.t40 - v.forty).mean(), 3), "n", len(v))
print("tracked t10 vs stopwatch ten_yd_split: r =", round(v.t10.corr(v.ten_yd_split), 3), "mean diff", round((v.t10 - v.ten_yd_split).mean(), 3))

# %% [markdown]
# ## 2. One analysis, run under several definitions
# The main analysis is: DE, DT, NT and OLB with at least 50 pass-rush snaps. After seeing its result (no gain from tracking) I added extra checks that were not planned beforehand: other minimum snap counts, and all defensive positions that have get-off recorded. **Every check is reported below, not only the favourable ones.**

# %%
pp = pp.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")
base_cols = ["forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle", "combine_weight", "combine_height", "arm_length"]
W = pd.concat([dash.assign(drill="DASH")[["nfl_id", "drill", "s1", "s2", "peak", "d2", "t5", "t10", "t20", "t30", "t40"]],
               others[["nfl_id", "drill", "s1", "s2", "peak", "d2"]]]).copy()
W = W.pivot(index="nfl_id", columns="drill", values=["s1", "s2", "peak", "d2", "t5", "t10", "t20", "t30", "t40"])
W.columns = [f"{d}__{f}" for f, d in W.columns]; W = W.dropna(axis=1, how="all").reset_index()
rel = lambda a, b: (lambda r: 2 * r / (1 + r))(np.corrcoef(a, b)[0, 1])
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def oof(D, cols, y, reps=10, seed=0):
    X = D[cols].values; P = np.zeros((reps, len(y)))
    for r_, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=reps, random_state=seed).split(X)):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3.5, 20)))
        m.fit(X[tr], y[tr]); P[r_ // 5, te] = m.predict(X[te])
    return P.mean(0)


def adjust_for_context(df, col, cats, nums):
    """Remove what the play situation explains (grouped CV by player so a player never explains his own residual)."""
    X = pd.get_dummies(df[cats].astype(str))
    for c in nums: X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    X = X.fillna(X.median()).fillna(0.0); y = df[col].values
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 12)))
    p = cross_val_predict(m, X.values, y, cv=GroupKFold(5), groups=df.nfl_id.values)
    return y - p, 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
RUSH_CTX = (["lined_up_position", "offense_formation", "receiver_alignment", "team_coverage_man_zone"], ["blitzing", "down", "yards_to_go", "in_motion_at_ball_snap"])

def run(positions, min_snaps, label, boots=300, adjust=False):
    rush = pp[pp.player_get_off.notna() & pp.nfl_position.isin(positions)].copy()
    rush["pressure"] = rush.time_to_pressure.notna().astype(float); rush["half"] = rush.game_id % 2
    if adjust:
        rush["player_get_off"], ctx_r2 = adjust_for_context(rush, "player_get_off", *RUSH_CTX); print("context R2 for get-off:", round(ctx_r2, 3))
    Y = rush.groupby("nfl_id").agg(n_rush=("player_get_off", "size"), get_off=("player_get_off", "mean"), pressure=("pressure", "mean")).reset_index()
    Y = Y[Y.n_rush >= min_snaps]
    h = rush.groupby(["nfl_id", "half"]).agg(g=("player_get_off", "mean"), p=("pressure", "mean")).unstack().loc[Y.nfl_id].dropna()
    D = Y.merge(pl[["nfl_id", "nfl_position", "draft_overall_pick"]], on="nfl_id").merge(cr[["nfl_id"] + base_cols], on="nfl_id")
    D["draft_overall_pick"] = D.draft_overall_pick.fillna(260)
    D = D.merge(W, on="nfl_id", how="left")
    cov = D[[c for c in D.columns if "__" in c]].notna().mean(); trk_cols = [c for c in cov.index if cov[c] >= 0.7]
    pos_cols = []
    for p in sorted(D.nfl_position.unique())[1:]:
        D["pos_" + p] = (D.nfl_position == p).astype(float); pos_cols.append("pos_" + p)
    B = base_cols + ["draft_overall_pick"] + pos_cols
    out = {"label": label, "n": int(len(D)), "rel_get_off": round(float(rel(h["g"][0], h["g"][1])), 2), "rel_pressure": round(float(rel(h["p"][0], h["p"][1])), 2), "n_trk_features": len(trk_cols)}
    rng = np.random.default_rng(0)
    for tgt in ["get_off", "pressure"]:
        y = D[tgt].values; y = (y - y.mean()) / y.std()
        pb, pbt = oof(D, B, y), oof(D, B + trk_cols, y)
        d = []
        for _ in range(boots):
            i = rng.integers(0, len(y), len(y)); d.append(r2(y[i], pbt[i]) - r2(y[i], pb[i]))
        out[tgt] = [round(r2(y, pb), 3), round(r2(y, pbt), 3), round(r2(y, pbt) - r2(y, pb), 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
    return out, D, trk_cols, B

specs = [(["DE", "DT", "NT", "OLB"], 50, "MAIN: DE/DT/NT/OLB, >=50 snaps"),
         (["DE", "DT", "NT", "OLB"], 50, "MAIN, get-off adjusted for play context"),
         (["DE", "DT", "NT", "OLB"], 25, "DE/DT/NT/OLB, >=25 snaps"),
         (["DE", "DT", "NT", "OLB"], 100, "DE/DT/NT/OLB, >=100 snaps"),
         (["DE", "OLB"], 50, "Edge only (DE/OLB), >=50 snaps"),
         (["DT", "NT"], 25, "Interior only (DT/NT), >=25 snaps"),
         (sorted(pp[pp.player_get_off.notna()].nfl_position.unique()), 50, "All positions with get-off, >=50 snaps"),
         (sorted(pp[pp.player_get_off.notna()].nfl_position.unique()), 25, "All positions with get-off, >=25 snaps")]
results = []
for pos, ms, lab in specs:
    o, Dm, tc, Bm = run(pos, ms, lab, adjust=lab.startswith('MAIN, get-off adj')); results.append(o); print(o)
R = pd.DataFrame([{"check": o["label"], "n": o["n"], "reliab_getoff": o["rel_get_off"], "R2 stopwatch": o["get_off"][0], "R2 both": o["get_off"][1], "gain": o["get_off"][2], "gain CI lo": o["get_off"][3], "gain CI hi": o["get_off"][4]} for o in results])
print(R.to_string(index=False))
R2 = pd.DataFrame([{"check": o["label"], "n": o["n"], "reliab_pressure": o["rel_pressure"], "R2 stopwatch": o["pressure"][0], "R2 both": o["pressure"][1], "gain": o["pressure"][2], "gain CI lo": o["pressure"][3], "gain CI hi": o["pressure"][4]} for o in results if "adjusted" not in o["label"]])
print(R2.to_string(index=False))

# %% [markdown]
# ## 3. Main definition in detail: single features, scouting view, scatter plots
# Uses the main definition only (DE/DT/NT/OLB, at least 50 snaps). Rank correlations are computed after removing the position mean from both the feature and the outcome.

# %%
_, Dm, tc, Bm = run(RUSH, 50, "MAIN")
Dm = Dm.merge(pl[["nfl_id", "draft_year"]], on="nfl_id")
extra = {}
rng = np.random.default_rng(1)
yv = Dm.get_off.values; ys = (yv - yv.mean()) / yv.std()
p_base, p_both = oof(Dm, Bm, ys), oof(Dm, Bm + tc, ys)
yr = yv - Dm.groupby("nfl_position").get_off.transform("mean").values
rows_ = []
for c in base_cols + ["draft_overall_pick"] + tc:
    x = Dm[c].values; ok = ~np.isnan(x)
    if ok.sum() < 50: continue
    xr = x - pd.Series(x).groupby(Dm.nfl_position.values).transform("mean").values
    idx = np.where(ok)[0]; bs = []
    for _ in range(200):
        i = rng.choice(idx, len(idx)); bs.append(spearmanr(xr[i], yr[i])[0])
    rows_.append((c, int(ok.sum()), round(float(spearmanr(xr[ok], yr[ok])[0]), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)))
U = pd.DataFrame(rows_, columns=["feature", "n", "rho", "lo", "hi"]).sort_values("rho", key=abs, ascending=False)
print(U.head(14).to_string(index=False)); extra["top_features"] = U.head(14).values.tolist()
def gap(p, y):
    q = pd.qcut(p, 4, labels=False); return y[q == 3].mean() - y[q == 0].mean()
for name, p in [("base", p_base), ("both", p_both)]:
    d = []
    for _ in range(500):
        i = rng.integers(0, len(p), len(p)); d.append(gap(p[i], yv[i]))
    extra["quartile_gap_" + name] = [round(float(gap(p, yv)), 4), [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]]
    print("quartile gap (actual get-off, predicted slowest minus fastest quarter)", name, extra["quartile_gap_" + name])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/tmp" if SYNTHETIC else "/kaggle/working"
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(v.forty, v.t40, s=10, alpha=.6); ax[0].plot([4.2, 5.6], [4.2, 5.6], "k--", lw=1)
ax[0].set_xlabel("Official 40 time (s)"); ax[0].set_ylabel("40 time from tracking (s)"); ax[0].set_title("Tracking vs stopwatch, n=%d" % len(v))
for p_, c_ in zip(RUSH, ["C0", "C1", "C2", "C3"]):
    d_ = Dm[Dm.nfl_position == p_]; ax[1].scatter(d_.forty, d_.get_off, s=18, alpha=.7, label=p_, color=c_)
ax[1].set_xlabel("Official 40 time (s)"); ax[1].set_ylabel("Mean get-off in games (s)"); ax[1].set_title("Faster 40 vs faster get-off (n=%d)" % len(Dm)); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT + "/fig_main.png", dpi=110); plt.show()

# %% [markdown]
# ## 4. Second position group: receivers (WR and TE)
# Outcome: `separation_at_pass_forward` (yards between the receiver and the nearest defender when the ball is thrown), for every route a player ran. Separation depends on the route, the coverage, the cushion and the formation, so I first remove what the play situation explains and use each player's average leftover. Combine features: route-drill tracking summaries (speed through the break, speed after the break, turn angle) and top speed on vertical routes.

# %%
def route_feats(g):
    t = g.ts.values - g.ts.values[0]; s = g.s.values; x = g.x.values; y = g.y.values
    mov = np.where(s > 1.0)[0]
    if len(mov) < 15: return None
    i0 = mov[0]; t = t[i0:] - t[i0]; s = s[i0:]; x = x[i0:]; y = y[i0:]; n = len(t)
    if n < 15: return None
    f = {"peak": s.max()}
    hd = np.unwrap(np.arctan2(y[3:] - y[:-3], x[3:] - x[:-3])); w = 4
    if len(hd) > 2 * w + 2:
        turn = np.abs(hd[w:] - hd[:-w]); j = int(np.argmax(turn)); f["turn_deg"] = float(np.degrees(turn[j]))
        jb = min(j + w // 2 + 1, n - 1); lo, hi = max(jb - 4, 0), min(jb + 4, n)
        f["brk_min_s"] = float(s[lo:hi].min()); f["brk_in_s"] = float(s[max(jb - 8, 0):jb].max()) if jb > 0 else np.nan
        a0, a1 = min(jb + 4, n - 1), min(jb + 14, n); f["brk_exit_s"] = float(s[a0:a1].max()) if a1 > a0 else np.nan
        f["brk_drop"] = f["brk_in_s"] - f["brk_min_s"]; f["brk_regain"] = f["brk_exit_s"] - f["brk_min_s"]
    return f
sub = ct[(ct.entity_type == "PLAYER") & (ct.drill_type == "SKILL_DRILLS_WR")].sort_values(["nfl_id", "drill_name", "attempt", "ts"])
rows = []
for (pid, dn, att), g in sub.groupby(["nfl_id", "drill_name", "attempt"], sort=False):
    f = route_feats(g)
    if f: f.update(nfl_id=pid, drill=dn); rows.append(f)
RT = pd.DataFrame(rows)
vertical = ["GO_ROUTE_RIGHT", "RED_ZONE_FADE_RIGHT"]
breaks = RT[~RT.drill.isin(vertical + ["OVER_SHOULDER_ADJUST", "GAUNTLET_DRILL"])]
WRF = breaks.groupby("nfl_id")[["turn_deg", "brk_min_s", "brk_exit_s", "brk_drop", "brk_regain"]].mean().add_prefix("brk_").reset_index()
WRF = WRF.merge(RT[RT.drill.isin(vertical)].groupby("nfl_id")[["peak"]].max().add_prefix("vert_").reset_index(), on="nfl_id", how="outer")
r = pp[pp.nfl_position.isin(["WR", "TE"]) & pp.route_ran.notna() & pp.separation_at_pass_forward.notna()].copy()
CTX_R = (["route_ran", "team_coverage_man_zone", "team_coverage_type", "offense_formation", "receiver_alignment"], ["cushion", "down", "yards_to_go", "yardline_number", "in_motion_at_ball_snap"])
r["sep_adj"], ctx_r2 = adjust_for_context(r, "separation_at_pass_forward", *CTX_R)
r["half"] = r.game_id % 2
print("receiver route snaps with separation:", len(r), "| players:", r.nfl_id.nunique(), "| context R2:", round(ctx_r2, 3))
rel_wr = {}
for lab, col in [("raw", "separation_at_pass_forward"), ("adjusted", "sep_adj")]:
    h = r.groupby(["nfl_id", "half"])[col].mean().unstack().dropna(); cnt = r.groupby("nfl_id").size(); ok = h.index[cnt.loc[h.index] >= 50]
    rr = np.corrcoef(h.loc[ok][0], h.loc[ok][1])[0, 1]; rel_wr[lab] = round(float(2 * rr / (1 + rr)), 2)
print("split-half reliability of separation, raw / adjusted:", rel_wr)

def rec_run(positions, label, boots=500):
    Yr = r[r.nfl_position.isin(positions)].groupby("nfl_id").agg(n=("sep_adj", "size"), y=("sep_adj", "mean"), pos=("nfl_position", "first")).reset_index()
    Yr = Yr[Yr.n >= 50]
    D2 = Yr.merge(cr[["nfl_id"] + base_cols], on="nfl_id").merge(pl[["nfl_id", "draft_overall_pick", "draft_year"]], on="nfl_id").merge(WRF, on="nfl_id", how="left")
    D2["draft_overall_pick"] = D2.draft_overall_pick.fillna(260); D2["is_te"] = (D2.pos == "TE").astype(float)
    trk = [c for c in WRF.columns if c != "nfl_id"]; B2 = base_cols + ["draft_overall_pick", "is_te"]
    y = D2.y.values; y = (y - y.mean()) / y.std()
    pb, pbt = oof(D2, B2, y), oof(D2, B2 + trk, y)
    rg = np.random.default_rng(5); d = []
    for _ in range(boots):
        i = rg.integers(0, len(y), len(y)); d.append(r2(y[i], pbt[i]) - r2(y[i], pb[i]))
    out = {"label": label, "n": int(len(D2)), "r2_base": round(r2(y, pb), 3), "r2_both": round(r2(y, pbt), 3), "gain": round(r2(y, pbt) - r2(y, pb), 3), "lo": round(float(np.percentile(d, 2.5)), 3), "hi": round(float(np.percentile(d, 97.5)), 3)}
    print(out); return out, D2, B2, trk
rec_results = []
for pos_, lab_ in [(["WR", "TE"], "WR+TE, >=50 route snaps"), (["WR"], "WR only, >=50 route snaps")]:
    o, D2, B2, trk2 = rec_run(pos_, lab_); rec_results.append(o)
_, D2, B2, trk2 = rec_run(["WR", "TE"], "WR+TE")
y2 = D2.y.values; ys2 = (y2 - y2.mean()) / y2.std()
rho_rows = []
for c in base_cols + ["draft_overall_pick"] + trk2:
    ok = D2[c].notna()
    if ok.sum() >= 40: rho_rows.append((c, int(ok.sum()), round(float(spearmanr(D2.loc[ok, c], y2[ok])[0]), 3)))
U2 = pd.DataFrame(rho_rows, columns=["feature", "n", "rho"]).sort_values("rho", key=abs, ascending=False)
print(U2.head(10).to_string(index=False))

# %% [markdown]
# ## 5. Hold-out by draft class
# Cross-validation mixes classes. A stricter test: leave one draft class out, fit on the other two, predict the held-out class (players the model never saw, from a different year). I first ran only the 2025 split, saw it, and then added the 2023 and 2024 splits so that no single split decides the result; all three are reported for both position groups.

# %%
def class_holdout(D, B, trk, ycol, label, test_year=2025, boots=500):
    te = (D.draft_year == test_year).values; tr = ~te
    y = D[ycol].values; mu, sd = y[tr].mean(), y[tr].std(); y = (y - mu) / sd
    pr = {}
    for name, cols in [("base", B), ("both", B + trk)]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3.5, 20)))
        m.fit(D.loc[tr, cols].values, y[tr]); pr[name] = m.predict(D.loc[te, cols].values)
    yt = y[te]; rg = np.random.default_rng(9); d = []
    for _ in range(boots):
        i = rg.integers(0, len(yt), len(yt)); d.append(r2(yt[i], pr["both"][i]) - r2(yt[i], pr["base"][i]))
    out = {"label": label, "test_year": test_year, "n_train": int(tr.sum()), "n_test": int(te.sum()), "r2_base": round(r2(yt, pr["base"]), 3), "r2_both": round(r2(yt, pr["both"]), 3), "gain": round(r2(yt, pr["both"]) - r2(yt, pr["base"]), 3), "lo": round(float(np.percentile(d, 2.5)), 3), "hi": round(float(np.percentile(d, 97.5)), 3)}
    print(out); return out
ho = []
for yr in (2025, 2024, 2023):
    ho.append(class_holdout(Dm, Bm, tc, "get_off", "Pass rushers: get-off, test class %d" % yr, test_year=yr))
for yr in (2025, 2024, 2023):
    ho.append(class_holdout(D2, B2, trk2, "y", "Receivers: adjusted separation, test class %d" % yr, test_year=yr))

# %% [markdown]
# ## 6. Figure: gain from tracking under every definition

# %%
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/tmp" if SYNTHETIC else "/kaggle/working"
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
for a, tgt, ttl in zip(ax, ["get_off", "pressure"], ["Get-off time", "Pressure rate"]):
    for i, o in enumerate(results[::-1]):
        g, lo, hi = o[tgt][2], o[tgt][3], o[tgt][4]
        a.plot([lo, hi], [i, i], color="#4C78A8", lw=2); a.plot(g, i, "o", color="#1f3b5c")
    a.axvline(0, color="k", lw=.8); a.set_title("Gain in R$^2$ from adding tracking: " + ttl)
ax[0].set_yticks(range(len(results))); ax[0].set_yticklabels([("%s (n=%d)" % (o["label"], o["n"])) for o in results[::-1]], fontsize=8)
plt.tight_layout(); plt.savefig(OUT + "/fig_checks.png", dpi=110); plt.show()

# %% [markdown]
# ## 7. Save results

# %%
payload = json.dumps({"checks": results, "receivers": rec_results, "receiver_rho": U2.head(10).values.tolist(), "receiver_reliability": rel_wr, "holdout": ho, **extra}, separators=(",", ":"))
open(OUT + "/results_v5.json", "w").write(payload)
print("sha256:", hashlib.sha256(payload.encode()).hexdigest())
for i in range(0, len(payload), 150): print("J%02d %s" % (i // 150, payload[i:i + 150]))
