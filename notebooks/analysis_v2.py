# %% [markdown]
# # Does Combine movement tracking predict pass-rush get-off in the NFL?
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
# ## 2. Outcomes: pass-rush snaps in games

# %%
pp = pp.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")
rush = pp[pp.player_get_off.notna() & pp.nfl_position.isin(RUSH)].copy()
rush["pressure"] = rush.time_to_pressure.notna().astype(float)
rush["half"] = rush.game_id % 2
Y = rush.groupby("nfl_id").agg(n_rush=("player_get_off", "size"), get_off=("player_get_off", "mean"), pressure=("pressure", "mean")).reset_index()
MIN_SNAPS = int(os.environ.get("MIN_SNAPS", 50))
Y = Y[Y.n_rush >= MIN_SNAPS]
h = rush.groupby(["nfl_id", "half"]).agg(g=("player_get_off", "mean"), p=("pressure", "mean")).unstack()
h = h.loc[Y.nfl_id].dropna()
rel = lambda a, b: (lambda r: 2 * r / (1 + r))(np.corrcoef(a, b)[0, 1])
print("pass rushers with >=MIN_SNAPS snaps:", len(Y), "median snaps", int(Y.n_rush.median()))
print("split-half reliability (Spearman-Brown) get_off:", round(rel(h["g"][0], h["g"][1]), 3), " pressure rate:", round(rel(h["p"][0], h["p"][1]), 3))
print(Y[["get_off", "pressure"]].describe().round(3).to_string())

# %% [markdown]
# ## 3. Modelling table

# %%
base_cols = ["forty", "ten_yd_split", "vertical", "broad_jump", "three_cone", "short_shuttle", "combine_weight", "combine_height", "arm_length"]
D = Y.merge(pl[["nfl_id", "nfl_position", "draft_overall_pick"]], on="nfl_id").merge(cr[["nfl_id"] + base_cols], on="nfl_id")
D["draft_overall_pick"] = D.draft_overall_pick.fillna(260)
W = pd.concat([dash.assign(drill="DASH")[["nfl_id", "drill", "s1", "s2", "peak", "d2", "t5", "t10", "t20", "t30", "t40"]],
               others[["nfl_id", "drill", "s1", "s2", "peak", "d2"]]]).copy()
W = W.pivot(index="nfl_id", columns="drill", values=["s1", "s2", "peak", "d2", "t5", "t10", "t20", "t30", "t40"])
W.columns = [f"{d}__{f}" for f, d in W.columns]; W = W.dropna(axis=1, how="all").reset_index()
D = D.merge(W, on="nfl_id", how="left")
cov = D[[c for c in D.columns if "__" in c]].notna().mean()
trk_cols = [c for c in cov.index if cov[c] >= 0.7]
pos_cols = []
for p in RUSH[1:]:
    D["pos_" + p] = (D.nfl_position == p).astype(float); pos_cols.append("pos_" + p)
B = base_cols + ["draft_overall_pick"] + pos_cols
print("n players", len(D), "| stopwatch/size features", len(B), "| tracking features (>=70% coverage)", len(trk_cols))
print(sorted(set(c.split("__")[0] for c in trk_cols)))

# %% [markdown]
# ## 4. Repeated cross-validation: stopwatch-only vs stopwatch + tracking

# %%
def oof(cols, y, reps=20, seed=0):
    X = D[cols].values; P = np.zeros((reps, len(y)))
    for r_, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=reps, random_state=seed).split(X)):
        k = r_ // 5
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3.5, 20)))
        m.fit(X[tr], y[tr]); P[k, te] = m.predict(X[te])
    return P.mean(0)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rng = np.random.default_rng(0); res = {"n": int(len(D)), "reliability": {"get_off": round(float(rel(h["g"][0], h["g"][1])), 3), "pressure": round(float(rel(h["p"][0], h["p"][1])), 3)}}
for tgt in ["get_off", "pressure"]:
    y = D[tgt].values; y = (y - y.mean()) / y.std()
    pb, pt, pbt = oof(B, y), oof(trk_cols + pos_cols, y), oof(B + trk_cols, y)
    boot = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y)); boot.append((r2(y[i], pbt[i]) - r2(y[i], pb[i]), r2(y[i], pb[i])))
    boot = np.array(boot)
    res[tgt] = {"r2_stopwatch_size_draft": round(r2(y, pb), 4), "r2_tracking_only": round(r2(y, pt), 4), "r2_both": round(r2(y, pbt), 4),
                "gain_both_minus_stopwatch": round(r2(y, pbt) - r2(y, pb), 4), "gain_ci95": [round(float(np.percentile(boot[:, 0], 2.5)), 4), round(float(np.percentile(boot[:, 0], 97.5)), 4)]}
    print(tgt, res[tgt])
    res[tgt + "_oof"] = {"both": pbt.tolist(), "base": pb.tolist()}

# %% [markdown]
# ## 5. Which single features line up with get-off? (rank correlation after removing position means)

# %%
yy = D.get_off.values; pos_mean = D.groupby("nfl_position").get_off.transform("mean").values; yr = yy - pos_mean
out = []
for c in base_cols + ["draft_overall_pick"] + trk_cols:
    x = D[c].values; ok = ~np.isnan(x)
    if ok.sum() < 50: continue
    xr = x - pd.Series(x).groupby(D.nfl_position.values).transform("mean").values
    rho = spearmanr(xr[ok], yr[ok])[0]
    bs = []
    idx = np.where(ok)[0]
    for _ in range(200):
        i = rng.choice(idx, len(idx)); bs.append(spearmanr(xr[i], yr[i])[0])
    out.append((c, int(ok.sum()), round(float(rho), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)))
U = pd.DataFrame(out, columns=["feature", "n", "rho", "lo", "hi"]).sort_values("rho", key=abs, ascending=False)
print(U.head(14).to_string(index=False))
res["top_features"] = U.head(14).values.tolist()

# %% [markdown]
# ## 6. Practical view: scouting score quartiles (out-of-fold predictions)

# %%
def gap(p, y):
    q = pd.qcut(p, 4, labels=False); return y[q == 3].mean() - y[q == 0].mean()
yv = D.get_off.values
for name in ["both", "base"]:
    p = np.array(res["get_off_oof"][name]); d = []
    for _ in range(500):
        i = rng.integers(0, len(p), len(p)); d.append(gap(p[i], yv[i]))
    pt = gap(p, yv); ci = [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
    print(name, "actual get-off (s): predicted-slowest quartile minus predicted-fastest quartile =", round(pt, 4), "CI", ci)
    res["quartile_gap_" + name] = [round(pt, 4), ci]

# %% [markdown]
# ## 7. Figures

# %%
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/tmp" if SYNTHETIC else "/kaggle/working"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].scatter(v.forty, v.t40, s=10, alpha=.6); ax[0].plot([4.2, 5.6], [4.2, 5.6], "k--", lw=1)
ax[0].set_xlabel("Official 40 time (s)"); ax[0].set_ylabel("40 time from tracking (s)"); ax[0].set_title("Tracking vs stopwatch, n=%d" % len(v))
for p_, c_ in zip(RUSH, ["C0", "C1", "C2", "C3"]):
    d_ = D[D.nfl_position == p_]; ax[1].scatter(d_.forty, d_.get_off, s=18, alpha=.7, label=p_, color=c_)
ax[1].set_xlabel("Official 40 time (s)"); ax[1].set_ylabel("Mean get-off in games (s)"); ax[1].set_title("Faster 40 vs faster get-off"); ax[1].legend()
names = ["Stopwatch+size+draft", "Tracking only", "Both"]
vals = [res["get_off"]["r2_stopwatch_size_draft"], res["get_off"]["r2_tracking_only"], res["get_off"]["r2_both"]]
ax[2].bar(names, vals, color=["C0", "C1", "C2"]); ax[2].set_ylabel("Cross-validated R2"); ax[2].set_title("Predicting get-off (n=%d)" % len(D))
for i_, x_ in enumerate(vals): ax[2].text(i_, x_ + .01, "%.2f" % x_, ha="center")
plt.tight_layout(); plt.savefig(OUT + "/fig_main.png", dpi=110); plt.show()

# %% [markdown]
# ## 8. Save results

# %%
res.pop("get_off_oof"); res.pop("pressure_oof")
payload = json.dumps(res, separators=(",", ":"))
os.makedirs("/kaggle/working", exist_ok=True) if not SYNTHETIC else None
open(("/tmp" if SYNTHETIC else "/kaggle/working") + "/results_v2.json", "w").write(payload)
print("sha256:", hashlib.sha256(payload.encode()).hexdigest())
for i in range(0, len(payload), 150): print("J%02d %s" % (i // 150, payload[i:i + 150]))
